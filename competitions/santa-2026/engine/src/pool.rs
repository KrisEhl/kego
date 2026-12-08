//! Re-deriving missing values on top of any pool of available values.
//!
//! The repair heuristics only need to know which values are available, which are one instruction
//! away, and how to add a value; [`Pool`] abstracts that so the one-off seed construction
//! ([`crate::closure`]) and the incremental search state ([`crate::value_set`]) share them.

use std::cell::RefCell;
use std::time::Instant;

use crate::arithmetic::{Definition, Operator, Value, partner_candidates};
use crate::random::Random;

/// Per-thread counters of how often each repair stage runs, succeeds, and how long it takes.
#[derive(Default, Clone, Debug)]
pub struct RepairStats {
    pub builds: u64,
    pub one_step_hits: u64,
    pub two_step_calls: u64,
    pub two_step_hits: u64,
    pub two_step_seconds: f64,
    pub three_step_calls: u64,
    pub three_step_hits: u64,
    pub three_step_seconds: f64,
    pub decompose_calls: u64,
    pub beam_hits: u64,
    pub decompose_scan_seconds: f64,
}

thread_local! {
    static STATS: RefCell<RepairStats> = RefCell::new(RepairStats::default());
}

/// Return this thread's repair counters and reset them.
pub fn take_stats() -> RepairStats {
    STATS.with(|stats| std::mem::take(&mut *stats.borrow_mut()))
}

fn record(update: impl FnOnce(&mut RepairStats)) {
    STATS.with(|stats| update(&mut stats.borrow_mut()));
}

pub trait Pool {
    fn value_limit(&self) -> Value;
    fn contains(&self, value: Value) -> bool;
    /// Available values, to scan as operands.
    fn members(&self) -> &[Value];
    /// Whether `value` is one instruction away from the pool (and not in it).
    fn is_one_step(&self, value: Value) -> bool;
    /// How to compute a value that is one instruction away.
    fn one_step_definition(&self, value: Value) -> Option<Definition>;
    /// Candidates for sampling one-step values; entries may be stale (check `is_one_step`).
    fn one_step_keys(&self) -> &[Value];
    fn add(&mut self, value: Value, definition: Definition);
}

#[derive(Clone, Copy)]
pub struct RepairSettings {
    pub estimate_base: f64,
    pub estimate_per_bit: f64,
    pub options_kept: usize,
    /// One-step values sampled when looking for a three-step derivation.
    pub three_step_budget: usize,
    /// One-step values sampled as near-miss product factors (all members are always tried).
    pub factor_budget: usize,
    /// Backward beam reduction over the pool (before the greedy split): width 0 disables it.
    pub beam_width: usize,
    pub beam_alpha: f64,
    /// Share of greedy-split calls that try the beam reduction first.
    pub beam_probability: f64,
}

/// How a reduced value rebuilds its parent: `base = child * factor` (or `child`), then
/// `base + atom`, `base - atom` or `atom - base`.
#[derive(Clone, Copy)]
enum Combine {
    Add,
    Subtract,
    Reverse,
}

#[derive(Clone, Copy)]
struct Reduction {
    value: Value,
    cost: u32,
    parent: usize,
    factor: Option<Value>,
    atom: Option<Value>,
    combine: Combine,
    rank: f64,
}

pub struct Repairer<'a, P: Pool> {
    pub pool: &'a mut P,
    pub settings: &'a RepairSettings,
    pub random: &'a mut Random,
    candidates: Vec<(Value, Definition)>,
}

impl<'a, P: Pool> Repairer<'a, P> {
    pub fn new(pool: &'a mut P, settings: &'a RepairSettings, random: &'a mut Random) -> Self {
        Repairer {
            pool,
            settings,
            random,
            candidates: Vec::with_capacity(8),
        }
    }

    fn push(&mut self, value: Value, definition: Definition) {
        if !self.pool.contains(value) {
            self.pool.add(value, definition);
        }
    }

    /// Add a value known to be one step away, deriving its definition now (the pool may have grown).
    fn push_one_step(&mut self, value: Value) {
        if self.pool.contains(value) {
            return;
        }
        match self.pool.one_step_definition(value) {
            Some(definition) => self.pool.add(value, definition),
            None => self.build(value),
        }
    }

    fn estimate(&self, value: Value) -> f64 {
        if self.pool.contains(value) {
            0.0
        } else if self.pool.is_one_step(value) {
            1.0
        } else {
            self.settings.estimate_base
                + self.settings.estimate_per_bit * f64::from(64 - value.leading_zeros())
        }
    }

    /// Make `target` available, adding as few new values as the heuristics find.
    pub fn build(&mut self, target: Value) {
        if self.pool.contains(target) {
            return;
        }
        record(|stats| stats.builds += 1);
        if let Some(definition) = self.pool.one_step_definition(target) {
            record(|stats| stats.one_step_hits += 1);
            self.push(target, definition);
            return;
        }
        let started = Instant::now();
        let found = self.two_step(target);
        let seconds = started.elapsed().as_secs_f64();
        record(|stats| {
            stats.two_step_calls += 1;
            stats.two_step_hits += u64::from(found);
            stats.two_step_seconds += seconds;
        });
        if found {
            return;
        }
        let started = Instant::now();
        let found = self.three_step(target);
        let seconds = started.elapsed().as_secs_f64();
        record(|stats| {
            stats.three_step_calls += 1;
            stats.three_step_hits += u64::from(found);
            stats.three_step_seconds += seconds;
        });
        if found {
            return;
        }
        if self.settings.beam_width > 0
            && self.random.unit() < self.settings.beam_probability
            && self.beam_reduce(target)
        {
            record(|stats| stats.beam_hits += 1);
            return;
        }
        record(|stats| stats.decompose_calls += 1);
        self.decompose(target);
    }

    /// `target = partner op helper` with `partner` available and `helper` one step away.
    fn two_step(&mut self, target: Value) -> bool {
        let mut options: Vec<(Value, Definition)> = Vec::new();
        let mut candidates = std::mem::take(&mut self.candidates);
        let member_count = self.pool.members().len();
        for index in 0..member_count {
            let partner = self.pool.members()[index];
            partner_candidates(target, partner, self.pool.value_limit(), &mut candidates);
            for &(helper, target_definition) in &candidates {
                if self.pool.is_one_step(helper) {
                    options.push((helper, target_definition));
                }
            }
            if options.len() >= self.settings.options_kept {
                break;
            }
        }
        self.candidates = candidates;
        if options.is_empty() {
            return false;
        }
        let (helper, target_definition) = options[self.random.below(options.len())];
        self.push_one_step(helper);
        self.push(target, target_definition);
        true
    }

    /// `target = first op second` with both one step away.
    fn three_step(&mut self, target: Value) -> bool {
        let mut options: Vec<(Value, Value, Definition)> = Vec::new();
        let mut candidates = std::mem::take(&mut self.candidates);
        let key_count = self.pool.one_step_keys().len();
        let scan_all = key_count <= self.settings.three_step_budget;
        let scans = if scan_all {
            key_count
        } else {
            self.settings.three_step_budget
        };
        for scan in 0..scans {
            let index = if scan_all {
                scan
            } else {
                self.random.below(key_count)
            };
            let first = self.pool.one_step_keys()[index];
            if !self.pool.is_one_step(first) {
                continue;
            }
            partner_candidates(target, first, self.pool.value_limit(), &mut candidates);
            for &(second, target_definition) in &candidates {
                if second != first && self.pool.is_one_step(second) {
                    options.push((first, second, target_definition));
                }
            }
            if options.len() >= self.settings.options_kept {
                break;
            }
        }
        self.candidates = candidates;
        if options.is_empty() {
            return false;
        }
        let (first, second, target_definition) = options[self.random.below(options.len())];
        self.push_one_step(first);
        self.push_one_step(second);
        self.push(target, target_definition);
        true
    }

    /// Instructions to use `value` as an operand (the operation plus building it), if it is cheap.
    fn operand_cost(&self, value: Value) -> Option<u32> {
        if self.pool.contains(value) {
            Some(1)
        } else if self.pool.is_one_step(value) {
            Some(2)
        } else {
            None
        }
    }

    /// Instructions to have `value` itself (0 if present, 1 if one step away).
    fn terminal_cost(&self, value: Value) -> Option<u32> {
        if self.pool.contains(value) {
            Some(0)
        } else if self.pool.is_one_step(value) {
            Some(1)
        } else {
            None
        }
    }

    /// Backward beam over the pool: reduce `target` by `v = c * a ± r`, `v = c ± a` or `a - c`
    /// (a a member, r present or one step away) until the remainder is cheap; materialize the best.
    fn beam_reduce(&mut self, target: Value) -> bool {
        let limit = self.pool.value_limit();
        let width = self.settings.beam_width;
        let alpha = self.settings.beam_alpha;
        let members: Vec<Value> = self.pool.members().to_vec();
        let mut history: Vec<Reduction> = vec![Reduction {
            value: target,
            cost: 0,
            parent: usize::MAX,
            factor: None,
            atom: None,
            combine: Combine::Add,
            rank: 0.0,
        }];
        let mut best = (u32::MAX, usize::MAX);
        let mut front = vec![0usize];
        let mut next: Vec<Reduction> = Vec::with_capacity(width + 1);
        for _ in 0..12 {
            if front.is_empty() {
                break;
            }
            next.clear();
            for &state in &front {
                let value = history[state].value;
                let base_cost = history[state].cost;
                if base_cost + 2 >= best.0 {
                    continue;
                }
                let offer = |child: Value,
                                 factor: Option<Value>,
                                 atom: Option<Value>,
                                 combine: Combine,
                                 this: &Self,
                                 history: &mut Vec<Reduction>,
                                 next: &mut Vec<Reduction>,
                                 best: &mut (u32, usize)| {
                    if child == 0 || child > limit || child >= value {
                        return;
                    }
                    let mut cost = base_cost;
                    for operand in [factor, atom].into_iter().flatten() {
                        match this.operand_cost(operand) {
                            Some(operand_cost) => cost += operand_cost,
                            None => return,
                        }
                    }
                    let reduction = Reduction {
                        value: child,
                        cost,
                        parent: state,
                        factor,
                        atom,
                        combine,
                        rank: 0.0,
                    };
                    if let Some(terminal) = this.terminal_cost(child) {
                        if cost + terminal < best.0 {
                            *best = (cost + terminal, history.len());
                            history.push(reduction);
                        }
                        return;
                    }
                    if cost + 2 >= best.0 {
                        return;
                    }
                    let rank = cost as f64 + alpha * (child as f64).log2();
                    if next.len() == width && rank >= next[width - 1].rank {
                        return;
                    }
                    if let Some(position) = next.iter().position(|other| other.value == child) {
                        if next[position].cost <= cost {
                            return;
                        }
                        next.remove(position);
                    }
                    let position = next.partition_point(|other| other.rank <= rank);
                    next.insert(position, Reduction { rank, ..reduction });
                    next.truncate(width);
                };
                for &a in &members {
                    if a == 1 {
                        continue;
                    }
                    let combine = if value > a {
                        Combine::Add
                    } else {
                        Combine::Reverse
                    };
                    offer(
                        value.abs_diff(a),
                        None,
                        Some(a),
                        combine,
                        self,
                        &mut history,
                        &mut next,
                        &mut best,
                    );
                    if a <= limit - value {
                        let sum = a + value;
                        if self.terminal_cost(sum).is_some() {
                            offer(
                                sum,
                                None,
                                Some(a),
                                Combine::Subtract,
                                self,
                                &mut history,
                                &mut next,
                                &mut best,
                            );
                        }
                    }
                    if a >= value {
                        continue;
                    }
                    let (quotient, remainder) = (value / a, value % a);
                    if remainder == 0 {
                        offer(
                            quotient,
                            Some(a),
                            None,
                            Combine::Add,
                            self,
                            &mut history,
                            &mut next,
                            &mut best,
                        );
                        continue;
                    }
                    if self.terminal_cost(remainder).is_some() {
                        offer(
                            quotient,
                            Some(a),
                            Some(remainder),
                            Combine::Add,
                            self,
                            &mut history,
                            &mut next,
                            &mut best,
                        );
                    }
                    if a - remainder <= limit - value && self.terminal_cost(a - remainder).is_some()
                    {
                        offer(
                            quotient + 1,
                            Some(a),
                            Some(a - remainder),
                            Combine::Subtract,
                            self,
                            &mut history,
                            &mut next,
                            &mut best,
                        );
                    }
                }
            }
            front.clear();
            for reduction in next.drain(..) {
                front.push(history.len());
                history.push(reduction);
            }
        }
        if best.1 == usize::MAX {
            return false;
        }
        // Materialize from the cheap remainder back up to the target.
        let mut state = best.1;
        let mut value = history[state].value;
        self.push_one_step(value);
        while history[state].parent != usize::MAX {
            let reduction = history[state];
            if let Some(factor) = reduction.factor {
                self.push_one_step(factor);
                let product = value * factor;
                self.push(product, Definition::new(Operator::Multiply, value, factor));
                value = product;
            }
            if let Some(atom) = reduction.atom {
                self.push_one_step(atom);
                let parent = history[reduction.parent].value;
                let definition = match reduction.combine {
                    Combine::Add => Definition::new(Operator::Add, value, atom),
                    Combine::Subtract => Definition::new(Operator::Subtract, value, atom),
                    Combine::Reverse => Definition::new(Operator::Subtract, atom, value),
                };
                self.push(parent, definition);
                value = parent;
            }
            state = reduction.parent;
        }
        debug_assert_eq!(value, target);
        true
    }

    /// `target = A * B ± r` or `target = x ± d` by estimated cost; parts are built recursively.
    fn decompose(&mut self, target: Value) {
        enum Plan {
            Sum(Value, Value),
            Difference(Value, Value),
            Product {
                factor: Value,
                cofactor: Value,
                residual: Value,
                add: bool,
            },
        }
        let scan_started = Instant::now();
        let mut best_cost = f64::INFINITY;
        let mut best: Option<Plan> = None;
        let member_count = self.pool.members().len();
        for index in 0..member_count {
            let partner = self.pool.members()[index];
            let plan = if partner >= target / 2 && partner < target {
                Some(Plan::Sum(partner, target - partner))
            } else if partner > target && partner - target < target {
                Some(Plan::Difference(partner, partner - target))
            } else {
                None
            };
            if let Some(plan) = plan {
                let difference = match plan {
                    Plan::Sum(_, difference) | Plan::Difference(_, difference) => difference,
                    Plan::Product { .. } => unreachable!(),
                };
                let cost = 1.0 + self.estimate(difference) + self.random.unit() * 0.3;
                if cost < best_cost {
                    best_cost = cost;
                    best = Some(plan);
                }
            }
        }
        let key_count = self.pool.one_step_keys().len();
        let mut factors: Vec<Value> = self.pool.members().to_vec();
        if key_count <= self.settings.factor_budget {
            factors.extend_from_slice(self.pool.one_step_keys());
        } else {
            for _ in 0..self.settings.factor_budget {
                factors.push(self.pool.one_step_keys()[self.random.below(key_count)]);
            }
        }
        factors.retain(|&factor| factor >= 2 && factor.saturating_mul(factor) <= target);
        for factor in factors {
            let factor_cost = self.estimate(factor);
            let (quotient, remainder) = (target / factor, target % factor);
            let mut options = [(quotient, remainder, true), (0, 0, false)];
            let mut option_count = 1;
            if remainder > 0 {
                if let Some(product) = factor.checked_mul(quotient + 1) {
                    if product <= self.pool.value_limit() {
                        options[1] = (quotient + 1, product - target, false);
                        option_count = 2;
                    }
                }
            }
            for &(cofactor, residual, add) in &options[..option_count] {
                let product = factor * cofactor;
                let product_cost = if self.pool.contains(product) {
                    0.0
                } else {
                    1.0 + factor_cost + self.estimate(cofactor)
                };
                let residual_cost = if residual > 0 {
                    1.0 + self.estimate(residual)
                } else {
                    0.0
                };
                let cost = product_cost + residual_cost + self.random.unit() * 0.3;
                if cost < best_cost {
                    best_cost = cost;
                    best = Some(Plan::Product {
                        factor,
                        cofactor,
                        residual,
                        add,
                    });
                }
            }
        }
        let scan_seconds = scan_started.elapsed().as_secs_f64();
        record(|stats| stats.decompose_scan_seconds += scan_seconds);
        match best {
            Some(Plan::Sum(partner, difference)) => {
                self.build(difference);
                self.push(target, Definition::new(Operator::Add, partner, difference));
            }
            Some(Plan::Difference(partner, difference)) => {
                self.build(difference);
                self.push(
                    target,
                    Definition::new(Operator::Subtract, partner, difference),
                );
            }
            Some(Plan::Product {
                factor,
                cofactor,
                residual,
                add,
            }) => {
                let product = factor * cofactor;
                if !self.pool.contains(product) {
                    self.build(factor);
                    self.build(cofactor);
                    self.push(
                        product,
                        Definition::new(Operator::Multiply, factor, cofactor),
                    );
                }
                if residual > 0 {
                    self.build(residual);
                    let operator = if add {
                        Operator::Add
                    } else {
                        Operator::Subtract
                    };
                    self.push(target, Definition::new(operator, product, residual));
                }
            }
            None => {
                let half = target / 2;
                self.build(half);
                self.push(2 * half, Definition::new(Operator::Add, half, half));
                if target % 2 == 1 {
                    self.build(1);
                    self.push(target, Definition::new(Operator::Add, 2 * half, 1));
                }
            }
        }
    }
}
