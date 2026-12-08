//! Ruin-and-recreate local search over the set of values a program computes.
//!
//! A program is identified with the set of values it computes: any set from which every member
//! can be derived (in some order) from the starting values, and which contains every target, is a
//! valid program once it is ordered and fitted into the registers. A move removes a few values,
//! keeps whatever is still derivable, drops intermediates that lost their support, and re-derives
//! the missing targets as cheaply as the remaining set allows.

use std::time::Instant;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arithmetic::{Definition, Operator, Value, apply, find_definition, partner_candidates};
use crate::puzzle::{Instruction, Task, replay};
use crate::random::Random;
use crate::schedule::Graph;

pub struct Problem {
    starting_values: Vec<Value>,
    start_set: FxHashSet<Value>,
    targets: Vec<Value>,
    value_limit: Value,
    registers: usize,
}

impl Problem {
    pub fn new(task: &Task) -> Problem {
        let start_set: FxHashSet<Value> = task.starting_values.iter().copied().collect();
        let mut targets: Vec<Value> = task
            .targets
            .iter()
            .copied()
            .filter(|target| !start_set.contains(target))
            .collect();
        targets.sort_unstable();
        targets.dedup();
        Problem {
            starting_values: task.starting_values.clone(),
            targets,
            start_set,
            value_limit: task.value_limit,
            registers: task.registers,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Settings {
    pub max_removed: usize,
    pub estimate_base: f64,
    pub estimate_per_bit: f64,
    pub register_penalty: f64,
    pub options_kept: usize,
    pub schedule_restarts: usize,
    /// Order-annealing moves while evaluating a candidate that does not fit the registers.
    pub order_anneal_iterations: usize,
    pub temperature_start: f64,
    pub temperature_end: f64,
    /// Values up to this size never expire in the windowed construction.
    pub small_limit: Value,
    /// Pair-table entries sampled when looking for a three-step derivation.
    pub three_step_budget: usize,
    /// Pair-table entries sampled as near-miss product factors (all closure values are always tried).
    pub factor_budget: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            max_removed: 4,
            estimate_base: 2.0,
            estimate_per_bit: 0.12,
            register_penalty: 4.0,
            options_kept: 6,
            schedule_restarts: 3,
            order_anneal_iterations: 1_000,
            temperature_start: 0.6,
            temperature_end: 0.05,
            small_limit: 4_096,
            three_step_budget: 5_000,
            factor_budget: 2_000,
        }
    }
}

/// Values derived so far, each with one definition, in dependency order.
struct Closure {
    available: FxHashSet<Value>,
    list: Vec<Value>,
    nodes: Vec<(Value, Definition)>,
}

impl Closure {
    fn new(problem: &Problem) -> Closure {
        let mut list: Vec<Value> = Vec::new();
        for &value in &problem.starting_values {
            if !list.contains(&value) {
                list.push(value);
            }
        }
        Closure {
            available: problem.start_set.clone(),
            list,
            nodes: Vec::new(),
        }
    }

    /// Make an already-computed value usable without recording a new node for it.
    fn make_available(&mut self, value: Value) {
        if self.available.insert(value) {
            self.list.push(value);
        }
    }

    fn push(&mut self, value: Value, definition: Definition) {
        if self.available.insert(value) {
            self.list.push(value);
            self.nodes.push((value, definition));
        }
    }
}

/// Derive as many of `values` as possible from the starting values.
fn generate(problem: &Problem, values: &[Value]) -> Closure {
    let mut closure = Closure::new(problem);
    let mut pending: Vec<Value> = values
        .iter()
        .copied()
        .filter(|value| !problem.start_set.contains(value))
        .collect();
    pending.sort_unstable();
    pending.dedup();
    loop {
        let before = pending.len();
        pending.retain(
            |&value| match find_definition(value, &closure.available, &closure.list) {
                Some(definition) => {
                    closure.push(value, definition);
                    false
                }
                None => true,
            },
        );
        if pending.is_empty() || pending.len() == before {
            return closure;
        }
    }
}

/// Everything one instruction away from the closure (and not in it).
struct PairTable {
    results: FxHashMap<Value, Definition>,
    /// Every value ever inserted, for uniform sampling (may include values that became available).
    keys: Vec<Value>,
}

impl PairTable {
    fn build(closure: &Closure, value_limit: Value) -> PairTable {
        let mut table = PairTable {
            results: FxHashMap::default(),
            keys: Vec::new(),
        };
        table
            .results
            .reserve(closure.list.len() * closure.list.len() * 2);
        for (index, &value) in closure.list.iter().enumerate() {
            for &other in &closure.list[..=index] {
                table.add_pair(value, other, value_limit);
            }
        }
        table
            .results
            .retain(|value, _| !closure.available.contains(value));
        table
    }

    fn add_value(&mut self, closure: &Closure, value: Value, value_limit: Value) {
        self.results.remove(&value);
        for &other in &closure.list {
            self.add_pair(value, other, value_limit);
        }
    }

    fn add_pair(&mut self, a: Value, b: Value, value_limit: Value) {
        let (larger, smaller) = if a >= b { (a, b) } else { (b, a) };
        for (operator, left, right) in [
            (Operator::Add, larger, smaller),
            (Operator::Multiply, larger, smaller),
            (Operator::Subtract, larger, smaller),
            (Operator::Divide, larger, smaller),
        ] {
            if let Some(result) = apply(operator, left, right, value_limit) {
                if let std::collections::hash_map::Entry::Vacant(entry) = self.results.entry(result)
                {
                    entry.insert(Definition::new(operator, left, right));
                    self.keys.push(result);
                }
            }
        }
    }

    fn get(&self, closure: &Closure, value: Value) -> Option<Definition> {
        if closure.available.contains(&value) {
            None
        } else {
            self.results.get(&value).copied()
        }
    }
}

struct Repairer<'a> {
    problem: &'a Problem,
    settings: &'a Settings,
    closure: Closure,
    pairs: PairTable,
    random: &'a mut Random,
    candidates: Vec<(Value, Definition)>,
}

impl Repairer<'_> {
    fn push(&mut self, value: Value, definition: Definition) {
        if self.closure.available.contains(&value) {
            return;
        }
        self.closure.push(value, definition);
        self.pairs
            .add_value(&self.closure, value, self.problem.value_limit);
    }

    fn estimate(&self, value: Value) -> f64 {
        if self.closure.available.contains(&value) {
            0.0
        } else if self.pairs.results.contains_key(&value) {
            1.0
        } else {
            self.settings.estimate_base
                + self.settings.estimate_per_bit * f64::from(64 - value.leading_zeros())
        }
    }

    /// Make `target` available, adding as few new values as the heuristics find.
    fn build(&mut self, target: Value) {
        if self.closure.available.contains(&target) {
            return;
        }
        if let Some(definition) =
            find_definition(target, &self.closure.available, &self.closure.list)
        {
            self.push(target, definition);
            return;
        }
        if let Some(definition) = self.pairs.get(&self.closure, target) {
            self.push(target, definition);
            return;
        }
        if self.two_step(target) || self.three_step(target) {
            return;
        }
        self.decompose(target);
    }

    /// `target = partner op helper` with `partner` available and `helper` one step away.
    fn two_step(&mut self, target: Value) -> bool {
        let mut options: Vec<(Value, Definition, Definition)> = Vec::new();
        let mut candidates = std::mem::take(&mut self.candidates);
        for index in 0..self.closure.list.len() {
            let partner = self.closure.list[index];
            partner_candidates(target, partner, self.problem.value_limit, &mut candidates);
            for &(helper, target_definition) in &candidates {
                if let Some(helper_definition) = self.pairs.get(&self.closure, helper) {
                    options.push((helper, helper_definition, target_definition));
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
        let (helper, helper_definition, target_definition) =
            options[self.random.below(options.len())];
        self.push(helper, helper_definition);
        self.push(target, target_definition);
        true
    }

    /// `target = first op second` with both one step away.
    fn three_step(&mut self, target: Value) -> bool {
        let mut options: Vec<(Value, Definition, Value, Definition, Definition)> = Vec::new();
        let mut candidates = std::mem::take(&mut self.candidates);
        let key_count = self.pairs.keys.len();
        let scan_all = key_count <= self.settings.three_step_budget;
        let scans = if scan_all {
            key_count
        } else {
            self.settings.three_step_budget
        };
        for scan in 0..scans {
            let first = self.pairs.keys[if scan_all {
                scan
            } else {
                self.random.below(key_count)
            }];
            if self.closure.available.contains(&first) {
                continue;
            }
            let Some(&first_definition) = self.pairs.results.get(&first) else {
                continue;
            };
            partner_candidates(target, first, self.problem.value_limit, &mut candidates);
            for &(second, target_definition) in &candidates {
                if second == first || self.closure.available.contains(&second) {
                    continue;
                }
                if let Some(&second_definition) = self.pairs.results.get(&second) {
                    options.push((
                        first,
                        first_definition,
                        second,
                        second_definition,
                        target_definition,
                    ));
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
        let (first, first_definition, second, second_definition, target_definition) =
            options[self.random.below(options.len())];
        self.push(first, first_definition);
        self.push(second, second_definition);
        self.push(target, target_definition);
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
        let mut best_cost = f64::INFINITY;
        let mut best: Option<Plan> = None;
        let noise = |random: &mut Random| random.unit() * 0.3;
        for index in 0..self.closure.list.len() {
            let partner = self.closure.list[index];
            if partner >= target / 2 && partner < target {
                let cost = 1.0 + self.estimate(target - partner) + noise(self.random);
                if cost < best_cost {
                    best_cost = cost;
                    best = Some(Plan::Sum(partner, target - partner));
                }
            } else if partner > target && partner - target < target {
                let cost = 1.0 + self.estimate(partner - target) + noise(self.random);
                if cost < best_cost {
                    best_cost = cost;
                    best = Some(Plan::Difference(partner, partner - target));
                }
            }
        }
        let key_count = self.pairs.keys.len();
        let mut factors: Vec<Value> = self.closure.list.clone();
        if key_count <= self.settings.factor_budget {
            factors.extend_from_slice(&self.pairs.keys);
        } else {
            for _ in 0..self.settings.factor_budget {
                factors.push(self.pairs.keys[self.random.below(key_count)]);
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
                    if product <= self.problem.value_limit {
                        options[1] = (quotient + 1, product - target, false);
                        option_count = 2;
                    }
                }
            }
            for &(cofactor, residual, add) in &options[..option_count] {
                let product = factor * cofactor;
                let product_cost = if self.closure.available.contains(&product) {
                    0.0
                } else {
                    1.0 + factor_cost + self.estimate(cofactor)
                };
                let residual_cost = if residual > 0 {
                    1.0 + self.estimate(residual)
                } else {
                    0.0
                };
                let cost = product_cost + residual_cost + noise(self.random);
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
                if !self.closure.available.contains(&product) {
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

/// Keep only nodes some target depends on (order preserved).
fn prune_dead(problem: &Problem, nodes: &[(Value, Definition)]) -> Vec<(Value, Definition)> {
    let definition_of: FxHashMap<Value, Definition> = nodes.iter().copied().collect();
    let mut needed: FxHashSet<Value> = FxHashSet::default();
    let mut stack: Vec<Value> = problem.targets.clone();
    while let Some(value) = stack.pop() {
        if problem.start_set.contains(&value) || !needed.insert(value) {
            continue;
        }
        if let Some(definition) = definition_of.get(&value) {
            stack.push(definition.left);
            stack.push(definition.right);
        }
    }
    nodes
        .iter()
        .copied()
        .filter(|(value, _)| needed.contains(value))
        .collect()
}

/// Derive `values` and repair every missing target; returns the pruned node list.
fn recreate(
    problem: &Problem,
    settings: &Settings,
    values: &[Value],
    random: &mut Random,
) -> Vec<(Value, Definition)> {
    let closure = generate(problem, values);
    let missing: Vec<Value> = problem
        .targets
        .iter()
        .copied()
        .filter(|target| !closure.available.contains(target))
        .collect();
    if missing.is_empty() {
        return prune_dead(problem, &closure.nodes);
    }
    let pairs = PairTable::build(&closure, problem.value_limit);
    let mut repairer = Repairer {
        problem,
        settings,
        closure,
        pairs,
        random,
        candidates: Vec::with_capacity(8),
    };
    for target in missing {
        repairer.build(target);
    }
    prune_dead(problem, &repairer.closure.nodes)
}

/// Build targets in ascending order, reusing only starting values, small values (at most
/// `small_limit`) and values created for the last `window` targets. Older values expire, which bounds
/// how long values stay live and so keeps register pressure low.
fn construct_windowed(
    problem: &Problem,
    settings: &Settings,
    window: usize,
    small_limit: Value,
    random: &mut Random,
) -> Vec<(Value, Definition)> {
    let mut all_nodes: Vec<(Value, Definition)> = Vec::new();
    let mut all_values: FxHashSet<Value> = FxHashSet::default();
    let mut small_values: Vec<Value> = Vec::new();
    let mut values_per_target: Vec<Vec<Value>> = Vec::new();
    for &target in &problem.targets {
        if all_values.contains(&target) {
            values_per_target.push(Vec::new());
            continue;
        }
        let mut closure = Closure::new(problem);
        for &value in &small_values {
            closure.make_available(value);
        }
        let recent = values_per_target.len().saturating_sub(window);
        for values in &values_per_target[recent..] {
            for &value in values {
                closure.make_available(value);
            }
        }
        let pairs = PairTable::build(&closure, problem.value_limit);
        let mut repairer = Repairer {
            problem,
            settings,
            closure,
            pairs,
            random: &mut *random,
            candidates: Vec::with_capacity(8),
        };
        repairer.build(target);
        let mut created = Vec::new();
        for &(value, definition) in &repairer.closure.nodes {
            if !all_values.insert(value) {
                continue;
            }
            all_nodes.push((value, definition));
            if value <= small_limit {
                small_values.push(value);
            } else {
                created.push(value);
            }
        }
        values_per_target.push(created);
    }
    prune_dead(problem, &all_nodes)
}

struct Evaluated {
    nodes: Vec<(Value, Definition)>,
    peak: usize,
    objective: f64,
}

fn evaluate(
    problem: &Problem,
    settings: &Settings,
    nodes: Vec<(Value, Definition)>,
    random: &mut Random,
) -> Evaluated {
    let graph = Graph::new(&nodes, &problem.starting_values);
    let (_, peak) = graph.best_order(
        random,
        settings.schedule_restarts,
        settings.order_anneal_iterations,
        problem.registers,
    );
    let excess = peak.saturating_sub(problem.registers) as f64;
    let objective = nodes.len() as f64 + settings.register_penalty * excess;
    Evaluated {
        nodes,
        peak,
        objective,
    }
}

fn emit(
    problem: &Problem,
    nodes: &[(Value, Definition)],
    random: &mut Random,
) -> Option<Vec<Instruction>> {
    let graph = Graph::new(nodes, &problem.starting_values);
    let (order, peak) = graph.best_order(random, 200, 50_000, problem.registers);
    if peak > problem.registers {
        return None;
    }
    graph.emit(&order, problem.registers)
}

pub struct Outcome {
    pub program: Option<Vec<Instruction>>,
    pub start_length: Option<usize>,
    pub iterations: u64,
}

/// Improve `task`'s program for `seconds`; returns the best valid program found if it beats the input.
pub fn improve(task: &Task, settings: &Settings, seconds: f64, seed: u64) -> Outcome {
    let problem = Problem::new(task);
    let mut random = Random::new(seed ^ fxhash_str(&task.id));
    let start_length = task
        .program
        .as_ref()
        .filter(|program| replay(task, program).is_ok())
        .map(Vec::len);

    let mut seeds: Vec<Vec<Value>> = vec![Vec::new()];
    if let Some(program) = &task.program {
        if let Ok(computed) = replay(task, program) {
            seeds.push(computed);
        }
    }
    let mut current: Option<Evaluated> = None;
    let debug = std::env::var_os("ELF_DEBUG").is_some();
    let mut seed_nodes: Vec<(String, Vec<(Value, Definition)>)> = Vec::new();
    for values in seeds {
        seed_nodes.push((
            format!("{} values", values.len()),
            recreate(&problem, settings, &values, &mut random),
        ));
    }
    for window in [1, 2, 4] {
        let nodes = construct_windowed(
            &problem,
            settings,
            window,
            settings.small_limit,
            &mut random,
        );
        seed_nodes.push((format!("window {window}"), nodes));
    }
    for (label, nodes) in seed_nodes {
        let evaluated = evaluate(&problem, settings, nodes, &mut random);
        if debug {
            eprintln!(
                "{} seed {} -> {} nodes, peak {}",
                task.id,
                label,
                evaluated.nodes.len(),
                evaluated.peak
            );
        }
        if current
            .as_ref()
            .is_none_or(|existing| evaluated.objective < existing.objective)
        {
            current = Some(evaluated);
        }
    }
    let mut current = current.expect("at least one seed");
    let mut best_length = start_length.unwrap_or(usize::MAX);
    let mut best_program: Option<Vec<Instruction>> = None;
    if current.peak <= problem.registers && current.nodes.len() < best_length {
        if let Some(program) = emit(&problem, &current.nodes, &mut random) {
            best_length = program.len();
            best_program = Some(program);
        }
    }

    let started = Instant::now();
    let mut iterations = 0u64;
    loop {
        let elapsed = started.elapsed().as_secs_f64();
        if elapsed >= seconds {
            break;
        }
        iterations += 1;
        let progress = elapsed / seconds;
        let temperature = settings.temperature_start
            * (settings.temperature_end / settings.temperature_start).powf(progress);

        let mut values: Vec<Value> = current.nodes.iter().map(|(value, _)| *value).collect();
        let removed = 1 + random.below(settings.max_removed.min(values.len().max(1)));
        for _ in 0..removed {
            if values.is_empty() {
                break;
            }
            let index = random.below(values.len());
            values.swap_remove(index);
        }
        let nodes = recreate(&problem, settings, &values, &mut random);
        let candidate = evaluate(&problem, settings, nodes, &mut random);
        let delta = candidate.objective - current.objective;
        if delta <= 0.0 || random.unit() < (-delta / temperature).exp() {
            current = candidate;
            if current.peak <= problem.registers && current.nodes.len() < best_length {
                if let Some(program) = emit(&problem, &current.nodes, &mut random) {
                    best_length = program.len();
                    best_program = Some(program);
                }
            }
        }
    }
    if debug {
        eprintln!(
            "{} end: current {} nodes, peak {}, best {}, iterations {}",
            task.id,
            current.nodes.len(),
            current.peak,
            best_length,
            iterations
        );
    }
    Outcome {
        program: best_program,
        start_length,
        iterations,
    }
}

fn fxhash_str(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x1000_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(starting_values: Vec<Value>, targets: Vec<Value>, value_limit: Value) -> Task {
        Task {
            id: "test".into(),
            starting_values,
            targets,
            value_limit,
            registers: 48,
            program: None,
        }
    }

    #[test]
    fn construction_and_search_produce_valid_programs() {
        let cases = [
            task(vec![3], vec![1, 2, 5, 8], 9),
            task(
                vec![776, 1324, 1429],
                vec![146607961507, 216294434497, 271402506729, 306550480001],
                1263487930123,
            ),
            task(
                vec![2, 6, 16, 24],
                vec![2563, 5744, 7894, 15588, 22583, 23368, 26760, 29435],
                1321271724,
            ),
        ];
        for case in cases {
            let outcome = improve(&case, &Settings::default(), 0.2, 3);
            let program = outcome.program.expect("a program from scratch");
            let computed = replay(&case, &program).expect("valid program");
            assert_eq!(computed.len(), program.len());
        }
    }
}
