//! Backward beam construction: reduce each target to a cheap dictionary value.
//!
//! Targets are built one at a time (ascending). For each, a dictionary holds every value reachable
//! in 0, 1 or 2 instructions from a bounded set of leaves: a palette (1, powers of two, small odd
//! numbers), the starting values, earlier targets and recently built values. A beam search then
//! walks backward from the target with reductions `v = c * f ± a` / `v = a - c * f` (f, a from the
//! dictionary) until the remaining value `c` is itself in the dictionary, ranking partial
//! reductions by instructions spent plus `alpha * log2(remaining)`. Large multipliers (powers of
//! two up to 2^48, any dictionary value) remove many bits per step.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arithmetic::{Definition, Operator, Value, apply};
use crate::random::Random;

/// Tunables of one beam construction.
#[derive(Clone, Copy, Debug)]
pub struct BeamSettings {
    /// Partial reductions kept per depth.
    pub width: usize,
    /// Weight of log2(remaining value) against instructions spent.
    pub alpha: f64,
    /// Leaf budget after adding previous targets (largest first).
    pub leaves_with_targets: usize,
    /// Leaf budget after adding the most recently built values.
    pub leaves_with_recent: usize,
    /// Order in which targets are built (each can reuse the ones built before it).
    pub order: TargetOrder,
}

#[derive(Clone, Copy, Debug)]
pub enum TargetOrder {
    Ascending,
    Descending,
    /// Shuffled with this seed.
    Shuffled(u64),
}

impl Default for BeamSettings {
    fn default() -> Self {
        BeamSettings {
            width: 3,
            alpha: 0.18,
            leaves_with_targets: 52,
            leaves_with_recent: 56,
            order: TargetOrder::Ascending,
        }
    }
}

const NONE: u32 = u32::MAX;
const MAX_DEPTH: usize = 20;
const POWER_EXPONENTS: [u32; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32, 40, 48];
const SMALL_ODD: [Value; 11] = [3, 5, 7, 9, 11, 13, 15, 17, 19, 23, 31];

#[derive(Clone, Copy)]
struct Entry {
    value: Value,
    /// Instructions needed to build it from the leaves (0, 1 or 2).
    cost: u8,
    operator: Operator,
    left: u32,
    right: u32,
}

/// Every value reachable in at most two instructions from the leaves (level 2: one level-1 value
/// combined with one leaf).
struct Dictionary {
    value_limit: Value,
    entries: Vec<Entry>,
    index: FxHashMap<Value, u32>,
    /// Entries of each cost level, sorted by value.
    sorted: [Vec<(Value, u32)>; 3],
    leaf_count: usize,
    level_one_end: usize,
}

impl Dictionary {
    fn new(value_limit: Value) -> Dictionary {
        Dictionary {
            value_limit,
            entries: Vec::new(),
            index: FxHashMap::default(),
            sorted: [Vec::new(), Vec::new(), Vec::new()],
            leaf_count: 0,
            level_one_end: 0,
        }
    }

    fn add(&mut self, value: Value, cost: u8, operator: Operator, left: u32, right: u32) {
        if value == 0 || value > self.value_limit || self.index.contains_key(&value) {
            return;
        }
        self.index.insert(value, self.entries.len() as u32);
        self.entries.push(Entry {
            value,
            cost,
            operator,
            left,
            right,
        });
    }

    fn combine(&mut self, first: usize, second: usize, cost: u8) {
        let (a, b) = (self.entries[first].value, self.entries[second].value);
        let (first, second) = (first as u32, second as u32);
        if let Some(sum) = a.checked_add(b) {
            self.add(sum, cost, Operator::Add, first, second);
        }
        if a > b {
            self.add(a - b, cost, Operator::Subtract, first, second);
        } else if b > a {
            self.add(b - a, cost, Operator::Subtract, second, first);
        }
        if let Some(product) = a.checked_mul(b) {
            self.add(product, cost, Operator::Multiply, first, second);
        }
        if a > b && a % b == 0 {
            self.add(a / b, cost, Operator::Divide, first, second);
        }
        if b > a && b % a == 0 {
            self.add(b / a, cost, Operator::Divide, second, first);
        }
    }

    fn build(&mut self, leaves: &[Value]) {
        self.entries.clear();
        self.index.clear();
        for level in &mut self.sorted {
            level.clear();
        }
        for &leaf in leaves {
            self.add(leaf, 0, Operator::Add, NONE, NONE);
        }
        self.leaf_count = self.entries.len();
        for first in 0..self.leaf_count {
            for second in 0..=first {
                self.combine(first, second, 1);
            }
        }
        self.level_one_end = self.entries.len();
        for first in self.leaf_count..self.level_one_end {
            for second in 0..self.leaf_count {
                self.combine(first, second, 2);
            }
        }
        for (position, entry) in self.entries.iter().enumerate() {
            self.sorted[entry.cost as usize].push((entry.value, position as u32));
        }
        for level in &mut self.sorted {
            level.sort_unstable();
        }
    }

    fn get(&self, value: Value) -> Option<u32> {
        self.index.get(&value).copied()
    }

    /// Instructions to use an entry as an operand: the operation itself plus building the entry.
    fn operand_cost(&self, entry: u32) -> u32 {
        if entry == NONE {
            0
        } else {
            1 + self.entries[entry as usize].cost as u32
        }
    }
}

/// How a state's parent value is rebuilt from the state's value `c`:
/// `base = c * factor` (or `c`), then `base + atom`, `base - atom` or `atom - base`.
#[derive(Clone, Copy)]
enum Combine {
    Add,
    Subtract,
    Reverse,
}

#[derive(Clone, Copy)]
struct Link {
    factor: u32,
    atom: u32,
    combine: Combine,
}

#[derive(Clone, Copy)]
struct State {
    value: Value,
    cost: u32,
    parent: usize,
    link: Link,
    rank: f64,
}

struct Search<'a> {
    dictionary: &'a Dictionary,
    settings: &'a BeamSettings,
    best: u32,
    end: usize,
    terminal: u32,
    history: Vec<State>,
    next: Vec<State>,
    visited: FxHashMap<Value, u32>,
}

impl<'a> Search<'a> {
    fn new(dictionary: &'a Dictionary, settings: &'a BeamSettings) -> Search<'a> {
        Search {
            dictionary,
            settings,
            best: u32::MAX,
            end: usize::MAX,
            terminal: NONE,
            history: Vec::new(),
            next: Vec::new(),
            visited: FxHashMap::default(),
        }
    }

    fn offer(&mut self, parent: usize, value: Value, factor: u32, atom: u32, combine: Combine) {
        if value == 0 || value > self.dictionary.value_limit {
            return;
        }
        let cost = self.history[parent].cost
            + self.dictionary.operand_cost(factor)
            + self.dictionary.operand_cost(atom);
        if cost >= self.best {
            return;
        }
        let link = Link {
            factor,
            atom,
            combine,
        };
        if let Some(entry) = self.dictionary.get(value) {
            let total = cost + self.dictionary.entries[entry as usize].cost as u32;
            if total < self.best {
                self.best = total;
                self.end = self.history.len();
                self.terminal = entry;
                self.history.push(State {
                    value,
                    cost,
                    parent,
                    link,
                    rank: 0.0,
                });
            }
            return;
        }
        if cost + 3 >= self.best || value >= self.history[parent].value {
            return;
        }
        let rank = cost as f64 + self.settings.alpha * (value as f64).log2();
        if self.next.len() == self.settings.width && rank >= self.next.last().expect("full").rank {
            return;
        }
        if self.visited.get(&value).is_some_and(|&seen| seen <= cost) {
            return;
        }
        if let Some(position) = self.next.iter().position(|state| state.value == value) {
            if self.next[position].cost <= cost {
                return;
            }
            self.next.remove(position);
        }
        let position = self.next.partition_point(|state| state.rank <= rank);
        self.next.insert(
            position,
            State {
                value,
                cost,
                parent,
                link,
                rank,
            },
        );
        self.next.truncate(self.settings.width);
    }

    /// `value = c * 2^k (op) atom` with the largest power of two (at least 16) dividing `value`.
    fn shifted(&mut self, parent: usize, value: Value, atom: u32, combine: Combine) {
        let mut exponent = value.trailing_zeros();
        while exponent >= 4 {
            if let Some(factor) = self.dictionary.get(1 << exponent) {
                self.offer(parent, value >> exponent, factor, atom, combine);
                return;
            }
            exponent -= 1;
        }
    }

    fn expand(&mut self, parent: usize) {
        let dictionary = self.dictionary;
        let value = self.history[parent].value;
        let limit = dictionary.value_limit;
        // value = c ± a with a a dictionary value near value.
        for level in &dictionary.sorted {
            let position = level.partition_point(|&(entry_value, _)| entry_value < value);
            for offset in -4isize..4 {
                let index = position as isize + offset;
                if index < 0 || index as usize >= level.len() {
                    continue;
                }
                let (a, entry) = level[index as usize];
                let combine = if value > a {
                    Combine::Add
                } else {
                    Combine::Reverse
                };
                self.offer(parent, value.abs_diff(a), NONE, entry, combine);
            }
        }
        for entry in 0..dictionary.level_one_end {
            let a = dictionary.entries[entry].value;
            if a == 1 {
                continue;
            }
            let entry = entry as u32;
            let difference = value.abs_diff(a);
            if difference > 0 {
                let combine = if value > a {
                    Combine::Add
                } else {
                    Combine::Reverse
                };
                if dictionary.get(difference).is_some() {
                    self.offer(parent, difference, NONE, entry, combine);
                }
                if difference & 15 == 0 {
                    self.shifted(parent, difference, entry, combine);
                }
            }
            if a <= limit - value {
                let sum = a + value;
                if dictionary.get(sum).is_some() {
                    self.offer(parent, sum, NONE, entry, Combine::Subtract);
                }
                if sum & 15 == 0 {
                    self.shifted(parent, sum, entry, Combine::Subtract);
                }
            }
            if a >= value {
                continue;
            }
            let (quotient, remainder) = (value / a, value % a);
            if remainder == 0 {
                self.offer(parent, quotient, entry, NONE, Combine::Add);
                continue;
            }
            if let Some(atom) = dictionary.get(remainder) {
                self.offer(parent, quotient, entry, atom, Combine::Add);
            }
            if a - remainder <= limit - value {
                if let Some(atom) = dictionary.get(a - remainder) {
                    self.offer(parent, quotient + 1, entry, atom, Combine::Subtract);
                }
            }
            // value ≈ a * b for a dictionary b near the quotient: reduce to the error.
            if (entry as usize) < dictionary.leaf_count && quotient > 64 {
                for level in &dictionary.sorted {
                    let position =
                        level.partition_point(|&(entry_value, _)| entry_value < quotient);
                    for index in position.saturating_sub(1)..(position + 1).min(level.len()) {
                        let b = level[index].0;
                        let Some(product) = a.checked_mul(b) else {
                            continue;
                        };
                        if product == value || product > limit {
                            continue;
                        }
                        if let Some(atom) = dictionary.get(product) {
                            let combine = if product < value {
                                Combine::Add
                            } else {
                                Combine::Reverse
                            };
                            self.offer(parent, product.abs_diff(value), NONE, atom, combine);
                        }
                    }
                }
            }
        }
    }

    fn run(&mut self, target: Value) {
        self.history.push(State {
            value: target,
            cost: 0,
            parent: usize::MAX,
            link: Link {
                factor: NONE,
                atom: NONE,
                combine: Combine::Add,
            },
            rank: 0.0,
        });
        if let Some(entry) = self.dictionary.get(target) {
            self.end = 0;
            self.terminal = entry;
            self.best = self.dictionary.entries[entry as usize].cost as u32;
            return;
        }
        let mut front = vec![0usize];
        for _ in 0..MAX_DEPTH {
            if front.is_empty() {
                break;
            }
            self.next.clear();
            for &state in &front {
                if self.history[state].cost.saturating_add(3) < self.best {
                    self.expand(state);
                }
            }
            front.clear();
            for state in std::mem::take(&mut self.next) {
                if state.cost.saturating_add(3) >= self.best {
                    continue;
                }
                self.visited.insert(state.value, state.cost);
                front.push(self.history.len());
                self.history.push(state);
            }
        }
    }
}

/// The values built so far, in creation order (each defined from earlier values).
struct Builder {
    value_limit: Value,
    known: FxHashSet<Value>,
    nodes: Vec<(Value, Definition)>,
}

impl Builder {
    fn make(&mut self, operator: Operator, left: Value, right: Value) -> Value {
        let value =
            apply(operator, left, right, self.value_limit).expect("legal construction step");
        if self.known.insert(value) {
            self.nodes
                .push((value, Definition::new(operator, left, right)));
        }
        value
    }

    fn power_of_two(&mut self, exponent: u32) -> Value {
        let value: Value = 1 << exponent;
        if self.known.contains(&value) {
            return value;
        }
        if exponent == 1 {
            return self.make(Operator::Add, 1, 1);
        }
        let low = self.power_of_two(exponent / 2);
        let high = self.power_of_two(exponent - exponent / 2);
        self.make(Operator::Multiply, low, high)
    }

    /// Double-and-add from 1 (fallback and small constants).
    fn binary(&mut self, value: Value) -> Value {
        if self.known.contains(&value) {
            return value;
        }
        let half = self.binary(value / 2);
        let twice = self.make(Operator::Add, half, half);
        if value % 2 == 1 {
            self.make(Operator::Add, twice, 1)
        } else {
            twice
        }
    }

    fn materialize(&mut self, dictionary: &Dictionary, entry: u32) -> Value {
        let entry = dictionary.entries[entry as usize];
        if self.known.contains(&entry.value) {
            return entry.value;
        }
        let left = self.materialize(dictionary, entry.left);
        let right = self.materialize(dictionary, entry.right);
        self.make(entry.operator, left, right)
    }
}

/// Build every target; returns definitions in creation order (unused palette values included,
/// for the caller to prune).
pub fn construct(
    starting_values: &[Value],
    targets: &[Value],
    value_limit: Value,
    settings: &BeamSettings,
) -> Vec<(Value, Definition)> {
    let mut builder = Builder {
        value_limit,
        known: starting_values.iter().copied().collect(),
        nodes: Vec::new(),
    };
    if !builder.known.contains(&1) {
        builder.make(Operator::Divide, starting_values[0], starting_values[0]);
    }
    let mut palette: Vec<Value> = vec![1];
    for exponent in POWER_EXPONENTS {
        if (1 as Value) << exponent <= value_limit {
            palette.push(builder.power_of_two(exponent));
        }
    }
    for odd in SMALL_ODD {
        if odd > value_limit {
            continue;
        }
        if !builder.known.contains(&odd) {
            if (odd + 1).is_power_of_two() && builder.known.contains(&(odd + 1)) {
                builder.make(Operator::Subtract, odd + 1, 1);
            } else if odd > 8
                && odd < 16
                && builder.known.contains(&(odd - 8))
                && builder.known.contains(&8)
            {
                builder.make(Operator::Add, odd - 8, 8);
            } else if odd > 16 && builder.known.contains(&(odd - 16)) && builder.known.contains(&16)
            {
                builder.make(Operator::Add, odd - 16, 16);
            } else {
                builder.binary(odd);
            }
        }
        palette.push(odd);
    }

    let mut ordered: Vec<Value> = targets.to_vec();
    match settings.order {
        TargetOrder::Ascending => ordered.sort_unstable(),
        TargetOrder::Descending => ordered.sort_unstable_by(|a, b| b.cmp(a)),
        TargetOrder::Shuffled(seed) => {
            let mut random = Random::new(seed);
            for index in (1..ordered.len()).rev() {
                ordered.swap(index, random.below(index + 1));
            }
        }
    }
    let mut dictionary = Dictionary::new(value_limit);
    let mut done: Vec<Value> = Vec::new();
    for &target in &ordered {
        if !builder.known.contains(&target) {
            let mut leaves: Vec<Value> = Vec::new();
            let mut seen: FxHashSet<Value> = FxHashSet::default();
            let mut add_leaf = |value: Value, leaves: &mut Vec<Value>| {
                if seen.insert(value) {
                    leaves.push(value);
                }
            };
            for &value in palette.iter().chain(starting_values) {
                add_leaf(value, &mut leaves);
            }
            for &value in done.iter().rev() {
                if leaves.len() >= settings.leaves_with_targets {
                    break;
                }
                add_leaf(value, &mut leaves);
            }
            for &(value, _) in builder.nodes.iter().rev() {
                if leaves.len() >= settings.leaves_with_recent {
                    break;
                }
                add_leaf(value, &mut leaves);
            }
            dictionary.build(&leaves);
            let mut search = Search::new(&dictionary, settings);
            search.run(target);
            if search.end == usize::MAX {
                builder.binary(target);
            } else {
                let mut value = builder.materialize(&dictionary, search.terminal);
                let mut state = search.end;
                while search.history[state].parent != usize::MAX {
                    let link = search.history[state].link;
                    if link.factor != NONE {
                        let factor = builder.materialize(&dictionary, link.factor);
                        value = builder.make(Operator::Multiply, value, factor);
                    }
                    if link.atom != NONE {
                        let atom = builder.materialize(&dictionary, link.atom);
                        value = match link.combine {
                            Combine::Add => builder.make(Operator::Add, value, atom),
                            Combine::Subtract => builder.make(Operator::Subtract, value, atom),
                            Combine::Reverse => builder.make(Operator::Subtract, atom, value),
                        };
                    }
                    state = search.history[state].parent;
                }
                assert_eq!(value, target, "beam reconstruction");
            }
        }
        done.push(target);
        done.sort_unstable();
    }
    builder.nodes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_every_target_from_earlier_values() {
        let starts = [7, 18, 19];
        let targets = [
            8_516_318_529,
            10_874_959_773,
            184_874_317_979,
            2_160_249_995_729,
        ];
        let limit = 975_392_133_307_202_407;
        let nodes = construct(&starts, &targets, limit, &BeamSettings::default());
        let mut known: FxHashSet<Value> = starts.iter().copied().collect();
        for (value, definition) in &nodes {
            assert!(known.contains(&definition.left) && known.contains(&definition.right));
            assert_eq!(
                apply(
                    definition.operator,
                    definition.left,
                    definition.right,
                    limit
                ),
                Some(*value)
            );
            known.insert(*value);
        }
        assert!(targets.iter().all(|target| known.contains(target)));
    }
}
