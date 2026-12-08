//! The search state: a set of values kept up to date across moves, with an undo log.
//!
//! Besides the members and one definition per computed value, it counts for every value how many
//! member pairs produce it in one instruction. Adding or removing a member updates those counts in
//! O(members), so "is this one step away?" stays a lookup without rebuilding anything per move.
//! Every change is logged; [`ValueSet::rollback`] undoes a rejected move exactly.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arithmetic::{Definition, Operator, Value, apply, find_definition};
use crate::pool::Pool;

enum Change {
    Added(Value),
    Removed(Value, Definition),
    Redefined(Value, Definition),
}

struct PairEntry {
    count: u32,
    index: u32,
}

pub struct ValueSet {
    value_limit: Value,
    members: Vec<Value>,
    member_index: FxHashMap<Value, usize>,
    definitions: FxHashMap<Value, Definition>,
    pairs: FxHashMap<Value, PairEntry>,
    pair_keys: Vec<Value>,
    log: Vec<Change>,
}

impl ValueSet {
    pub fn new(starting_values: &[Value], value_limit: Value) -> ValueSet {
        let mut set = ValueSet {
            value_limit,
            members: Vec::new(),
            member_index: FxHashMap::default(),
            definitions: FxHashMap::default(),
            pairs: FxHashMap::default(),
            pair_keys: Vec::new(),
            log: Vec::new(),
        };
        for &value in starting_values {
            if !set.member_index.contains_key(&value) {
                set.insert_member(value);
            }
        }
        set
    }

    /// Computed values (members that are not starting values) with their definitions.
    pub fn definitions(&self) -> &FxHashMap<Value, Definition> {
        &self.definitions
    }

    pub fn len(&self) -> usize {
        self.definitions.len()
    }

    /// Start a new move: forget the previous move's undo log.
    pub fn checkpoint(&mut self) {
        self.log.clear();
    }

    /// Position in the undo log, for partial rollbacks within a move.
    pub fn log_position(&self) -> usize {
        self.log.len()
    }

    /// Undo every change since the last checkpoint.
    pub fn rollback(&mut self) {
        self.rollback_to(0);
    }

    /// Undo the changes made after `position` (from [`ValueSet::log_position`]).
    pub fn rollback_to(&mut self, position: usize) {
        while self.log.len() > position {
            let change = self.log.pop().expect("non-empty log");
            match change {
                Change::Added(value) => {
                    self.definitions.remove(&value);
                    self.remove_member(value);
                }
                Change::Removed(value, definition) => {
                    self.definitions.insert(value, definition);
                    self.insert_member(value);
                }
                Change::Redefined(value, definition) => {
                    self.definitions.insert(value, definition);
                }
            }
        }
    }

    pub fn insert(&mut self, value: Value, definition: Definition) {
        if self.member_index.contains_key(&value) {
            return;
        }
        self.definitions.insert(value, definition);
        self.insert_member(value);
        self.log.push(Change::Added(value));
    }

    /// Change how a computed value is derived (membership and pair counts are unaffected).
    pub fn redefine(&mut self, value: Value, definition: Definition) {
        if let Some(old) = self.definitions.insert(value, definition) {
            self.log.push(Change::Redefined(value, old));
        }
    }

    pub fn remove(&mut self, value: Value) {
        let Some(definition) = self.definitions.remove(&value) else {
            return;
        };
        self.remove_member(value);
        self.log.push(Change::Removed(value, definition));
    }

    /// Whether the definitions form a DAG (Kahn's algorithm over computed operands).
    pub fn is_acyclic(&self) -> bool {
        let mut missing: FxHashMap<Value, u32> = FxHashMap::default();
        let mut readers: FxHashMap<Value, Vec<Value>> = FxHashMap::default();
        let mut ready: Vec<Value> = Vec::new();
        for (&value, definition) in &self.definitions {
            let mut count = 0;
            let operands: &[Value] = if definition.left == definition.right {
                &[definition.left][..]
            } else {
                &[definition.left, definition.right][..]
            };
            for &operand in operands {
                if self.definitions.contains_key(&operand) {
                    count += 1;
                    readers.entry(operand).or_default().push(value);
                }
            }
            if count == 0 {
                ready.push(value);
            }
            missing.insert(value, count);
        }
        let mut done = 0;
        while let Some(value) = ready.pop() {
            done += 1;
            if let Some(value_readers) = readers.get(&value) {
                for reader in value_readers {
                    let count = missing.get_mut(reader).expect("reader");
                    *count -= 1;
                    if *count == 0 {
                        ready.push(*reader);
                    }
                }
            }
        }
        done == self.definitions.len()
    }

    /// Dependency order of the computed values (operands first).
    pub fn ordered_nodes(&self) -> Vec<(Value, Definition)> {
        let mut order = Vec::with_capacity(self.definitions.len());
        let mut visited: FxHashSet<Value> = FxHashSet::default();
        let mut stack: Vec<(Value, bool)> = Vec::new();
        let mut roots: Vec<Value> = self.definitions.keys().copied().collect();
        roots.sort_unstable();
        for root in roots {
            stack.push((root, false));
            while let Some((value, expanded)) = stack.pop() {
                if expanded {
                    order.push((value, self.definitions[&value]));
                    continue;
                }
                if !visited.insert(value) {
                    continue;
                }
                let Some(definition) = self.definitions.get(&value) else {
                    continue;
                };
                stack.push((value, true));
                for operand in [definition.right, definition.left] {
                    if !visited.contains(&operand) && self.definitions.contains_key(&operand) {
                        stack.push((operand, false));
                    }
                }
            }
        }
        order
    }

    /// Every operand is a member and the definitions form a DAG; panics with the culprit otherwise.
    #[cfg(any(test, debug_assertions))]
    pub fn assert_consistent(&self, context: &str) {
        for (value, definition) in &self.definitions {
            for operand in [definition.left, definition.right] {
                assert!(
                    self.member_index.contains_key(&operand),
                    "{context}: {value} = {definition:?} reads non-member {operand}"
                );
            }
        }
        let order = self.ordered_nodes();
        let position: FxHashMap<Value, usize> = order
            .iter()
            .enumerate()
            .map(|(index, (value, _))| (*value, index))
            .collect();
        for (value, definition) in &order {
            for operand in [definition.left, definition.right] {
                if let Some(&operand_position) = position.get(&operand) {
                    assert!(
                        operand_position < position[value],
                        "{context}: cycle through {value}"
                    );
                }
            }
        }
    }

    fn insert_member(&mut self, value: Value) {
        self.member_index.insert(value, self.members.len());
        self.members.push(value);
        for index in 0..self.members.len() {
            self.count_pair(value, self.members[index], true);
        }
    }

    fn remove_member(&mut self, value: Value) {
        for index in 0..self.members.len() {
            self.count_pair(value, self.members[index], false);
        }
        let index = self.member_index.remove(&value).expect("member");
        self.members.swap_remove(index);
        if index < self.members.len() {
            self.member_index.insert(self.members[index], index);
        }
    }

    fn count_pair(&mut self, a: Value, b: Value, add: bool) {
        let (larger, smaller) = if a >= b { (a, b) } else { (b, a) };
        for operator in [
            Operator::Add,
            Operator::Multiply,
            Operator::Subtract,
            Operator::Divide,
        ] {
            let Some(result) = apply(operator, larger, smaller, self.value_limit) else {
                continue;
            };
            if add {
                let next_index = self.pair_keys.len() as u32;
                let entry = self.pairs.entry(result).or_insert(PairEntry {
                    count: 0,
                    index: next_index,
                });
                if entry.count == 0 {
                    self.pair_keys.push(result);
                }
                entry.count += 1;
            } else {
                let entry = self.pairs.get_mut(&result).expect("counted pair");
                entry.count -= 1;
                if entry.count == 0 {
                    let index = entry.index as usize;
                    self.pairs.remove(&result);
                    self.pair_keys.swap_remove(index);
                    if index < self.pair_keys.len() {
                        let moved = self.pair_keys[index];
                        self.pairs.get_mut(&moved).expect("moved key").index = index as u32;
                    }
                }
            }
        }
    }
}

impl Pool for ValueSet {
    fn value_limit(&self) -> Value {
        self.value_limit
    }

    fn contains(&self, value: Value) -> bool {
        self.member_index.contains_key(&value)
    }

    fn members(&self) -> &[Value] {
        &self.members
    }

    fn is_one_step(&self, value: Value) -> bool {
        !self.member_index.contains_key(&value) && self.pairs.contains_key(&value)
    }

    fn one_step_definition(&self, value: Value) -> Option<Definition> {
        if !self.is_one_step(value) {
            return None;
        }
        find_definition(
            value,
            |other| self.member_index.contains_key(&other),
            &self.members,
        )
    }

    fn one_step_keys(&self) -> &[Value] {
        &self.pair_keys
    }

    fn add(&mut self, value: Value, definition: Definition) {
        self.insert(value, definition);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair_snapshot(set: &ValueSet) -> Vec<(Value, u32)> {
        let mut snapshot: Vec<(Value, u32)> = set
            .pairs
            .iter()
            .map(|(value, entry)| (*value, entry.count))
            .collect();
        snapshot.sort_unstable();
        snapshot
    }

    #[test]
    fn rollback_restores_pairs_and_members() {
        let mut set = ValueSet::new(&[3, 5], 1_000);
        set.insert(8, Definition::new(Operator::Add, 3, 5));
        set.checkpoint();
        let before = pair_snapshot(&set);
        set.insert(15, Definition::new(Operator::Multiply, 3, 5));
        set.remove(8);
        set.insert(23, Definition::new(Operator::Add, 15, 8));
        set.rollback();
        assert_eq!(pair_snapshot(&set), before);
        assert!(set.contains(8) && !set.contains(15) && !set.contains(23));
        assert_eq!(set.pair_keys.len(), set.pairs.len());
        for (index, key) in set.pair_keys.iter().enumerate() {
            assert_eq!(set.pairs[key].index as usize, index);
        }
    }

    #[test]
    fn is_acyclic_detects_cycles_through_self_pairs() {
        let mut set = ValueSet::new(&[3], 1_000);
        set.insert(6, Definition::new(Operator::Add, 3, 3));
        set.insert(12, Definition::new(Operator::Add, 6, 6));
        assert!(set.is_acyclic());
        set.redefine(6, Definition::new(Operator::Divide, 12, 2));
        set.insert(2, Definition::new(Operator::Subtract, 3, 1));
        set.insert(1, Definition::new(Operator::Divide, 3, 3));
        assert!(!set.is_acyclic(), "6 -> 12 = 6 + 6 -> 6 is a cycle");
    }

    #[test]
    fn one_step_values_are_derivable() {
        let set = ValueSet::new(&[3, 5, 12], 1_000);
        for &value in set.one_step_keys() {
            if set.is_one_step(value) {
                let definition = set.one_step_definition(value).expect("definition");
                assert_eq!(
                    apply(
                        definition.operator,
                        definition.left,
                        definition.right,
                        1_000
                    ),
                    Some(value)
                );
            }
        }
        assert!(
            set.is_one_step(1)
                && set.is_one_step(36)
                && set.is_one_step(4)
                && !set.is_one_step(1000)
        );
    }
}
