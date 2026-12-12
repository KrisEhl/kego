//! A pool built once (for seed construction): derived values plus a table of one-step values.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arithmetic::{Definition, Operator, Value, apply, find_definition};
use crate::pool::Pool;

/// Values derived so far, each with one definition, in dependency order.
pub struct ClosurePool {
    value_limit: Value,
    available: FxHashSet<Value>,
    list: Vec<Value>,
    /// Values added with a definition (not starting values or values made available as-is).
    pub nodes: Vec<(Value, Definition)>,
    one_step: FxHashMap<Value, Definition>,
    /// Every value ever put in `one_step`, for uniform sampling (may be stale).
    one_step_keys: Vec<Value>,
    table_built: bool,
}

impl ClosurePool {
    pub fn new(starting_values: &[Value], value_limit: Value) -> ClosurePool {
        let mut pool = ClosurePool {
            value_limit,
            available: FxHashSet::default(),
            list: Vec::new(),
            nodes: Vec::new(),
            one_step: FxHashMap::default(),
            one_step_keys: Vec::new(),
            table_built: false,
        };
        for &value in starting_values {
            pool.make_available(value);
        }
        pool
    }

    /// Make an already-computed value usable without recording a node for it.
    pub fn make_available(&mut self, value: Value) {
        debug_assert!(
            !self.table_built,
            "make values available before building the table"
        );
        if self.available.insert(value) {
            self.list.push(value);
        }
    }

    /// Add `value` with its own `definition` (operands must be available); keeps a program's
    /// definitions, which fit the registers better than re-derived ones (research log R23).
    pub fn insert_node(&mut self, value: Value, definition: Definition) {
        debug_assert!(self.available.contains(&definition.left));
        debug_assert!(self.available.contains(&definition.right));
        if self.available.insert(value) {
            self.list.push(value);
            self.nodes.push((value, definition));
        }
    }

    /// Whether `value` is available.
    pub fn has(&self, value: Value) -> bool {
        self.available.contains(&value)
    }

    /// Derive as many of `values` as possible from what is available.
    pub fn derive_all(&mut self, values: &[Value]) {
        let mut pending: Vec<Value> = values
            .iter()
            .copied()
            .filter(|value| !self.available.contains(value))
            .collect();
        pending.sort_unstable();
        pending.dedup();
        loop {
            let before = pending.len();
            pending.retain(|&value| {
                match find_definition(value, |other| self.available.contains(&other), &self.list) {
                    Some(definition) => {
                        self.available.insert(value);
                        self.list.push(value);
                        self.nodes.push((value, definition));
                        false
                    }
                    None => true,
                }
            });
            if pending.is_empty() || pending.len() == before {
                return;
            }
        }
    }

    /// Build the one-step table; call once all initial values are available.
    pub fn build_table(&mut self) {
        self.one_step.reserve(self.list.len() * self.list.len() * 2);
        for index in 0..self.list.len() {
            for other_index in 0..=index {
                self.add_pair(self.list[index], self.list[other_index]);
            }
        }
        self.table_built = true;
    }

    fn add_pair(&mut self, a: Value, b: Value) {
        let (larger, smaller) = if a >= b { (a, b) } else { (b, a) };
        for operator in [
            Operator::Add,
            Operator::Multiply,
            Operator::Subtract,
            Operator::Divide,
        ] {
            if let Some(result) = apply(operator, larger, smaller, self.value_limit) {
                if let std::collections::hash_map::Entry::Vacant(entry) =
                    self.one_step.entry(result)
                {
                    entry.insert(Definition::new(operator, larger, smaller));
                    self.one_step_keys.push(result);
                }
            }
        }
    }
}

impl Pool for ClosurePool {
    fn value_limit(&self) -> Value {
        self.value_limit
    }

    fn contains(&self, value: Value) -> bool {
        self.available.contains(&value)
    }

    fn members(&self) -> &[Value] {
        &self.list
    }

    fn is_one_step(&self, value: Value) -> bool {
        !self.available.contains(&value) && self.one_step.contains_key(&value)
    }

    fn one_step_definition(&self, value: Value) -> Option<Definition> {
        if self.available.contains(&value) {
            return None;
        }
        self.one_step.get(&value).copied()
    }

    fn one_step_keys(&self) -> &[Value] {
        &self.one_step_keys
    }

    fn add(&mut self, value: Value, definition: Definition) {
        if !self.available.insert(value) {
            return;
        }
        self.list.push(value);
        self.nodes.push((value, definition));
        for index in 0..self.list.len() {
            self.add_pair(value, self.list[index]);
        }
    }
}
