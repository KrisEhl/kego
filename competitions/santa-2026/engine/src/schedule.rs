//! Ordering a value set's definitions and fitting them into the registers.
//!
//! Values live in one index space of "slots": `0..start_count` are the distinct starting values and
//! `start_count + i` is computed node `i`, so read counts are plain arrays (no hashing in hot loops).

use std::cell::RefCell;

use rustc_hash::FxHashMap;

use crate::arithmetic::{Definition, Value};
use crate::puzzle::Instruction;
use crate::random::Random;

/// A dependency graph over the computed values.
pub struct Graph<'a> {
    pub nodes: &'a [(Value, Definition)],
    /// Distinct starting values and the register each one starts in.
    start_values: Vec<Value>,
    start_registers: Vec<usize>,
    start_count: usize,
    starting_value_count: usize,
    /// Distinct operand slots of each node (1 or 2).
    operands: Vec<([u32; 2], u8)>,
    /// Number of distinct nodes reading each slot.
    reads: Vec<u32>,
    /// Readers of each node (node indices), for readiness in list scheduling.
    node_readers: Vec<Vec<u32>>,
    live_starts: usize,
    scratch: RefCell<Vec<u32>>,
}

impl<'a> Graph<'a> {
    pub fn new(nodes: &'a [(Value, Definition)], starting_values: &'a [Value]) -> Graph<'a> {
        let mut slot_of: FxHashMap<Value, u32> = FxHashMap::default();
        let mut start_values = Vec::new();
        let mut start_registers = Vec::new();
        for (register, &value) in starting_values.iter().enumerate() {
            if !slot_of.contains_key(&value) {
                slot_of.insert(value, start_values.len() as u32);
                start_values.push(value);
                start_registers.push(register);
            }
        }
        let start_count = start_values.len();
        for (index, (value, _)) in nodes.iter().enumerate() {
            slot_of.insert(*value, (start_count + index) as u32);
        }
        let mut operands = Vec::with_capacity(nodes.len());
        let mut reads = vec![0u32; start_count + nodes.len()];
        let mut node_readers = vec![Vec::new(); nodes.len()];
        for (index, (_, definition)) in nodes.iter().enumerate() {
            let left = slot_of[&definition.left];
            let right = slot_of[&definition.right];
            let entry = if left == right {
                ([left, left], 1)
            } else {
                ([left, right], 2)
            };
            for &slot in &entry.0[..entry.1 as usize] {
                reads[slot as usize] += 1;
                if slot as usize >= start_count {
                    node_readers[slot as usize - start_count].push(index as u32);
                }
            }
            operands.push(entry);
        }
        let live_starts = (0..start_count).filter(|&slot| reads[slot] > 0).count();
        Graph {
            nodes,
            start_values,
            start_registers,
            start_count,
            starting_value_count: starting_values.len(),
            operands,
            reads,
            node_readers,
            live_starts,
            scratch: RefCell::new(Vec::new()),
        }
    }

    fn operand_slots(&self, node: usize) -> &[u32] {
        let (slots, count) = &self.operands[node];
        &slots[..*count as usize]
    }

    fn slot_value(&self, slot: u32) -> Value {
        let slot = slot as usize;
        if slot >= self.start_count {
            self.nodes[slot - self.start_count].0
        } else {
            self.start_values[slot]
        }
    }

    /// List scheduling that keeps few values live; `noise > 0` randomizes ties for restarts.
    pub fn greedy_order(&self, random: &mut Random, noise: f64) -> Vec<usize> {
        let count = self.nodes.len();
        let mut remaining = self.reads.clone();
        let mut missing: Vec<u32> = (0..count)
            .map(|node| {
                self.operand_slots(node)
                    .iter()
                    .filter(|&&slot| slot as usize >= self.start_count)
                    .count() as u32
            })
            .collect();
        let mut ready: Vec<usize> = (0..count).filter(|&node| missing[node] == 0).collect();
        let mut order = Vec::with_capacity(count);
        while !ready.is_empty() {
            let mut best_position = 0;
            let mut best_score = f64::INFINITY;
            for (position, &node) in ready.iter().enumerate() {
                let mut score = if self.reads[self.start_count + node] > 0 {
                    1.0
                } else {
                    0.0
                };
                for &slot in self.operand_slots(node) {
                    if remaining[slot as usize] == 1 {
                        score -= 1.0;
                    }
                }
                if noise > 0.0 {
                    score += random.unit() * noise;
                }
                if score <= best_score {
                    best_score = score;
                    best_position = position;
                }
            }
            let node = ready.swap_remove(best_position);
            order.push(node);
            for &slot in self.operand_slots(node) {
                remaining[slot as usize] -= 1;
            }
            for &reader in &self.node_readers[node] {
                missing[reader as usize] -= 1;
                if missing[reader as usize] == 0 {
                    ready.push(reader as usize);
                }
            }
        }
        debug_assert_eq!(order.len(), count, "graph has a cycle");
        order
    }

    /// Peak live registers and the sum of live registers over all steps (a smoother tie-breaker).
    fn pressure(&self, order: &[usize]) -> (usize, usize) {
        let mut remaining = self.scratch.borrow_mut();
        remaining.clear();
        remaining.extend_from_slice(&self.reads);
        let mut live = self.live_starts;
        let mut peak = live;
        let mut total = 0;
        for &node in order {
            for &slot in self.operand_slots(node) {
                let reads = &mut remaining[slot as usize];
                *reads -= 1;
                if *reads == 0 {
                    live -= 1;
                }
            }
            peak = peak.max(live + 1);
            total += live + 1;
            if self.reads[self.start_count + node] > 0 {
                live += 1;
            }
        }
        (peak, total)
    }

    /// Most registers in use at once when emitting `order`.
    pub fn peak(&self, order: &[usize]) -> usize {
        self.pressure(order).0
    }

    /// Local search over the order: move one instruction within the window its operands and readers
    /// allow, keeping moves that do not raise (peak, total pressure).
    pub fn anneal_order(
        &self,
        mut order: Vec<usize>,
        iterations: usize,
        registers: usize,
        random: &mut Random,
    ) -> (Vec<usize>, usize) {
        let count = order.len();
        if count < 2 {
            let peak = self.peak(&order);
            return (order, peak);
        }
        let mut position = vec![0usize; count];
        for (index, &node) in order.iter().enumerate() {
            position[node] = index;
        }
        let (mut peak, mut total) = self.pressure(&order);
        for _ in 0..iterations {
            if peak <= registers {
                break;
            }
            let from = random.below(count);
            let node = order[from];
            let mut lowest = 0;
            for &slot in self.operand_slots(node) {
                if slot as usize >= self.start_count {
                    lowest = lowest.max(position[slot as usize - self.start_count] + 1);
                }
            }
            let mut highest = count;
            for &reader in &self.node_readers[node] {
                highest = highest.min(position[reader as usize]);
            }
            if highest <= lowest + 1 {
                continue;
            }
            let to = lowest + random.below(highest - lowest);
            if to == from {
                continue;
            }
            let moved = order.remove(from);
            let destination = if to > from { to - 1 } else { to };
            order.insert(destination, moved);
            let (new_peak, new_total) = self.pressure(&order);
            if (new_peak, new_total) <= (peak, total) {
                peak = new_peak;
                total = new_total;
                let (low, high) = (from.min(destination), from.max(destination));
                for index in low..=high {
                    position[order[index]] = index;
                }
            } else {
                let moved = order.remove(destination);
                order.insert(from, moved);
            }
        }
        (order, peak)
    }

    /// Best of a few orders, polished by order annealing if it does not fit yet: (order, peak).
    pub fn best_order(
        &self,
        random: &mut Random,
        restarts: usize,
        anneal_iterations: usize,
        registers: usize,
    ) -> (Vec<usize>, usize) {
        let mut best_order = self.greedy_order(random, 0.0);
        if best_order.len() != self.nodes.len() {
            // A cycle: no order exists. Report an impossible peak instead of panicking later.
            return (best_order, usize::MAX);
        }
        let mut best_peak = self.peak(&best_order);
        let identity: Vec<usize> = (0..self.nodes.len()).collect();
        let identity_peak = self.peak(&identity);
        if identity_peak < best_peak {
            best_order = identity;
            best_peak = identity_peak;
        }
        for _ in 0..restarts {
            if best_peak <= registers {
                break;
            }
            let order = self.greedy_order(random, 1.5);
            let peak = self.peak(&order);
            if peak < best_peak {
                best_order = order;
                best_peak = peak;
            }
        }
        if best_peak > registers && anneal_iterations > 0 {
            return self.anneal_order(best_order, anneal_iterations, registers, random);
        }
        (best_order, best_peak)
    }

    /// Register-allocated instructions for `order`; `None` if more registers would be needed.
    pub fn emit(&self, order: &[usize], registers: usize) -> Option<Vec<Instruction>> {
        let slot_count = self.reads.len();
        let mut last_use = vec![usize::MAX; slot_count];
        for (step, &node) in order.iter().enumerate() {
            for &slot in self.operand_slots(node) {
                last_use[slot as usize] = step;
            }
        }
        let mut register_of = vec![usize::MAX; slot_count];
        let mut start_register_used = vec![false; self.starting_value_count];
        for slot in 0..self.start_count {
            if last_use[slot] != usize::MAX {
                register_of[slot] = self.start_registers[slot];
                start_register_used[self.start_registers[slot]] = true;
            }
        }
        let mut free: Vec<usize> = (0..self.starting_value_count)
            .filter(|&register| !start_register_used[register])
            .collect();
        free.extend((self.starting_value_count..registers).rev());
        let mut program = Vec::with_capacity(order.len());
        for (step, &node) in order.iter().enumerate() {
            let definition = self.nodes[node].1;
            let slots = self.operand_slots(node);
            let slot_of_value = |operand: Value| -> usize {
                *slots
                    .iter()
                    .find(|&&slot| self.slot_value(slot) == operand)
                    .expect("operand of its own definition") as usize
            };
            let left = register_of[slot_of_value(definition.left)];
            let right = register_of[slot_of_value(definition.right)];
            for &slot in slots {
                if last_use[slot as usize] == step {
                    free.push(register_of[slot as usize]);
                }
            }
            let destination = free.pop()?;
            program.push((
                definition.operator.symbol().to_string(),
                left,
                right,
                destination,
            ));
            let own_slot = self.start_count + node;
            if last_use[own_slot] != usize::MAX && last_use[own_slot] > step {
                register_of[own_slot] = destination;
            } else {
                free.push(destination);
            }
        }
        Some(program)
    }
}
