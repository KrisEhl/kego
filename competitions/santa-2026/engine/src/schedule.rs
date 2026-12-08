//! Ordering a value set's definitions and fitting them into the registers.

use rustc_hash::FxHashMap;

use crate::arithmetic::{Definition, Value};
use crate::puzzle::Instruction;
use crate::random::Random;

/// A dependency graph over the computed values: operands are node indices or starting values.
pub struct Graph<'a> {
    pub nodes: &'a [(Value, Definition)],
    starting_values: &'a [Value],
    /// For node `i`: its distinct operands as `Operand`s.
    operands: Vec<Vec<Operand>>,
    /// Readers of each node / starting value (distinct node indices).
    node_readers: Vec<Vec<usize>>,
    start_readers: FxHashMap<Value, usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Operand {
    Node(usize),
    Start(Value),
}

impl<'a> Graph<'a> {
    pub fn new(nodes: &'a [(Value, Definition)], starting_values: &'a [Value]) -> Graph<'a> {
        let index_of: FxHashMap<Value, usize> = nodes
            .iter()
            .enumerate()
            .map(|(index, (value, _))| (*value, index))
            .collect();
        let mut operands = Vec::with_capacity(nodes.len());
        let mut node_readers = vec![Vec::new(); nodes.len()];
        let mut start_readers: FxHashMap<Value, usize> = FxHashMap::default();
        for (index, (_, definition)) in nodes.iter().enumerate() {
            let mut distinct: Vec<Operand> = Vec::with_capacity(2);
            for operand_value in [definition.left, definition.right] {
                let operand = match index_of.get(&operand_value) {
                    Some(&node) => Operand::Node(node),
                    None => Operand::Start(operand_value),
                };
                if !distinct.contains(&operand) {
                    distinct.push(operand);
                }
            }
            for operand in &distinct {
                match *operand {
                    Operand::Node(node) => node_readers[node].push(index),
                    Operand::Start(value) => *start_readers.entry(value).or_insert(0) += 1,
                }
            }
            operands.push(distinct);
        }
        Graph {
            nodes,
            starting_values,
            operands,
            node_readers,
            start_readers,
        }
    }

    /// List scheduling that keeps few values live; `noise > 0` randomizes ties for restarts.
    pub fn greedy_order(&self, random: &mut Random, noise: f64) -> Vec<usize> {
        let count = self.nodes.len();
        let mut remaining_node_reads: Vec<usize> = self.node_readers.iter().map(Vec::len).collect();
        let mut remaining_start_reads = self.start_readers.clone();
        let mut missing: Vec<usize> = self
            .operands
            .iter()
            .map(|operands| {
                operands
                    .iter()
                    .filter(|operand| matches!(operand, Operand::Node(_)))
                    .count()
            })
            .collect();
        let mut ready: Vec<usize> = (0..count).filter(|&index| missing[index] == 0).collect();
        let mut order = Vec::with_capacity(count);
        while !ready.is_empty() {
            let mut best_position = 0;
            let mut best_score = f64::INFINITY;
            for (position, &node) in ready.iter().enumerate() {
                let mut score = if remaining_node_reads[node] > 0 {
                    1.0
                } else {
                    0.0
                };
                for operand in &self.operands[node] {
                    let last = match *operand {
                        Operand::Node(other) => remaining_node_reads[other] == 1,
                        Operand::Start(value) => remaining_start_reads[&value] == 1,
                    };
                    if last {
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
            for operand in &self.operands[node] {
                match *operand {
                    Operand::Node(other) => remaining_node_reads[other] -= 1,
                    Operand::Start(value) => *remaining_start_reads.get_mut(&value).unwrap() -= 1,
                }
            }
            for &reader in &self.node_readers[node] {
                missing[reader] -= 1;
                if missing[reader] == 0 {
                    ready.push(reader);
                }
            }
        }
        debug_assert_eq!(order.len(), count, "graph has a cycle");
        order
    }

    /// Most registers in use at once when emitting `order`.
    pub fn peak(&self, order: &[usize]) -> usize {
        let mut remaining_node_reads: Vec<usize> = self.node_readers.iter().map(Vec::len).collect();
        let mut remaining_start_reads = self.start_readers.clone();
        let mut live = self.live_starting_registers();
        let mut peak = live;
        for &node in order {
            for operand in &self.operands[node] {
                let reads = match *operand {
                    Operand::Node(other) => &mut remaining_node_reads[other],
                    Operand::Start(value) => remaining_start_reads.get_mut(&value).unwrap(),
                };
                *reads -= 1;
                if *reads == 0 {
                    live -= 1;
                }
            }
            peak = peak.max(live + 1);
            if remaining_node_reads[node] > 0 {
                live += 1;
            }
        }
        peak
    }

    fn live_starting_registers(&self) -> usize {
        let mut seen: Vec<Value> = Vec::new();
        let mut live = 0;
        for &value in self.starting_values {
            if !seen.contains(&value) && self.start_readers.contains_key(&value) {
                live += 1;
            }
            seen.push(value);
        }
        live
    }

    /// Peak live registers and the sum of live registers over all steps (a smoother tie-breaker).
    fn pressure(&self, order: &[usize]) -> (usize, usize) {
        let mut remaining_node_reads: Vec<usize> = self.node_readers.iter().map(Vec::len).collect();
        let mut remaining_start_reads = self.start_readers.clone();
        let mut live = self.live_starting_registers();
        let mut peak = live;
        let mut total = 0;
        for &node in order {
            for operand in &self.operands[node] {
                let reads = match *operand {
                    Operand::Node(other) => &mut remaining_node_reads[other],
                    Operand::Start(value) => remaining_start_reads.get_mut(&value).unwrap(),
                };
                *reads -= 1;
                if *reads == 0 {
                    live -= 1;
                }
            }
            peak = peak.max(live + 1);
            total += live + 1;
            if remaining_node_reads[node] > 0 {
                live += 1;
            }
        }
        (peak, total)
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
            for operand in &self.operands[node] {
                if let Operand::Node(other) = *operand {
                    lowest = lowest.max(position[other] + 1);
                }
            }
            let mut highest = count;
            for &reader in &self.node_readers[node] {
                highest = highest.min(position[reader]);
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
        let mut last_use_node = vec![usize::MAX; self.nodes.len()];
        let mut last_use_start: FxHashMap<Value, usize> = FxHashMap::default();
        for (step, &node) in order.iter().enumerate() {
            for operand in &self.operands[node] {
                match *operand {
                    Operand::Node(other) => last_use_node[other] = step,
                    Operand::Start(value) => {
                        last_use_start.insert(value, step);
                    }
                }
            }
        }
        let mut start_register: FxHashMap<Value, usize> = FxHashMap::default();
        let mut free: Vec<usize> = Vec::new();
        for (register, &value) in self.starting_values.iter().enumerate() {
            if !start_register.contains_key(&value) && last_use_start.contains_key(&value) {
                start_register.insert(value, register);
            } else {
                free.push(register);
            }
        }
        free.extend((self.starting_values.len()..registers).rev());
        let mut node_register = vec![usize::MAX; self.nodes.len()];
        let mut program = Vec::with_capacity(order.len());
        for (step, &node) in order.iter().enumerate() {
            let (_, definition) = self.nodes[node];
            let register_of = |value: Value, node_register: &Vec<usize>| -> usize {
                match self.operands[node].iter().find(|operand| match operand {
                    Operand::Node(other) => self.nodes[*other].0 == value,
                    Operand::Start(start) => *start == value,
                }) {
                    Some(Operand::Node(other)) => node_register[*other],
                    Some(Operand::Start(start)) => start_register[start],
                    None => unreachable!("operand of its own definition"),
                }
            };
            let left = register_of(definition.left, &node_register);
            let right = register_of(definition.right, &node_register);
            for operand in &self.operands[node] {
                match *operand {
                    Operand::Node(other) if last_use_node[other] == step => {
                        free.push(node_register[other])
                    }
                    Operand::Start(value) if last_use_start[&value] == step => {
                        free.push(start_register[&value])
                    }
                    _ => {}
                }
            }
            let destination = free.pop()?;
            program.push((
                definition.operator.symbol().to_string(),
                left,
                right,
                destination,
            ));
            if last_use_node[node] != usize::MAX && last_use_node[node] > step {
                node_register[node] = destination;
            } else {
                free.push(destination);
            }
        }
        Some(program)
    }
}
