//! Window search: re-optimize a stretch of consecutive instructions of a program that fits.
//!
//! The values live when the window starts become the starting values of a small puzzle whose
//! targets are the window's values that are targets or that later instructions read. The triple
//! walk shortens that puzzle; the shorter stretch is spliced back in the program's own order and
//! the whole program is scheduled and replayed. A window is small, so the walk inside it is fast,
//! and the register check after splicing is exact.

use std::time::Instant;

use rustc_hash::FxHashSet;

use crate::arithmetic::{Definition, Operator, Value, apply};
use crate::puzzle::{Instruction, Task, replay};
use crate::random::Random;
use crate::schedule::Graph;
use crate::search::{Problem, Settings, triple_walk};

/// The value each instruction computes and how, in program order; repeated values keep their
/// first computation. `None` if the program does not replay.
pub fn program_nodes(task: &Task, program: &[Instruction]) -> Option<Vec<(Value, Definition)>> {
    let mut registers: Vec<Option<Value>> = vec![None; task.registers];
    for (index, &value) in task.starting_values.iter().enumerate() {
        registers[index] = Some(value);
    }
    let starts: FxHashSet<Value> = task.starting_values.iter().copied().collect();
    let mut seen: FxHashSet<Value> = FxHashSet::default();
    let mut nodes = Vec::with_capacity(program.len());
    for (symbol, left, right, destination) in program {
        let operator = Operator::from_symbol(symbol)?;
        let (a, b) = ((*registers.get(*left)?)?, (*registers.get(*right)?)?);
        let value = apply(operator, a, b, task.value_limit)?;
        *registers.get_mut(*destination)? = Some(value);
        if !starts.contains(&value) && seen.insert(value) {
            nodes.push((value, Definition::new(operator, a, b)));
        }
    }
    Some(nodes)
}

pub struct WindowStats {
    pub windows: u64,
    pub shorter: u64,
    pub accepted: u64,
}

/// Window search on `program` for `seconds`; returns the shortest valid program found, if shorter.
pub fn window_search(
    task: &Task,
    settings: &Settings,
    program: &[Instruction],
    seconds: f64,
    random: &mut Random,
) -> (Option<Vec<Instruction>>, WindowStats) {
    let mut stats = WindowStats {
        windows: 0,
        shorter: 0,
        accepted: 0,
    };
    let Some(mut nodes) = program_nodes(task, program) else {
        return (None, stats);
    };
    let starts: FxHashSet<Value> = task.starting_values.iter().copied().collect();
    let targets: FxHashSet<Value> = task.targets.iter().copied().collect();
    let mut best: Option<Vec<Instruction>> = None;
    let mut best_length = program.len();
    let started = Instant::now();
    let (size_low, size_high) = settings.window_size;
    while started.elapsed().as_secs_f64() < seconds {
        let count = nodes.len();
        if count < 4 {
            break;
        }
        let size = (size_low + random.below(size_high - size_low + 1)).min(count);
        let begin = random.below(count - size + 1);
        let end = begin + size;
        stats.windows += 1;

        // Values available when the window starts and still read from there on.
        let mut read_later: FxHashSet<Value> = FxHashSet::default();
        for (_, definition) in &nodes[end..] {
            read_later.insert(definition.left);
            read_later.insert(definition.right);
        }
        let mut read_from_window: FxHashSet<Value> = read_later.clone();
        for (_, definition) in &nodes[begin..end] {
            read_from_window.insert(definition.left);
            read_from_window.insert(definition.right);
        }
        // With `window_all_prefix`, every earlier value may be read (stretching its lifetime);
        // otherwise only values that are still read from the window on.
        let mut live_in: Vec<Value> = task
            .starting_values
            .iter()
            .copied()
            .filter(|value| settings.window_all_prefix || read_from_window.contains(value))
            .collect();
        live_in.extend(
            nodes[..begin]
                .iter()
                .map(|(value, _)| *value)
                .filter(|value| settings.window_all_prefix || read_from_window.contains(value)),
        );
        live_in.sort_unstable();
        live_in.dedup();
        if live_in.is_empty() {
            continue;
        }
        let required: Vec<Value> = nodes[begin..end]
            .iter()
            .map(|(value, _)| *value)
            .filter(|value| read_later.contains(value) || targets.contains(value))
            .collect();

        let sub_task = Task {
            id: format!("{} window {begin}..{end}", task.id),
            starting_values: live_in.clone(),
            targets: required,
            value_limit: task.value_limit,
            // Registers are checked exactly after splicing; inside the window they do not bind.
            registers: live_in.len() + size + 4,
            program: None,
            seed_program: None,
        };
        let sub_problem = Problem::new(&sub_task);
        let mut sub_best_length = size;
        let mut sub_best_program = None;
        let (window_nodes, _) = triple_walk(
            &sub_task,
            &sub_problem,
            settings,
            &nodes[begin..end],
            None,
            settings.window_seconds,
            random,
            &mut sub_best_length,
            &mut sub_best_program,
        );
        if window_nodes.len() >= size {
            continue;
        }
        stats.shorter += 1;

        // Splice in program order; a value computed twice keeps its first computation.
        let mut candidate: Vec<(Value, Definition)> = Vec::with_capacity(count);
        let mut present: FxHashSet<Value> = starts.clone();
        for &(value, definition) in nodes[..begin]
            .iter()
            .chain(window_nodes.iter())
            .chain(nodes[end..].iter())
        {
            if present.insert(value) {
                candidate.push((value, definition));
            }
        }
        let Some(fitted) = schedule(task, &candidate, random) else {
            continue;
        };
        if fitted.len() >= best_length {
            continue;
        }
        stats.accepted += 1;
        best_length = fitted.len();
        match program_nodes(task, &fitted) {
            Some(fitted_nodes) => nodes = fitted_nodes,
            None => break,
        }
        best = Some(fitted);
    }
    (best, stats)
}

/// Emit `nodes` within the register limit, keeping their order when it fits.
fn schedule(
    task: &Task,
    nodes: &[(Value, Definition)],
    random: &mut Random,
) -> Option<Vec<Instruction>> {
    let graph = Graph::new(nodes, &task.starting_values);
    let identity: Vec<usize> = (0..nodes.len()).collect();
    let registers = task.registers;
    let (order, peak) = if graph.peak(&identity) <= registers {
        let peak = graph.peak(&identity);
        (identity, peak)
    } else {
        graph.anneal_order(identity, 20_000, registers, random)
    };
    if peak > registers {
        return None;
    }
    let program = graph.emit(&order, registers)?;
    replay(task, &program).ok()?;
    Some(program)
}
