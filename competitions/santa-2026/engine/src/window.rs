//! Window search: re-optimize a stretch of consecutive instructions of a program that fits.
//!
//! The values live when the window starts become the starting values of a small puzzle whose
//! targets are the window's values that are targets or that later instructions read. The triple
//! walk shortens that puzzle; the shorter stretch is spliced back in the program's own order and
//! the whole program is scheduled and replayed. A window is small, so the walk inside it is fast,
//! and the register check after splicing is exact.

use std::time::Instant;

use rustc_hash::FxHashSet;

use crate::arithmetic::{Definition, Operator, Value, apply, find_definition};
use crate::puzzle::{Instruction, Task, replay};
use crate::random::Random;
use crate::schedule::Graph;
use crate::search::{Problem, Settings, inverse_operands, triple_walk};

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
        let window_nodes = if settings.window_exact {
            let deadline =
                Instant::now() + std::time::Duration::from_secs_f64(settings.window_seconds);
            match exact_shorter(
                &live_in,
                &sub_task.targets,
                size,
                task.value_limit,
                deadline,
            ) {
                Some(found) => found,
                None => continue,
            }
        } else {
            let sub_problem = Problem::new(&sub_task);
            let mut sub_best_length = size;
            let mut sub_best_program = None;
            triple_walk(
                &sub_task,
                &sub_problem,
                settings,
                &nodes[begin..end],
                None,
                settings.window_seconds,
                random,
                &mut sub_best_length,
                &mut sub_best_program,
            )
            .0
        };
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

/// Most helper values (window values that are neither targets nor read later) the exact window
/// solve places; beyond that the search is too wide and the walk is used instead.
const EXACT_HELPERS: usize = 2;

/// Values built so far by the exact window solve, in the order they were built.
#[derive(Clone)]
struct Built {
    present: FxHashSet<Value>,
    members: Vec<Value>,
    nodes: Vec<(Value, Definition)>,
    missing: Vec<Value>,
}

impl Built {
    fn add(&mut self, value: Value, definition: Definition) {
        self.present.insert(value);
        self.members.push(value);
        self.nodes.push((value, definition));
    }

    /// Builds every missing target that follows in one instruction, until none does; true if
    /// none is missing then.
    fn close(&mut self) -> bool {
        loop {
            let mut progress = false;
            let mut index = 0;
            while index < self.missing.len() {
                let target = self.missing[index];
                let present = &self.present;
                if let Some(definition) =
                    find_definition(target, |value| present.contains(&value), &self.members)
                {
                    self.missing.swap_remove(index);
                    self.add(target, definition);
                    progress = true;
                } else {
                    index += 1;
                }
            }
            if self.missing.is_empty() {
                return true;
            }
            if !progress {
                return false;
            }
        }
    }
}

/// The window's required values built from `live_in` with fewer than `size` instructions, found
/// exhaustively: with `h` helpers in the window, try every way to build the required values with
/// at most `h - 1` helpers (when `h - 1 <= EXACT_HELPERS`). Like the exact MCM solvers, the
/// incumbent's length is the bound, so only strictly shorter windows are searched for.
pub fn exact_shorter(
    live_in: &[Value],
    required: &[Value],
    size: usize,
    limit: Value,
    deadline: Instant,
) -> Option<Vec<(Value, Definition)>> {
    if size <= required.len() {
        return None;
    }
    let helpers = size - 1 - required.len();
    if helpers > EXACT_HELPERS {
        return None;
    }
    let mut built = Built {
        present: live_in.iter().copied().collect(),
        members: live_in.to_vec(),
        nodes: Vec::new(),
        missing: required
            .iter()
            .copied()
            .filter(|value| !live_in.contains(value))
            .collect(),
    };
    if built.close() {
        return Some(built.nodes);
    }
    place_helpers(&built, helpers, limit, deadline)
}

/// Tries each helper value one instruction from `built`; the last helper must let some missing
/// value follow, so it is drawn from the operands that missing values need.
fn place_helpers(
    built: &Built,
    helpers: usize,
    limit: Value,
    deadline: Instant,
) -> Option<Vec<(Value, Definition)>> {
    if helpers == 0 || Instant::now() > deadline {
        return None;
    }
    let mut candidates: Vec<Value> = Vec::new();
    if helpers == 1 {
        for &target in &built.missing {
            for &member in &built.members {
                inverse_operands(target, member, limit, |value| candidates.push(value));
            }
            // The helper with itself: target = h + h or h * h.
            if target % 2 == 0 {
                candidates.push(target / 2);
            }
            let root = (target as f64).sqrt().round() as Value;
            for near in root.saturating_sub(1)..=root + 1 {
                if near.checked_mul(near) == Some(target) {
                    candidates.push(near);
                }
            }
        }
    } else {
        for &left in &built.members {
            for &right in &built.members {
                for operator in [
                    Operator::Add,
                    Operator::Subtract,
                    Operator::Multiply,
                    Operator::Divide,
                ] {
                    if let Some(value) = apply(operator, left, right, limit) {
                        candidates.push(value);
                    }
                }
            }
        }
    }
    candidates.sort_unstable();
    candidates.dedup();
    for value in candidates {
        if built.present.contains(&value) {
            continue;
        }
        let present = &built.present;
        let Some(definition) =
            find_definition(value, |operand| present.contains(&operand), &built.members)
        else {
            continue;
        };
        let mut next = built.clone();
        next.add(value, definition);
        if next.close() {
            return Some(next.nodes);
        }
        if helpers > 1 {
            if let Some(found) = place_helpers(&next, helpers - 1, limit, deadline) {
                return Some(found);
            }
            if Instant::now() > deadline {
                return None;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_window_finds_a_shorter_build() {
        // The window built 8 from {1, 3} as 2 = 1 + 1, 4 = 2 + 2, 8 = 4 + 4 (three instructions);
        // 4 = 3 + 1, 8 = 4 + 4 needs only two.
        let deadline = Instant::now() + std::time::Duration::from_secs(1);
        let found = exact_shorter(&[1, 3], &[8], 3, 1 << 40, deadline).expect("shorter window");
        assert_eq!(found.len(), 2);
        assert_eq!(found.last().map(|(value, _)| *value), Some(8));
    }

    #[test]
    fn exact_window_places_two_helpers() {
        // A window of four values building 25 from {1, 2} (say 4, 8, 16, 25 = ...) shrinks to
        // three: 3 = 1 + 2, 5 = 3 + 2, 25 = 5 * 5, which needs two helpers.
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        let found = exact_shorter(&[1, 2], &[25], 4, 1 << 40, deadline).expect("shorter window");
        assert_eq!(found.len(), 3);
        assert_eq!(found.last().map(|(value, _)| *value), Some(25));
    }
}
