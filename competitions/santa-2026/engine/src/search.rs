//! Ruin-and-recreate local search over the set of values a program computes.
//!
//! A program is identified with the set of values it computes: any set from which every member
//! can be derived (in some order) from the starting values, and which contains every target, is a
//! valid program once it is ordered and fitted into the registers. A move removes a few values and
//! everything derived from them, re-derives what is still derivable, rebuilds missing targets as
//! cheaply as the remaining set allows, and drops values nothing needs anymore. Moves edit one
//! persistent [`ValueSet`] in place and are rolled back when simulated annealing rejects them.

use std::fs::File;
use std::io::Write;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arithmetic::{Definition, Operator, Value, apply, find_definition, partner_candidates};
use crate::beam::{self, BeamSettings};
use crate::closure::ClosurePool;
use crate::gpu;
use crate::pool::{Pool, RepairSettings, Repairer};
use crate::puzzle::{Instruction, Task, replay, replay_with_registers};
use crate::random::Random;
use crate::schedule::Graph;
use crate::triples::TripleSet;
use crate::value_set::ValueSet;
use crate::window::window_search;

pub struct Problem {
    starting_values: Vec<Value>,
    start_set: FxHashSet<Value>,
    targets: Vec<Value>,
    target_set: FxHashSet<Value>,
    value_limit: Value,
    registers: usize,
    /// Most values `emit` may recompute to fit the registers (0: none; see
    /// `Graph::emit_rematerialized`).
    pub rematerialize: usize,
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
            target_set: targets.iter().copied().collect(),
            targets,
            start_set,
            value_limit: task.value_limit,
            registers: task.registers,
            rematerialize: 0,
        }
    }
}

#[derive(Clone)]
pub struct Settings {
    pub max_removed: usize,
    pub register_penalty: f64,
    pub schedule_restarts: usize,
    /// Order-annealing moves while evaluating a candidate that does not fit the registers.
    pub order_anneal_iterations: usize,
    pub temperature_start: f64,
    pub temperature_end: f64,
    /// Values up to this size never expire in the windowed construction.
    pub small_limit: Value,
    pub repair: RepairSettings,
    /// Share of moves that are cheap swaps / drops (the rest are ruin-and-recreate).
    pub swap_probability: f64,
    pub drop_probability: f64,
    /// One-step values sampled per swap move.
    pub swap_candidates: usize,
    /// Share of ruin moves that remove a value with its exclusive support instead of random values.
    pub targeted_ruin_probability: f64,
    /// Backward beam constructions tried as seeds.
    pub beams: Vec<BeamSettings>,
    /// Share of the time spent in the triple walk (before the ruin-and-recreate search).
    pub triple_walk_share: f64,
    /// Probability of keeping an added value that frees nothing, decaying from start to end.
    pub walk_up_start: f64,
    pub walk_up_end: f64,
    /// How far above the best cost the walk may grow.
    pub walk_slack: usize,
    /// Remove every value a swap makes unnecessary (instead of one per swap).
    pub walk_greedy_prune: bool,
    /// Adapt the time shares of GPU rebuilds, CPU rebuilds and swaps to their recent reward
    /// (`MoveMix`) instead of keeping `gpu_share` and `walk_rebuild_share` fixed.
    pub walk_adaptive: bool,
    /// Candidates sampled per swap proposal; the one in the most triples with the set is taken (1:
    /// the first, as before).
    pub walk_pick: usize,
    /// Share of walk time spent on ejection chains (`ejection_chain`), and their most swaps.
    pub walk_chain_share: f64,
    pub walk_chain_depth: usize,
    /// Values `emit` may recompute when a set does not fit the registers (`Problem::rematerialize`).
    pub rematerialize: usize,
    /// Failed register checks in a row the walk may pass through before it goes back to its last
    /// set that fit (0: go back at the first). Overflow is then a cost paid for a while, not a wall.
    pub walk_register_patience: u32,
    /// Share of the walk's time spent in rebuild moves.
    pub walk_rebuild_share: f64,
    /// Probability that a rebuild without a one- or two-value answer tries three or four values.
    pub walk_deep_probability: f64,
    /// Share of the walk's time spent in cluster moves (R42): several targets near each other are
    /// taken as given, everything only they need is released, and they are rebuilt jointly.
    pub walk_cluster_share: f64,
    /// Most targets in one cluster move (at least 2).
    pub walk_cluster_size: usize,
    /// Programs at least this long check the registers every `walk_register_check_every`
    /// changes and return to the last fitting set when they no longer fit.
    pub walk_register_check_size: usize,
    pub walk_register_check_every: u64,
    /// When non-zero, a failed register check halves the interval down to this, and a passed
    /// one doubles it back up to `walk_register_check_every`.
    pub walk_register_check_min: u64,
    /// Build the scratch, windowed and beam seeds even when an input program is given. They
    /// rarely beat a searched input and cost seconds on large puzzles.
    pub seeds_with_input: bool,
    /// Start the walk from the best constructed seed even when an input program is given.
    pub walk_from_seed: bool,
    /// Also return the walk's final state (near-best, for recombination) as `Outcome::final_program`.
    pub emit_final: bool,
    /// Unix socket of the GPU lateral-rebuild service; the walk then spends `gpu_share` of its
    /// time on rebuild moves through it.
    pub gpu_socket: Option<String>,
    pub gpu_share: f64,
    /// Smallest exclusive support (instructions only that value needs) worth rebuilding.
    pub gpu_min_support: usize,
    /// When set, every swap on a register-checked program is undone if the program its derivations
    /// give in the last fitting order needs more than `registers + margin` registers.
    pub walk_register_gate: Option<usize>,
    /// Share of the time spent on window search after the walk (0 disables it).
    pub window_share: f64,
    /// Window sizes, drawn uniformly from this range of instructions.
    pub window_size: (usize, usize),
    /// Walk time inside each window.
    pub window_seconds: f64,
    /// Shorten windows by exhaustive helper placement (`window::exact_shorter`) instead of the walk.
    pub window_exact: bool,
    /// Let a window read every earlier value, not only the ones still live.
    pub window_all_prefix: bool,
    /// Order-annealing moves of a register check.
    pub walk_register_anneal: usize,
    /// Path relinking (R32): this many short walks from the input build an elite pool of final
    /// sets (0 disables it); see [`relink_search`].
    pub relink_walks: usize,
    /// Share of the walk time the elite walks get; the rest goes to the walk after relinking.
    pub relink_share: f64,
    /// Relink the elite sets pairwise and walk on from the best set on a path; when false the
    /// last walk starts from the shortest elite set instead (the restarts-only control).
    pub relink_paths: bool,
    /// Share of the walk time spent first on the R35 core search (0 disables it).
    pub core_share: f64,
    /// Values at least this many targets read form the shared core.
    pub core_min_reach: usize,
    /// Annealing temperature of the core search, start and end (instructions).
    pub core_temperature: (f64, f64),
    /// Instructions charged per register over the limit in the core search's objective.
    pub core_register_penalty: f64,
    /// Local core moves: keep every node not derived from a removed core value (with its own
    /// definition) and rebuild only what it loses, instead of every private chain.
    pub core_local: bool,
    /// The core search runs only on programs at least this long (it does not pay below 150).
    pub core_min_length: usize,
    /// Alternate core search and walk this many times, each round starting from the best program.
    pub core_rounds: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            max_removed: 4,
            register_penalty: 4.0,
            schedule_restarts: 3,
            order_anneal_iterations: 1_000,
            temperature_start: 0.6,
            temperature_end: 0.05,
            small_limit: 4_096,
            repair: RepairSettings {
                estimate_base: 2.0,
                estimate_per_bit: 0.12,
                options_kept: 6,
                three_step_budget: 1_500,
                factor_budget: 600,
                beam_width: 100,
                beam_alpha: 0.18,
                beam_probability: 1.0,
            },
            swap_probability: 0.4,
            drop_probability: 0.1,
            swap_candidates: 24,
            targeted_ruin_probability: 0.8,
            // A small portfolio: seeds differ a lot per puzzle, and the best one wins.
            beams: vec![
                BeamSettings {
                    width: 100,
                    alpha: 0.18,
                    leaves_with_targets: 72,
                    leaves_with_recent: 96,
                    ..BeamSettings::default()
                },
                BeamSettings {
                    width: 100,
                    alpha: 0.18,
                    leaves_with_targets: 52,
                    leaves_with_recent: 56,
                    ..BeamSettings::default()
                },
                BeamSettings {
                    width: 100,
                    alpha: 0.25,
                    leaves_with_targets: 64,
                    leaves_with_recent: 80,
                    ..BeamSettings::default()
                },
            ],
            triple_walk_share: 1.0,
            walk_up_start: 0.02,
            walk_up_end: 0.0005,
            walk_slack: 50,
            walk_greedy_prune: false,
            walk_adaptive: false,
            walk_pick: 1,
            walk_chain_share: 0.0,
            walk_chain_depth: 5,
            rematerialize: 0,
            walk_register_patience: 0,
            walk_rebuild_share: 0.2,
            walk_deep_probability: 0.4,
            walk_cluster_share: 0.0,
            walk_cluster_size: 4,
            walk_register_check_size: 60,
            walk_register_check_every: 100,
            walk_register_check_min: 8,
            seeds_with_input: false,
            walk_from_seed: false,
            emit_final: false,
            gpu_socket: None,
            gpu_share: 0.3,
            gpu_min_support: 4,
            walk_register_gate: None,
            window_share: 0.0,
            window_size: (30, 50),
            window_seconds: 0.2,
            window_exact: false,
            window_all_prefix: true,
            walk_register_anneal: 4_000,
            relink_walks: 0,
            relink_share: 0.5,
            relink_paths: true,
            core_share: 0.0,
            core_min_reach: 2,
            core_temperature: (1.0, 0.1),
            core_register_penalty: 1.0,
            core_local: true,
            core_min_length: 150,
            core_rounds: 3,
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

/// Seed: derive `values` from the starting values, then build every missing target.
fn construct_from(
    problem: &Problem,
    settings: &Settings,
    values: &[Value],
    random: &mut Random,
) -> Vec<(Value, Definition)> {
    let mut pool = ClosurePool::new(&problem.starting_values, problem.value_limit);
    pool.derive_all(values);
    pool.build_table();
    let mut repairer = Repairer::new(&mut pool, &settings.repair, random);
    for &target in &problem.targets {
        repairer.build(target);
    }
    prune_dead(problem, &pool.nodes)
}

/// Seed: build targets in ascending order, reusing only starting values, small values (at most
/// `small_limit`) and values created for the last `window` targets. Older values expire, which bounds
/// how long values stay live and so keeps register pressure low.
fn construct_windowed(
    problem: &Problem,
    settings: &Settings,
    window: usize,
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
        let mut pool = ClosurePool::new(&problem.starting_values, problem.value_limit);
        for &value in &small_values {
            pool.make_available(value);
        }
        let recent = values_per_target.len().saturating_sub(window);
        for values in &values_per_target[recent..] {
            for &value in values {
                pool.make_available(value);
            }
        }
        pool.build_table();
        Repairer::new(&mut pool, &settings.repair, random).build(target);
        let mut created = Vec::new();
        for &(value, definition) in &pool.nodes {
            if !all_values.insert(value) {
                continue;
            }
            all_nodes.push((value, definition));
            if value <= settings.small_limit {
                small_values.push(value);
            } else {
                created.push(value);
            }
        }
        values_per_target.push(created);
    }
    prune_dead(problem, &all_nodes)
}

/// Computed value -> computed values whose definition reads it.
fn readers_of(state: &ValueSet) -> FxHashMap<Value, Vec<Value>> {
    let mut readers: FxHashMap<Value, Vec<Value>> = FxHashMap::default();
    for (&value, definition) in state.definitions() {
        readers.entry(definition.left).or_default().push(value);
        if definition.right != definition.left {
            readers.entry(definition.right).or_default().push(value);
        }
    }
    readers
}

/// Remove `removed` and re-settle everything derived from them: keep a definition whose operands
/// are settled, otherwise re-derive from settled values only (smallest first, which keeps the graph
/// acyclic). Values that cannot be settled are removed too and returned.
fn remove_and_settle(
    state: &mut ValueSet,
    readers: &FxHashMap<Value, Vec<Value>>,
    removed: &[Value],
) -> Vec<Value> {
    let mut affected: FxHashSet<Value> = FxHashSet::default();
    let mut queue = removed.to_vec();
    while let Some(value) = queue.pop() {
        if affected.insert(value) {
            if let Some(value_readers) = readers.get(&value) {
                queue.extend(value_readers.iter().copied());
            }
        }
    }
    for &value in removed {
        state.remove(value);
    }
    let mut pending: Vec<Value> = affected
        .iter()
        .copied()
        .filter(|value| !removed.contains(value) && state.contains(*value))
        .collect();
    pending.sort_unstable();
    let mut unsettled: FxHashSet<Value> = pending.iter().copied().collect();
    loop {
        let before = pending.len();
        pending.retain(|&value| {
            let settled = |other: Value| state.contains(other) && !unsettled.contains(&other);
            let current = state.definitions()[&value];
            if settled(current.left) && settled(current.right) {
                unsettled.remove(&value);
                return false;
            }
            match find_definition(value, settled, state.members()) {
                Some(definition) => {
                    state.redefine(value, definition);
                    unsettled.remove(&value);
                    false
                }
                None => true,
            }
        });
        if pending.is_empty() || pending.len() == before {
            break;
        }
    }
    for &value in &pending {
        state.remove(value);
    }
    #[cfg(debug_assertions)]
    state.assert_consistent("after settling");
    pending
}

/// Remove `value` if every target survives re-settling; otherwise leave the state unchanged.
fn try_drop(problem: &Problem, state: &mut ValueSet, value: Value) -> bool {
    let position = state.log_position();
    let readers = readers_of(state);
    let lost = remove_and_settle(state, &readers, &[value]);
    if lost
        .iter()
        .any(|lost_value| problem.target_set.contains(lost_value))
    {
        state.rollback_to(position);
        return false;
    }
    true
}

fn random_computed_non_target(
    problem: &Problem,
    state: &ValueSet,
    random: &mut Random,
) -> Option<Value> {
    let members = state.members();
    for _ in 0..32 {
        let value = members[random.below(members.len())];
        if state.definitions().contains_key(&value) && !problem.target_set.contains(&value) {
            return Some(value);
        }
    }
    None
}

/// How many computed values read each value (each reader counted once).
fn read_counts(state: &ValueSet) -> FxHashMap<Value, u32> {
    let mut counts: FxHashMap<Value, u32> = FxHashMap::default();
    for definition in state.definitions().values() {
        *counts.entry(definition.left).or_insert(0) += 1;
        if definition.right != definition.left {
            *counts.entry(definition.right).or_insert(0) += 1;
        }
    }
    counts
}

/// Values that exist only to build `value`: they would become unread if `value` were rebuilt
/// some other way (never targets or starting values).
fn exclusive_support(
    problem: &Problem,
    state: &ValueSet,
    read_count: &FxHashMap<Value, u32>,
    value: Value,
) -> Vec<Value> {
    let mut released: FxHashMap<Value, u32> = FxHashMap::default();
    let mut support = Vec::new();
    let mut stack = vec![value];
    while let Some(current) = stack.pop() {
        let definition = state.definitions()[&current];
        let operands: &[Value] = if definition.left == definition.right {
            &[definition.left][..]
        } else {
            &[definition.left, definition.right][..]
        };
        for &operand in operands {
            if !state.definitions().contains_key(&operand) || problem.target_set.contains(&operand)
            {
                continue;
            }
            let released_reads = released.entry(operand).or_insert(0);
            *released_reads += 1;
            if *released_reads == read_count[&operand] {
                support.push(operand);
                stack.push(operand);
            }
        }
    }
    support
}

/// Targeted move: add a one-step value `w` that lets existing values be re-derived as `w op x`,
/// chosen (among a few samples) to free the most operands that only those values read.
fn swap(problem: &Problem, settings: &Settings, state: &mut ValueSet, random: &mut Random) {
    let key_count = state.one_step_keys().len();
    if key_count == 0 {
        return;
    }
    let read_count = read_counts(state);
    let computed: Vec<(Value, Definition)> = state
        .definitions()
        .iter()
        .map(|(value, definition)| (*value, *definition))
        .collect();
    let mut candidates = Vec::with_capacity(8);
    let mut best: Option<(i64, Value, Vec<(Value, Definition)>)> = None;
    for _ in 0..settings.swap_candidates {
        let helper = state.one_step_keys()[random.below(key_count)];
        if !state.is_one_step(helper) {
            continue;
        }
        let mut gain: i64 = -1;
        let mut redefinitions: Vec<(Value, Definition)> = Vec::new();
        for &(value, current) in &computed {
            let mut freed: i64 = 0;
            for operand in [current.left, current.right] {
                if state.definitions().contains_key(&operand)
                    && !problem.target_set.contains(&operand)
                    && read_count.get(&operand) == Some(&1)
                {
                    freed += 1;
                }
            }
            if current.left == current.right {
                freed = freed.min(1);
            }
            if freed == 0 {
                continue;
            }
            partner_candidates(value, helper, problem.value_limit, &mut candidates);
            if let Some(&(_, definition)) = candidates
                .iter()
                .find(|(other, _)| *other != value && state.contains(*other))
            {
                gain += freed;
                redefinitions.push((value, definition));
            }
        }
        if !redefinitions.is_empty()
            && best
                .as_ref()
                .is_none_or(|(best_gain, _, _)| gain > *best_gain)
        {
            best = Some((gain, helper, redefinitions));
        }
    }
    let Some((_, helper, redefinitions)) = best else {
        return;
    };
    let Some(definition) = state.one_step_definition(helper) else {
        return;
    };
    let position = state.log_position();
    state.insert(helper, definition);
    for (value, definition) in redefinitions {
        state.redefine(value, definition);
    }
    if !state.is_acyclic() {
        state.rollback_to(position);
        return;
    }
    remove_unneeded(problem, state);
    #[cfg(debug_assertions)]
    state.assert_consistent("after swap");
}

/// Cheap move: drop one random non-target value if all targets survive.
fn drop_one(problem: &Problem, state: &mut ValueSet, random: &mut Random) {
    if let Some(value) = random_computed_non_target(problem, state, random) {
        try_drop(problem, state, value);
        remove_unneeded(problem, state);
        #[cfg(debug_assertions)]
        state.assert_consistent("after drop");
    }
}

/// Remove a few values and everything derived from them, re-derive what still can be, rebuild
/// missing targets and drop values no target needs. Edits `state` in place (logged for rollback).
fn ruin_and_recreate(
    problem: &Problem,
    settings: &Settings,
    state: &mut ValueSet,
    random: &mut Random,
) {
    let computed: Vec<Value> = state.definitions().keys().copied().collect();
    if computed.is_empty() {
        return;
    }
    let readers = readers_of(state);
    let mut removed: Vec<Value> = Vec::new();
    if random.unit() < settings.targeted_ruin_probability {
        // Rebuild one value together with everything that exists only for it.
        let read_count = read_counts(state);
        let mut best_support: Vec<Value> = Vec::new();
        for _ in 0..8 {
            let value = computed[random.below(computed.len())];
            let support = exclusive_support(problem, state, &read_count, value);
            if removed.is_empty() || support.len() > best_support.len() {
                removed = vec![value];
                best_support = support;
            }
        }
        removed.extend(best_support);
    } else {
        let removed_count = 1 + random.below(settings.max_removed.min(computed.len()));
        removed = (0..removed_count)
            .map(|_| computed[random.below(computed.len())])
            .collect();
    }
    removed.sort_unstable();
    removed.dedup();
    remove_and_settle(state, &readers, &removed);

    let mut repairer = Repairer::new(state, &settings.repair, random);
    for &target in &problem.targets {
        if !repairer.pool.contains(target) {
            repairer.build(target);
        }
    }
    #[cfg(debug_assertions)]
    state.assert_consistent("after repair");
    canonicalize(problem, state);
    #[cfg(debug_assertions)]
    state.assert_consistent("after pruning");
}

/// Re-derive every computed value smallest first, scanning operands in derivation order (starting
/// values first). Definitions then lean on early, small values, which often leaves intermediate
/// values unread so `remove_unneeded` can drop them.
fn canonicalize(problem: &Problem, state: &mut ValueSet) {
    let mut settled: FxHashSet<Value> = problem.start_set.clone();
    let mut order: Vec<Value> = Vec::new();
    for &value in &problem.starting_values {
        if !order.contains(&value) {
            order.push(value);
        }
    }
    let mut pending: Vec<Value> = state.definitions().keys().copied().collect();
    pending.sort_unstable();
    loop {
        let before = pending.len();
        pending.retain(|&value| {
            match find_definition(value, |other| settled.contains(&other), &order) {
                Some(definition) => {
                    if state.definitions()[&value] != definition {
                        state.redefine(value, definition);
                    }
                    settled.insert(value);
                    order.push(value);
                    false
                }
                None => true,
            }
        });
        if pending.is_empty() || pending.len() == before {
            break;
        }
    }
    debug_assert!(
        pending.is_empty(),
        "every member was derivable before canonicalizing"
    );
    remove_unneeded(problem, state);
}

/// Remove computed values that are neither targets nor read by anything, repeatedly.
fn remove_unneeded(problem: &Problem, state: &mut ValueSet) {
    let mut read_count: FxHashMap<Value, u32> = FxHashMap::default();
    for definition in state.definitions().values() {
        *read_count.entry(definition.left).or_insert(0) += 1;
        if definition.right != definition.left {
            *read_count.entry(definition.right).or_insert(0) += 1;
        }
    }
    let mut queue: Vec<Value> = state
        .definitions()
        .keys()
        .copied()
        .filter(|value| !problem.target_set.contains(value) && !read_count.contains_key(value))
        .collect();
    while let Some(value) = queue.pop() {
        let Some(&definition) = state.definitions().get(&value) else {
            continue;
        };
        state.remove(value);
        let operands = if definition.left == definition.right {
            vec![definition.left]
        } else {
            vec![definition.left, definition.right]
        };
        for operand in operands {
            if let Some(count) = read_count.get_mut(&operand) {
                *count -= 1;
                if *count == 0
                    && !problem.target_set.contains(&operand)
                    && state.definitions().contains_key(&operand)
                {
                    queue.push(operand);
                }
            }
        }
    }
}

/// (peak registers, objective) of a node list.
fn evaluate(
    problem: &Problem,
    settings: &Settings,
    nodes: &[(Value, Definition)],
    random: &mut Random,
) -> (usize, f64) {
    let graph = Graph::new(nodes, &problem.starting_values);
    let (_, peak) = graph.best_order(
        random,
        settings.schedule_restarts,
        settings.order_anneal_iterations,
        problem.registers,
    );
    let excess = peak.saturating_sub(problem.registers).min(1_000_000) as f64;
    (
        peak,
        nodes.len() as f64 + settings.register_penalty * excess,
    )
}

/// Where `emit` writes value sets shorter than the best that miss the registers by at most
/// `NEAR_MISS_MARGIN` (engine `--near-miss PATH`), for offline register fitting (research log R30).
pub static NEAR_MISS: OnceLock<Mutex<File>> = OnceLock::new();
const NEAR_MISS_MARGIN: usize = 4;

/// Every value the walk holds while within `ELF_POOL_SLACK` (default 0) of its best cost, one JSON line per
/// task at the end of `improve` (engine `--value-pool PATH`), for exact recombination of the whole
/// walk (research log R41).
pub static VALUE_POOL: OnceLock<Mutex<File>> = OnceLock::new();
static VALUE_POOLS: OnceLock<Mutex<FxHashMap<String, FxHashSet<Value>>>> = OnceLock::new();
fn value_pool_slack() -> usize {
    static SLACK: OnceLock<usize> = OnceLock::new();
    *SLACK.get_or_init(|| {
        std::env::var("ELF_POOL_SLACK").ok().and_then(|text| text.parse().ok()).unwrap_or(0)
    })
}
/// Sample the walk state every this many checks (a state changes by one value per move).
const VALUE_POOL_EVERY: u64 = 8;

thread_local! {
    static VALUE_POOL_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn pool_values(task: &Task, set: &TripleSet, best_cost: usize) {
    if VALUE_POOL.get().is_none() || set.cost() > best_cost + value_pool_slack() {
        return;
    }
    let calls = VALUE_POOL_CALLS.with(|cell| {
        cell.set(cell.get() + 1);
        cell.get()
    });
    if calls % VALUE_POOL_EVERY != 0 {
        return;
    }
    let values = set.member_values();
    let mut pools = VALUE_POOLS
        .get_or_init(|| Mutex::new(FxHashMap::default()))
        .lock()
        .expect("value pools");
    pools.entry(task.id.clone()).or_default().extend(values);
}

fn flush_value_pool(task: &Task, extra: &[Value]) {
    let Some(sink) = VALUE_POOL.get() else { return };
    let mut values = VALUE_POOLS
        .get_or_init(|| Mutex::new(FxHashMap::default()))
        .lock()
        .expect("value pools")
        .remove(&task.id)
        .unwrap_or_default();
    values.extend(extra.iter().copied());
    let mut values: Vec<Value> = values.into_iter().collect();
    values.sort_unstable();
    let line = serde_json::json!({"id": task.id, "values": values});
    let mut file = sink.lock().expect("value-pool sink");
    writeln!(file, "{line}").expect("write value pool");
}

fn record_near_miss(task: &Task, nodes: &[(Value, Definition)], peak: usize, registers: usize) {
    let Some(sink) = NEAR_MISS.get() else { return };
    if peak > registers + NEAR_MISS_MARGIN {
        return;
    }
    let nodes: Vec<(Value, &str, Value, Value)> = nodes
        .iter()
        .map(|(value, definition)| {
            (
                *value,
                definition.operator.symbol(),
                definition.left,
                definition.right,
            )
        })
        .collect();
    let line =
        serde_json::json!({"id": task.id, "length": nodes.len(), "peak": peak, "nodes": nodes});
    let mut file = sink.lock().expect("near-miss sink");
    writeln!(file, "{line}").expect("write near miss");
}

/// Schedule and register-allocate `nodes`; the program is replayed so an invalid one (from a
/// search bug) is never reported.
fn emit(
    task: &Task,
    problem: &Problem,
    nodes: &[(Value, Definition)],
    random: &mut Random,
) -> Option<Vec<Instruction>> {
    let graph = Graph::new(nodes, &problem.starting_values);
    let (order, peak) = graph.best_order(random, 200, 50_000, problem.registers);
    let program = if peak <= problem.registers {
        graph.emit(&order, problem.registers)?
    } else if problem.rematerialize > 0 {
        graph.emit_rematerialized(&order, problem.registers, problem.rematerialize)?
    } else {
        record_near_miss(task, nodes, peak, problem.registers);
        return None;
    };
    match replay(task, &program) {
        Ok(_) => Some(program),
        Err(error) => {
            eprintln!("{}: discarded invalid program ({error})", task.id);
            None
        }
    }
}

/// Every `w` from which `x` follows in one instruction together with `a`.
pub(crate) fn inverse_operands(x: Value, a: Value, limit: Value, mut found: impl FnMut(Value)) {
    if x > a {
        found(x - a);
    } else if a > x {
        found(a - x);
    }
    if x <= limit - a {
        found(x + a);
    }
    if a > 1 {
        if x % a == 0 {
            found(x / a);
        }
        if a > x && a % x == 0 {
            found(a / x);
        }
        if x <= limit / a {
            found(x * a);
        }
    }
}

/// Reused buffers of the rebuild move.
#[derive(Default)]
struct RebuildScratch {
    gone: Vec<Value>,
    queue: Vec<Value>,
    blocked: Vec<Value>,
    known: Vec<Value>,
    one_step: FxHashSet<Value>,
    one_step_list: Vec<Value>,
    known_set: FxHashSet<Value>,
    sorted: Vec<Value>,
}

const REBUILD_MAX_FREED: usize = 6;
const REBUILD_MAX_CHECKS: usize = 20_000;

/// Pick a value, collect what becomes unnecessary if it were given for free, and re-derive it
/// with one or two new values (one step from the rest, or two steps through a new value) when that
/// is not more expensive than what it frees (one more allowed while the walk may grow).
fn walk_rebuild(
    set: &mut TripleSet,
    value_limit: Value,
    random: &mut Random,
    may_grow: bool,
    deep_probability: f64,
    scratch: &mut RebuildScratch,
) -> bool {
    let members = set.member_values();
    if members.is_empty() {
        return false;
    }
    let x = members[random.below(members.len())];
    scratch.gone.clear();
    scratch.queue.clear();
    set.neighbors(x, &mut scratch.queue);
    while !scratch.queue.is_empty() && scratch.gone.len() < REBUILD_MAX_FREED {
        let index = random.below(scratch.queue.len());
        let candidate = scratch.queue.swap_remove(index);
        if candidate == x || scratch.gone.contains(&candidate) {
            continue;
        }
        scratch.blocked.clear();
        scratch.blocked.extend_from_slice(&scratch.gone);
        scratch.blocked.push(candidate);
        if set.derivable(Some(x), &scratch.blocked, &mut scratch.known) {
            scratch.gone.push(candidate);
            set.neighbors(candidate, &mut scratch.queue);
        }
    }
    let freed = scratch.gone.len();
    if !(freed >= 2 || (freed == 1 && may_grow && random.below(4) == 0)) {
        return false;
    }
    let allowed = freed + usize::from(may_grow);
    scratch.blocked.clear();
    scratch.blocked.extend_from_slice(&scratch.gone);
    scratch.blocked.push(x);
    set.derivable(None, &scratch.blocked, &mut scratch.known);
    let known = &scratch.known;
    scratch.one_step.clear();
    for i in 0..known.len() {
        let y = known[i];
        for &z in &known[..=i] {
            if z <= value_limit - y {
                scratch.one_step.insert(y + z);
            }
            if y > 1 && z > 1 && z <= value_limit / y {
                scratch.one_step.insert(y * z);
            }
            let (high, low) = if y >= z { (y, z) } else { (z, y) };
            if high > low {
                scratch.one_step.insert(high - low);
            }
            if low > 1 && high % low == 0 {
                scratch.one_step.insert(high / low);
            }
        }
    }
    let one_step = &scratch.one_step;
    let is_new = |value: Value| value != x && !set.contains(value);
    // One new value: x = w op k with w one step from the rest.
    let mut choice: Option<(Value, Option<Value>)> = None;
    let mut ties = 0usize;
    for &k in known {
        inverse_operands(x, k, value_limit, |w| {
            if is_new(w) && one_step.contains(&w) {
                ties += 1;
                if random.below(ties) == 0 {
                    choice = Some((w, None));
                }
            }
        });
    }
    if choice.is_none() && allowed >= 2 {
        // Two new values: x = w2 op k with w2 = w1 op k' (w1 one step away), or x = w1 op w2.
        let mut checks = 0usize;
        let offset = random.below(known.len().max(1));
        for index in 0..known.len() {
            if checks > REBUILD_MAX_CHECKS {
                break;
            }
            let k = known[(index + offset) % known.len()];
            inverse_operands(x, k, value_limit, |w2| {
                if !is_new(w2) {
                    return;
                }
                for &k2 in known {
                    checks += 1;
                    inverse_operands(w2, k2, value_limit, |w1| {
                        if w1 != w2 && is_new(w1) && one_step.contains(&w1) {
                            ties += 1;
                            if random.below(ties) == 0 {
                                choice = Some((w1, Some(w2)));
                            }
                        }
                    });
                }
            });
        }
        scratch.one_step_list.clear();
        scratch.one_step_list.extend(one_step.iter().copied());
        let list = &scratch.one_step_list;
        let offset = random.below(list.len().max(1));
        for index in 0..list.len().min(REBUILD_MAX_CHECKS) {
            let w1 = list[(index + offset) % list.len()];
            if !is_new(w1) {
                continue;
            }
            inverse_operands(x, w1, value_limit, |w2| {
                if w2 != w1 && is_new(w2) && one_step.contains(&w2) {
                    ties += 1;
                    if random.below(ties) == 0 {
                        choice = Some((w1, Some(w2)));
                    }
                }
            });
        }
    }
    let mut new_values: Vec<Value> = match choice {
        Some((first, second)) => [Some(first), second].into_iter().flatten().collect(),
        None => Vec::new(),
    };
    if new_values.is_empty() && allowed >= 3 && freed >= 2 && random.unit() < deep_probability {
        new_values = deep_rebuild(set, x, value_limit, allowed, random, scratch);
    }
    if new_values.is_empty() {
        return false;
    }
    let mut added: Vec<Value> = Vec::new();
    for value in new_values {
        if !set.contains(value) {
            set.enumerate(value);
            set.add(value);
            added.push(value);
        }
    }
    let mut removed = 0;
    for index in 0..scratch.gone.len() {
        let value = scratch.gone[index];
        if set.contains(value) && set.removable(value) && set.closure_without(value) {
            set.remove(value);
            removed += 1;
        }
    }
    if added.len() > removed + usize::from(may_grow) {
        for &value in added.iter().rev() {
            if set.contains(value) && set.closure_without(value) {
                set.remove(value);
            }
        }
        return false;
    }
    true
}

const CLUSTER_MAX_FREED: usize = 15;
const CLUSTER_ORDERS: usize = 6;
const CLUSTER_MAX_CHECKS: usize = 4_000;

/// Values one instruction from `known` (sums, products, positive differences, exact quotients).
fn extend_one_step(one_step: &mut FxHashSet<Value>, known: &[Value], new: Value, value_limit: Value) {
    for &y in known.iter().chain(std::iter::once(&new)) {
        let z = new;
        if z <= value_limit - y {
            one_step.insert(y + z);
        }
        if y > 1 && z > 1 && z <= value_limit / y {
            one_step.insert(y * z);
        }
        let (high, low) = if y >= z { (y, z) } else { (z, y) };
        if high > low {
            one_step.insert(high - low);
        }
        if low > 1 && high % low == 0 {
            one_step.insert(high / low);
        }
    }
}

/// Fewest new values (0, 1 or 2) that make `x` from `known`, given the values one step from
/// `known`; `None` when it takes more. Returns the new values in build order.
fn cheapest_rebuild(
    x: Value,
    known: &[Value],
    known_set: &FxHashSet<Value>,
    one_step: &FxHashSet<Value>,
    is_new: &dyn Fn(Value) -> bool,
    value_limit: Value,
    random: &mut Random,
) -> Option<Vec<Value>> {
    if one_step.contains(&x) {
        return Some(Vec::new());
    }
    let mut choice: Option<Value> = None;
    let mut ties = 0usize;
    for &k in known {
        inverse_operands(x, k, value_limit, |w| {
            if is_new(w) && !known_set.contains(&w) && one_step.contains(&w) {
                ties += 1;
                if random.below(ties) == 0 {
                    choice = Some(w);
                }
            }
        });
    }
    if let Some(w) = choice {
        return Some(vec![w]);
    }
    let mut pair: Option<(Value, Value)> = None;
    let mut checks = 0usize;
    let offset = random.below(known.len().max(1));
    for index in 0..known.len() {
        if checks > CLUSTER_MAX_CHECKS {
            break;
        }
        let k = known[(index + offset) % known.len()];
        inverse_operands(x, k, value_limit, |w2| {
            if !is_new(w2) || known_set.contains(&w2) {
                return;
            }
            for &k2 in known {
                checks += 1;
                inverse_operands(w2, k2, value_limit, |w1| {
                    if w1 != w2 && is_new(w1) && !known_set.contains(&w1) && one_step.contains(&w1) {
                        ties += 1;
                        if random.below(ties) == 0 {
                            pair = Some((w1, w2));
                        }
                    }
                });
            }
        });
    }
    pair.map(|(w1, w2)| vec![w1, w2])
}

/// Cluster move (R42): take a target and up to `size - 1` targets near it as given, release every
/// value that only they need (at most `CLUSTER_MAX_FREED`), and rebuild the targets one after
/// another so later ones can use the helpers made for earlier ones; of a few orders the cheapest
/// is applied when it adds no more values than it freed (one more while the walk may grow).
fn walk_cluster(
    set: &mut TripleSet,
    targets: &[Value],
    value_limit: Value,
    size: usize,
    random: &mut Random,
    may_grow: bool,
    scratch: &mut RebuildScratch,
) -> bool {
    let members: FxHashSet<Value> = set.member_values().into_iter().collect();
    let present: Vec<Value> = targets.iter().copied().filter(|t| members.contains(t)).collect();
    if present.len() < 2 {
        return false;
    }
    // The cluster: a random target, then targets in triples with its neighbours.
    let first = present[random.below(present.len())];
    let mut cluster = vec![first];
    let mut near: Vec<Value> = Vec::new();
    scratch.queue.clear();
    set.neighbors(first, &mut scratch.queue);
    for index in 0..scratch.queue.len().min(64) {
        let helper = scratch.queue[index];
        near.clear();
        set.partners(helper, &mut near);
        for &value in &near {
            if value != first && present.contains(&value) && !cluster.contains(&value) && cluster.len() < size {
                if random.below(2) == 0 {
                    cluster.push(value);
                }
            }
        }
    }
    if cluster.len() < 2 {
        return false;
    }
    // Release what only the cluster needs.
    scratch.gone.clear();
    scratch.queue.clear();
    for &target in &cluster {
        set.neighbors(target, &mut scratch.queue);
    }
    while !scratch.queue.is_empty() && scratch.gone.len() < CLUSTER_MAX_FREED {
        let index = random.below(scratch.queue.len());
        let candidate = scratch.queue.swap_remove(index);
        if cluster.contains(&candidate) || scratch.gone.contains(&candidate) || targets.contains(&candidate) {
            continue;
        }
        scratch.blocked.clear();
        scratch.blocked.extend_from_slice(&scratch.gone);
        scratch.blocked.push(candidate);
        if set.derivable_many(&cluster, &scratch.blocked, &mut scratch.known) {
            scratch.gone.push(candidate);
            set.neighbors(candidate, &mut scratch.queue);
        }
    }
    let freed = scratch.gone.len();
    if freed < 2 {
        return false;
    }
    let allowed = freed + usize::from(may_grow);
    scratch.blocked.clear();
    scratch.blocked.extend_from_slice(&scratch.gone);
    scratch.blocked.extend_from_slice(&cluster);
    set.derivable(None, &scratch.blocked, &mut scratch.known);
    let base_known = scratch.known.clone();
    let mut base_one_step: FxHashSet<Value> = FxHashSet::default();
    for i in 0..base_known.len() {
        let y = base_known[i];
        extend_one_step(&mut base_one_step, &base_known[..i], y, value_limit);
    }
    let gone = scratch.gone.clone();
    let is_new = |value: Value| !members.contains(&value) || gone.contains(&value);
    let mut best: Option<Vec<Value>> = None;
    for _ in 0..CLUSTER_ORDERS {
        let mut order = cluster.clone();
        for i in (1..order.len()).rev() {
            order.swap(i, random.below(i + 1));
        }
        let mut known = base_known.clone();
        let mut known_set: FxHashSet<Value> = known.iter().copied().collect();
        let mut one_step = base_one_step.clone();
        let mut added: Vec<Value> = Vec::new();
        let mut ok = true;
        for &target in &order {
            let Some(new_values) =
                cheapest_rebuild(target, &known, &known_set, &one_step, &is_new, value_limit, random)
            else {
                ok = false;
                break;
            };
            for value in new_values.into_iter().chain(std::iter::once(target)) {
                if known_set.insert(value) {
                    extend_one_step(&mut one_step, &known, value, value_limit);
                    known.push(value);
                    if value != target {
                        added.push(value);
                    }
                }
            }
            if added.len() > allowed || best.as_ref().is_some_and(|b| added.len() >= b.len()) {
                ok = false;
                break;
            }
        }
        if ok {
            best = Some(added);
        }
    }
    let Some(new_values) = best else {
        return false;
    };
    // A rebuild that reuses only released values changes nothing.
    if new_values.iter().all(|value| members.contains(value)) {
        return false;
    }
    let mut added: Vec<Value> = Vec::new();
    for value in new_values {
        if !set.contains(value) {
            set.enumerate(value);
            set.add(value);
            added.push(value);
        }
    }
    let mut removed = 0;
    for &value in &gone {
        if set.contains(value) && set.removable(value) && set.closure_without(value) {
            set.remove(value);
            removed += 1;
        }
    }
    if added.len() > removed + usize::from(may_grow) {
        for &value in added.iter().rev() {
            if set.contains(value) && set.closure_without(value) {
                set.remove(value);
            }
        }
        return false;
    }
    true
}

/// Three or four new values: a product near `x` corrected by an available value
/// (`x = A * B ± R`, with A, B, R available or one step away and the product new), or a chain
/// `x = (w1 op w2) op a` with w1, w2 one step away. Returns the new values in build order, or none.
fn deep_rebuild(
    set: &TripleSet,
    x: Value,
    value_limit: Value,
    allowed: usize,
    random: &mut Random,
    scratch: &mut RebuildScratch,
) -> Vec<Value> {
    scratch.known_set.clear();
    scratch.known_set.extend(scratch.known.iter().copied());
    scratch.sorted.clear();
    scratch.sorted.extend(scratch.one_step.iter().copied());
    scratch.sorted.extend(scratch.known.iter().copied());
    scratch.sorted.sort_unstable();
    scratch.sorted.dedup();
    let known = &scratch.known;
    let known_set = &scratch.known_set;
    let one_step = &scratch.one_step;
    let sorted = &scratch.sorted;
    let mut best: Vec<Value> = Vec::new();
    let mut best_count = allowed + 1;
    let mut ties = 0usize;
    let mut checks = 0usize;
    // Values to add for `needed` (the last one may be outside one_step: it is built from the rest).
    let mut take = |needed: &[Value], random: &mut Random| {
        let mut fresh: Vec<Value> = Vec::with_capacity(needed.len());
        for (index, &value) in needed.iter().enumerate() {
            if value == x || value == 0 {
                return;
            }
            if known_set.contains(&value) {
                continue;
            }
            if set.contains(value) {
                return;
            }
            if index + 1 < needed.len() && !one_step.contains(&value) {
                return;
            }
            if !fresh.contains(&value) {
                fresh.push(value);
            }
        }
        if fresh.is_empty() || fresh.len() > best_count {
            return;
        }
        if fresh.len() < best_count {
            best_count = fresh.len();
            ties = 0;
        }
        ties += 1;
        if random.below(ties) == 0 {
            best = fresh;
        }
    };
    let stride = (sorted.len() / 6000).max(1);
    let offset = random.below(stride);
    let multipliers = known
        .iter()
        .copied()
        .chain(sorted.iter().copied().skip(offset).step_by(stride));
    for b in multipliers {
        if b < 2 || b > x {
            continue;
        }
        let quotient = x / b;
        let position = sorted.partition_point(|&value| value < quotient);
        for index in position.saturating_sub(3)..(position + 4).min(sorted.len()) {
            let a = sorted[index];
            if a < 2 || a > value_limit / b {
                continue;
            }
            let product = a * b;
            if product == x {
                continue;
            }
            let correction = product.abs_diff(x);
            if correction != x
                && (known_set.contains(&correction) || one_step.contains(&correction))
                && checks < REBUILD_MAX_CHECKS
            {
                checks += 1;
                take(&[a, b, correction, product], random);
            }
        }
    }
    if allowed >= 3 && !known.is_empty() {
        for _ in 0..2 {
            let a = known[random.below(known.len())];
            inverse_operands(x, a, value_limit, |y| {
                if set.contains(y) {
                    return;
                }
                for &first in one_step {
                    if checks >= REBUILD_MAX_CHECKS {
                        return;
                    }
                    inverse_operands(y, first, value_limit, |second| {
                        if second != first && one_step.contains(&second) {
                            checks += 1;
                            take(&[first, second, y], random);
                        }
                    });
                }
            });
        }
    }
    if best_count <= allowed {
        best
    } else {
        Vec::new()
    }
}

/// Derivations ordered after `positions` (from the last schedule that fit); a value without a
/// position goes just before the earliest member it shares a triple with.
fn guided_nodes(
    set: &mut TripleSet,
    positions: &FxHashMap<Value, f64>,
) -> Option<Vec<(Value, Definition)>> {
    let mut fallback: FxHashMap<Value, f64> = FxHashMap::default();
    let mut partners: Vec<Value> = Vec::new();
    for value in set.member_values() {
        if positions.contains_key(&value) {
            continue;
        }
        partners.clear();
        set.partners(value, &mut partners);
        let earliest = partners
            .iter()
            .filter_map(|partner| positions.get(partner))
            .fold(f64::INFINITY, |low, &position| low.min(position));
        fallback.insert(
            value,
            if earliest.is_finite() {
                earliest - 0.5
            } else {
                1e9
            },
        );
    }
    set.derivations_by(|value| {
        positions
            .get(&value)
            .or_else(|| fallback.get(&value))
            .copied()
            .unwrap_or(-1.0)
    })
}

/// Positions of the values in a scheduled order.
fn order_positions(nodes: &[(Value, Definition)], order: &[usize]) -> FxHashMap<Value, f64> {
    order
        .iter()
        .enumerate()
        .map(|(step, &node)| (nodes[node].0, step as f64))
        .collect()
}

/// Walk over value sets: add a value that joins at least two triples, drop one it makes
/// unnecessary (cost-neutral), sometimes keep it without a drop, and prune whatever becomes
/// unnecessary. Registers are checked only when the set is shorter than the best program.
/// Returns the walk's best value set (in derivation order), its iteration count and the members
/// of its final set (which may not fit the registers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn triple_walk(
    task: &Task,
    problem: &Problem,
    settings: &Settings,
    seed_nodes: &[(Value, Definition)],
    reference_order: Option<&[Value]>,
    seconds: f64,
    random: &mut Random,
    best_length: &mut usize,
    best_program: &mut Option<Vec<Instruction>>,
) -> (Vec<(Value, Definition)>, u64, Vec<Value>) {
    let load = |values: &[Value]| load_triples(problem, values);
    let seed_values: Vec<Value> = seed_nodes.iter().map(|&(value, _)| value).collect();
    let mut set = load(&seed_values);
    // Last state known to fit the registers (large programs drift into sets that do not).
    let check_registers = seed_nodes.len() >= settings.walk_register_check_size;
    let mut feasible_values = seed_values;
    let mut positions: FxHashMap<Value, f64> = match reference_order {
        Some(values) => {
            let mut positions = FxHashMap::default();
            for (step, &value) in values.iter().enumerate() {
                positions.entry(value).or_insert(step as f64);
            }
            positions
        }
        None => {
            let graph = Graph::new(seed_nodes, &problem.starting_values);
            let (order, _) = graph.best_order(random, 50, 20_000, problem.registers);
            order_positions(seed_nodes, &order)
        }
    };
    let mut register_checks = 0u64;
    let mut register_backtracks = 0u64;
    let mut failed_in_a_row = 0u32;
    let mut changes_since_check = 0u64;
    let mut check_interval = settings.walk_register_check_every;
    if std::env::var_os("ELF_DEBUG").is_some() {
        eprintln!(
            "{} walk start: cost {} triples {} candidates {}",
            task.id,
            set.cost(),
            set.triple_count(),
            set.candidate_count()
        );
    }
    let mut best_nodes: Vec<(Value, Definition)> = seed_nodes.to_vec();
    let mut best_cost = set.cost();
    let started = Instant::now();
    let mut partners: Vec<Value> = Vec::new();
    let mut removal: Vec<Value> = Vec::new();
    let mut iterations = 0u64;
    let mut accepted = 0u64;
    let mut proposals = 0u64;
    let mut ups = 0u64;
    let mut up_probability = settings.walk_up_start;
    let mut scratch = RebuildScratch::default();
    let mut rebuild_seconds = 0.0;
    let mut rebuilds = 0u64;
    let mut cluster_seconds = 0.0;
    let mut clusters = 0u64;
    let mut clusters_kept = 0u64;
    let mut register_failures = 0u64;
    let mut failed_cost = usize::MAX;
    let mut gate_checks = 0u64;
    let mut gate_rejections = 0u64;
    let mut gpu_seconds = 0.0;
    let mut gpu_requests = 0u64;
    let mut gpu_moves = 0u64;
    let mut gpu_savings = 0u64;
    let mut chain_seconds = 0.0;
    let mut chains = 0u64;
    let mut chains_kept = 0u64;
    let mut mix = MoveMix::new(
        settings.gpu_share,
        settings.walk_rebuild_share,
        settings.gpu_socket.is_some(),
    );
    loop {
        if iterations & 63 == 0 {
            let elapsed = started.elapsed().as_secs_f64();
            if elapsed >= seconds {
                break;
            }
            up_probability = settings.walk_up_start
                * (settings.walk_up_end / settings.walk_up_start).powf(elapsed / seconds);
            if iterations % (1 << 17) == 0 && std::env::var_os("ELF_TRACE").is_some() {
                eprintln!(
                    "  t {elapsed:.1} up {up_probability:.5} cost {} best {best_cost} candidates {} triples {}",
                    set.cost(),
                    set.candidate_count(),
                    set.triple_count()
                );
            }
        }
        iterations += 1;
        if settings.walk_adaptive && iterations & 255 == 0 {
            mix.update();
        }
        if check_registers && changes_since_check >= check_interval {
            changes_since_check = 0;
            register_checks += 1;
            let fitted = guided_nodes(&mut set, &positions).and_then(|nodes| {
                let graph = Graph::new(&nodes, &problem.starting_values);
                let identity: Vec<usize> = (0..nodes.len()).collect();
                if register_checks <= 3 && std::env::var_os("ELF_DEBUG").is_some() {
                    eprintln!(
                        "{} check {register_checks}: cost {} guided peak {}",
                        task.id,
                        nodes.len(),
                        graph.peak(&identity)
                    );
                }
                let (order, peak) = if graph.peak(&identity) <= problem.registers {
                    let peak = graph.peak(&identity);
                    (identity, peak)
                } else {
                    graph.anneal_order(
                        identity,
                        settings.walk_register_anneal,
                        problem.registers,
                        random,
                    )
                };
                (peak <= problem.registers).then(|| order_positions(&nodes, &order))
            });
            if let Some(fitted_positions) = fitted {
                failed_in_a_row = 0;
                feasible_values = set.member_values();
                positions = fitted_positions;
                if settings.walk_register_check_min > 0 {
                    check_interval = (check_interval * 2).min(settings.walk_register_check_every);
                }
            } else if failed_in_a_row < settings.walk_register_patience {
                // Keep walking through the overflow for a while; best programs still must fit.
                failed_in_a_row += 1;
            } else {
                failed_in_a_row = 0;
                register_backtracks += 1;
                if settings.walk_register_check_min > 0 {
                    check_interval = (check_interval / 2).max(settings.walk_register_check_min);
                }
                set = load(&feasible_values);
                failed_cost = usize::MAX;
            }
        }
        if let Some(socket) = &settings.gpu_socket {
            let gpu_due = if settings.walk_adaptive {
                mix.due(0)
            } else {
                gpu_seconds < settings.gpu_share * started.elapsed().as_secs_f64()
            };
            if gpu_due {
                let move_started = Instant::now();
                let before = set.cost();
                let best_before = best_cost;
                gpu_requests += 1;
                if gpu_rebuild_move(
                    &mut set,
                    problem,
                    settings,
                    socket,
                    &positions,
                    random,
                    best_cost,
                    up_probability,
                    &load,
                ) {
                    gpu_moves += 1;
                    gpu_savings += before.saturating_sub(set.cost()) as u64;
                    changes_since_check += 1;
                }
                gpu_seconds += move_started.elapsed().as_secs_f64();
                walk_check_best(
                    task,
                    problem,
                    &mut set,
                    random,
                    &mut best_cost,
                    &mut best_nodes,
                    best_length,
                    best_program,
                    &mut register_failures,
                    &mut failed_cost,
                    &positions,
                );
                mix.record(
                    0,
                    move_started.elapsed().as_secs_f64(),
                    before.saturating_sub(set.cost()),
                    best_before.saturating_sub(best_cost),
                );
                continue;
            }
        }
        if settings.walk_cluster_share > 0.0
            && cluster_seconds < settings.walk_cluster_share * started.elapsed().as_secs_f64()
        {
            let cluster_started = Instant::now();
            let may_grow = set.cost() < best_cost + settings.walk_slack
                && random.unit() < up_probability.sqrt();
            clusters += 1;
            if walk_cluster(
                &mut set,
                &problem.targets,
                problem.value_limit,
                settings.walk_cluster_size.max(2),
                random,
                may_grow,
                &mut scratch,
            ) {
                clusters_kept += 1;
                changes_since_check += 1;
            }
            cluster_seconds += cluster_started.elapsed().as_secs_f64();
            walk_check_best(
                task,
                problem,
                &mut set,
                random,
                &mut best_cost,
                &mut best_nodes,
                best_length,
                best_program,
                &mut register_failures,
                &mut failed_cost,
                &positions,
            );
            continue;
        }
        let rebuild_due = if settings.walk_adaptive {
            mix.due(1)
        } else {
            settings.walk_rebuild_share > 0.0
                && rebuild_seconds < settings.walk_rebuild_share * started.elapsed().as_secs_f64()
        };
        if rebuild_due {
            let rebuild_started = Instant::now();
            let before = set.cost();
            let best_before = best_cost;
            let may_grow = set.cost() < best_cost + settings.walk_slack
                && random.unit() < up_probability.sqrt();
            if walk_rebuild(
                &mut set,
                problem.value_limit,
                random,
                may_grow,
                settings.walk_deep_probability,
                &mut scratch,
            ) {
                rebuilds += 1;
                changes_since_check += 1;
            }
            let rebuild_elapsed = rebuild_started.elapsed().as_secs_f64();
            rebuild_seconds += rebuild_elapsed;
            walk_check_best(
                task,
                problem,
                &mut set,
                random,
                &mut best_cost,
                &mut best_nodes,
                best_length,
                best_program,
                &mut register_failures,
                &mut failed_cost,
                &positions,
            );
            mix.record(
                1,
                rebuild_elapsed,
                before.saturating_sub(set.cost()),
                best_before.saturating_sub(best_cost),
            );
            continue;
        }
        if settings.walk_chain_share > 0.0
            && chain_seconds < settings.walk_chain_share * started.elapsed().as_secs_f64()
        {
            let chain_started = Instant::now();
            chains += 1;
            if ejection_chain(
                &mut set,
                random,
                settings.walk_chain_depth,
                &mut partners,
                &mut removal,
            ) {
                chains_kept += 1;
                changes_since_check += 1;
            }
            chain_seconds += chain_started.elapsed().as_secs_f64();
            walk_check_best(
                task,
                problem,
                &mut set,
                random,
                &mut best_cost,
                &mut best_nodes,
                best_length,
                best_program,
                &mut register_failures,
                &mut failed_cost,
                &positions,
            );
            continue;
        }
        let count = set.candidate_count();
        if count == 0 {
            break;
        }
        let w = if settings.walk_pick > 1 {
            // Hcub-style: of several candidates, take the one in the most triples with the set,
            // the one most likely to let several values go at once.
            let mut chosen: Option<(Value, usize)> = None;
            for _ in 0..settings.walk_pick {
                let candidate = set.candidate(random.below(count));
                if candidate == 1 || set.contains(candidate) {
                    continue;
                }
                set.enumerate(candidate);
                let relations = set.relations.len();
                if relations >= 2
                    && chosen.is_none_or(|(_, most)| relations > most)
                    && set.relations_derive()
                {
                    chosen = Some((candidate, relations));
                }
            }
            let Some((w, _)) = chosen else {
                continue;
            };
            set.enumerate(w);
            w
        } else {
            let w = set.candidate(random.below(count));
            if w == 1 || set.contains(w) {
                continue;
            }
            set.enumerate(w);
            if set.relations.len() < 2 || !set.relations_derive() {
                continue;
            }
            w
        };
        proposals += 1;
        let swap_before = set.cost();
        let swap_best_before = best_cost;
        set.relation_partners(&mut partners);
        set.add_tentative(w);
        removal.clear();
        for &partner in &partners {
            set.neighbors(partner, &mut removal);
        }
        removal.retain(|&value| value != w);
        removal.sort_unstable();
        removal.dedup();
        for index in (1..removal.len()).rev() {
            removal.swap(index, random.below(index + 1));
        }
        let mut removed_values: Vec<Value> = Vec::new();
        for &value in &removal {
            if set.contains(value) && set.closure_without(value) {
                set.remove(value);
                removed_values.push(value);
                if !settings.walk_greedy_prune {
                    break;
                }
            }
        }
        let removed = removed_values.len();
        if removed == 0
            && (set.cost() > best_cost + settings.walk_slack || random.unit() >= up_probability)
        {
            set.remove(w);
            continue;
        }
        if let (true, Some(margin)) = (check_registers, settings.walk_register_gate) {
            gate_checks += 1;
            let peak = guided_nodes(&mut set, &positions)
                .map(|nodes| {
                    let graph = Graph::new(&nodes, &problem.starting_values);
                    let identity: Vec<usize> = (0..nodes.len()).collect();
                    graph.peak(&identity)
                })
                .unwrap_or(usize::MAX);
            if peak > problem.registers + margin {
                gate_rejections += 1;
                for &value in removed_values.iter().rev() {
                    set.enumerate(value);
                    set.add(value);
                }
                set.remove(w);
                continue;
            }
        }
        set.commit();
        if removed == 0 {
            ups += 1;
            changes_since_check += 1;
        } else {
            accepted += 1;
            changes_since_check += 1;
            if accepted % 64 == 0 {
                let mut members = set.member_values();
                for index in (1..members.len()).rev() {
                    members.swap(index, random.below(index + 1));
                }
                for value in members {
                    if set.removable(value) && set.closure_without(value) {
                        set.remove(value);
                    }
                }
            }
        }
        walk_check_best(
            task,
            problem,
            &mut set,
            random,
            &mut best_cost,
            &mut best_nodes,
            best_length,
            best_program,
            &mut register_failures,
            &mut failed_cost,
            &positions,
        );
        // Swap time is the segment's remainder (see `MoveMix::update`); only the reward is recorded.
        mix.record(
            2,
            0.0,
            swap_before.saturating_sub(set.cost()),
            swap_best_before.saturating_sub(best_cost),
        );
    }
    if std::env::var_os("ELF_DEBUG").is_some() {
        if chains > 0 {
            eprintln!(
                "{} ejection chains: {chains_kept} of {chains} kept",
                task.id
            );
        }
        if settings.walk_adaptive {
            eprintln!(
                "{} move shares at the end: gpu {:.2} rebuild {:.2} swap {:.2}",
                task.id, mix.shares[0], mix.shares[1], mix.shares[2]
            );
        }
        eprintln!(
            "{} walk stats: proposals {proposals}, swaps {accepted}, ups {ups}, rebuilds {rebuilds} in {rebuild_seconds:.2}s, clusters {clusters_kept} of {clusters} in {cluster_seconds:.2}s, register failures {register_failures}, checks {register_checks} backtracks {register_backtracks}, final cost {}, best cost {best_cost}, closures full {} incremental {} affected {:.1} of {:.1}, quick rejections {}, gate {gate_rejections} of {gate_checks}, stranded cache {} hits {} misses {} quick",
            task.id,
            set.cost(),
            set.full_closures,
            set.incremental_closures,
            set.affected_total as f64 / set.incremental_closures.max(1) as f64,
            set.members_total as f64 / set.incremental_closures.max(1) as f64,
            set.quick_rejections,
            set.stranded_hits,
            set.stranded_misses,
            set.stranded_quick
        );
        if settings.gpu_socket.is_some() {
            eprintln!(
                "{} gpu rebuilds: {gpu_moves} of {gpu_requests} applied, {gpu_savings} saved, {gpu_seconds:.1}s",
                task.id
            );
        }
    }
    (best_nodes, iterations, set.member_values())
}

/// Adaptive time shares for the walk's move kinds: 0 GPU rebuild, 1 CPU rebuild, 2 swap. Each
/// second, every share moves toward its kind's reward per second in that second (instructions
/// taken off the current set, plus a bonus for each instruction off the best), with a floor so no
/// kind starves and the walk notices when one starts paying again.
struct MoveMix {
    shares: [f64; 3],
    weights: [f64; 3],
    seconds: [f64; 3],
    reward: [f64; 3],
    enabled: [bool; 3],
    segment: Instant,
}

const MIX_FLOOR: f64 = 0.08;
const MIX_BEST_BONUS: f64 = 20.0;

impl MoveMix {
    fn new(gpu: f64, rebuild: f64, has_gpu: bool) -> MoveMix {
        let gpu = if has_gpu { gpu } else { 0.0 };
        let shares = [gpu, rebuild, (1.0 - gpu - rebuild).max(MIX_FLOOR)];
        MoveMix {
            shares,
            weights: shares,
            seconds: [0.0; 3],
            reward: [0.0; 3],
            enabled: [has_gpu, rebuild > 0.0, true],
            segment: Instant::now(),
        }
    }

    /// Whether move kind `kind` is behind its share of this segment's time.
    fn due(&self, kind: usize) -> bool {
        self.enabled[kind]
            && self.seconds[kind] < self.shares[kind] * self.segment.elapsed().as_secs_f64()
    }

    fn record(&mut self, kind: usize, seconds: f64, cost_drop: usize, best_drop: usize) {
        self.seconds[kind] += seconds;
        self.reward[kind] += cost_drop as f64 + MIX_BEST_BONUS * best_drop as f64;
    }

    fn update(&mut self) {
        let elapsed = self.segment.elapsed().as_secs_f64();
        if elapsed < 1.0 {
            return;
        }
        // Swaps are what is left over; their time is the rest of the segment.
        self.seconds[2] = (elapsed - self.seconds[0] - self.seconds[1]).max(1e-3);
        let mut rates = [0.0; 3];
        for kind in 0..3 {
            if self.enabled[kind] {
                rates[kind] = self.reward[kind] / self.seconds[kind].max(1e-3);
            }
        }
        let total: f64 = rates.iter().sum();
        if total > 0.0 {
            for kind in 0..3 {
                self.weights[kind] = 0.8 * self.weights[kind] + 0.2 * rates[kind] / total;
            }
        }
        let active = self.enabled.iter().filter(|&&enabled| enabled).count() as f64;
        let weight_total: f64 = (0..3)
            .filter(|&kind| self.enabled[kind])
            .map(|kind| self.weights[kind])
            .sum();
        for kind in 0..3 {
            self.shares[kind] = if self.enabled[kind] {
                MIX_FLOOR + (1.0 - active * MIX_FLOOR) * self.weights[kind] / weight_total.max(1e-9)
            } else {
                0.0
            };
        }
        self.seconds = [0.0; 3];
        self.reward = [0.0; 3];
        self.segment = Instant::now();
    }
}

/// Ejection chain (variable-depth search, as in Lin-Kernighan): up to `depth` swaps, each adding a
/// value that shares a triple with the one added before it and dropping every value that has
/// become removable (possibly none: the chain may go uphill). Kept as soon as the set is shorter than at the
/// start; otherwise every step is undone. Returns whether the set changed.
fn ejection_chain(
    set: &mut TripleSet,
    random: &mut Random,
    depth: usize,
    partners: &mut Vec<Value>,
    removal: &mut Vec<Value>,
) -> bool {
    let start = set.cost();
    // (value, added): undone in reverse.
    let mut steps: Vec<(Value, bool)> = Vec::new();
    let mut previous: Option<Value> = None;
    for _ in 0..depth {
        let count = set.candidate_count();
        if count == 0 {
            break;
        }
        let mut added = None;
        for _ in 0..32 {
            let w = set.candidate(random.below(count));
            if w == 1 || set.contains(w) {
                continue;
            }
            set.enumerate(w);
            if set.relations.len() < 2 || !set.relations_derive() {
                continue;
            }
            set.relation_partners(partners);
            if previous.is_some_and(|value| !partners.contains(&value)) {
                continue;
            }
            added = Some(w);
            break;
        }
        let Some(w) = added else {
            break;
        };
        set.add(w);
        steps.push((w, true));
        removal.clear();
        for &partner in partners.iter() {
            set.neighbors(partner, removal);
        }
        removal.retain(|&value| value != w && Some(value) != previous);
        removal.sort_unstable();
        removal.dedup();
        for index in (1..removal.len()).rev() {
            removal.swap(index, random.below(index + 1));
        }
        for &value in removal.iter() {
            if set.contains(value) && set.closure_without(value) {
                set.remove(value);
                steps.push((value, false));
            }
        }
        if set.cost() < start {
            return true;
        }
        previous = Some(w);
    }
    for &(value, added) in steps.iter().rev() {
        if added {
            set.remove(value);
        } else {
            set.enumerate(value);
            set.add(value);
        }
    }
    false
}

/// One GPU lateral-rebuild move: pick a value X whose exclusive support is large, ask the service
/// for `X = A op B` from the values that stay (X's support and everything computed from X
/// excluded), add the new values and prune what is no longer needed. Kept when the set does not
/// grow, or grows within the walk's slack with probability `up_probability`; otherwise undone.
#[allow(clippy::too_many_arguments)]
fn gpu_rebuild_move(
    set: &mut TripleSet,
    problem: &Problem,
    settings: &Settings,
    socket: &str,
    positions: &FxHashMap<Value, f64>,
    random: &mut Random,
    best_cost: usize,
    up_probability: f64,
    load: &dyn Fn(&[Value]) -> TripleSet,
) -> bool {
    let Some(nodes) = guided_nodes(set, positions) else {
        return false;
    };
    let definitions: FxHashMap<Value, (Value, Value)> = nodes
        .iter()
        .map(|&(value, definition)| (value, (definition.left, definition.right)))
        .collect();
    let mut readers: FxHashMap<Value, Vec<Value>> = FxHashMap::default();
    for (&value, &(left, right)) in &definitions {
        readers.entry(left).or_default().push(value);
        readers.entry(right).or_default().push(value);
    }
    let support_of = |x: Value| -> FxHashSet<Value> {
        let mut support: FxHashSet<Value> = [x].into_iter().collect();
        let mut stack = vec![x];
        while let Some(value) = stack.pop() {
            let (left, right) = definitions[&value];
            for operand in [left, right] {
                if support.contains(&operand)
                    || problem.start_set.contains(&operand)
                    || problem.target_set.contains(&operand)
                    || !definitions.contains_key(&operand)
                {
                    continue;
                }
                if readers[&operand]
                    .iter()
                    .all(|reader| support.contains(reader))
                {
                    support.insert(operand);
                    stack.push(operand);
                }
            }
        }
        support
    };
    // A few random tries for a value with enough support.
    let mut chosen = None;
    for _ in 0..16 {
        let (x, _) = nodes[random.below(nodes.len())];
        let support = support_of(x);
        if support.len() >= settings.gpu_min_support {
            chosen = Some((x, support));
            break;
        }
    }
    let Some((x, support)) = chosen else {
        return false;
    };
    let mut downstream: FxHashSet<Value> = FxHashSet::default();
    let mut stack = vec![x];
    while let Some(value) = stack.pop() {
        for &reader in readers.get(&value).map(Vec::as_slice).unwrap_or(&[]) {
            if downstream.insert(reader) {
                stack.push(reader);
            }
        }
    }
    let available: Vec<Value> = problem
        .starting_values
        .iter()
        .copied()
        .chain(nodes.iter().map(|&(value, _)| value))
        .filter(|value| !support.contains(value) && !downstream.contains(value))
        .collect();
    let Some((_, added)) = gpu::rebuild(
        socket,
        &available,
        x,
        support.len(),
        problem.value_limit,
        random.next_u64(),
    ) else {
        return false;
    };
    let before = set.cost();
    let snapshot = set.member_values();
    for &value in &added {
        if !set.contains(value) {
            set.enumerate(value);
            set.add(value);
        }
    }
    let mut members = set.member_values();
    for index in (1..members.len()).rev() {
        members.swap(index, random.below(index + 1));
    }
    // X's old support first, then anything else the new values made redundant.
    members.sort_by_key(|value| !support.contains(value) || *value == x);
    for value in members {
        if set.contains(value) && set.removable(value) && set.closure_without(value) {
            set.remove(value);
        }
    }
    let cost = set.cost();
    if cost <= before || (cost < best_cost + settings.walk_slack && random.unit() < up_probability)
    {
        return true;
    }
    *set = load(&snapshot);
    false
}

/// Record the set if it is shorter than the best so far and fits the registers.
#[allow(clippy::too_many_arguments)]
fn walk_check_best(
    task: &Task,
    problem: &Problem,
    set: &mut TripleSet,
    random: &mut Random,
    best_cost: &mut usize,
    best_nodes: &mut Vec<(Value, Definition)>,
    best_length: &mut usize,
    best_program: &mut Option<Vec<Instruction>>,
    register_failures: &mut u64,
    failed_cost: &mut usize,
    positions: &FxHashMap<Value, f64>,
) {
    pool_values(task, set, *best_cost);
    if set.cost() >= *best_cost || set.cost() >= *failed_cost {
        return;
    }
    let Some(nodes) = guided_nodes(set, positions) else {
        return;
    };
    if nodes.len() < *best_length {
        let Some(program) =
            emit(task, problem, &nodes, random).filter(|program| program.len() < *best_length)
        else {
            *register_failures += 1;
            *failed_cost = set.cost();
            if *register_failures <= 3 && std::env::var_os("ELF_DEBUG").is_some() {
                let graph = Graph::new(&nodes, &problem.starting_values);
                let (_, peak) = graph.best_order(random, 200, 50_000, problem.registers);
                eprintln!(
                    "{} walk: cost {} does not fit, peak {peak}",
                    task.id,
                    nodes.len()
                );
            }
            return;
        };
        *best_length = program.len();
        *best_program = Some(program);
    }
    *best_cost = set.cost();
    *best_nodes = nodes;
}

/// A [`TripleSet`] holding `values` (each derivable from the starting values and earlier ones).
fn load_triples(problem: &Problem, values: &[Value]) -> TripleSet {
    let mut set = TripleSet::new(
        &problem.starting_values,
        &problem.targets,
        problem.value_limit,
    );
    for &value in values {
        if !set.contains(value) {
            set.enumerate(value);
            set.add(value);
        }
    }
    set.mark_targets(&problem.targets);
    set
}

/// Guide values the relink tries per step (sampled when more are addable).
const RELINK_CANDIDATES: usize = 8;
/// Shortest sets on the relink paths tried as the start of the last walk, until one fits.
const RELINK_START_TRIES: usize = 12;

/// One relinking path from the set `initial` toward `guide` (Glover's path relinking): each step
/// adds the guide value, of a sample of those derivable now, after which the most non-guide
/// members can go, then drops the non-guide members it makes unnecessary. Guide members are never
/// dropped, so the path ends at the guide set. Calls `visit` with every set on the path except
/// the last, its step number and the random stream; returns the number of steps.
fn relink_path(
    problem: &Problem,
    initial: &[Value],
    guide: &[Value],
    random: &mut Random,
    mut visit: impl FnMut(&mut TripleSet, usize, &mut Random),
) -> usize {
    let mut set = load_triples(problem, initial);
    let in_guide: FxHashSet<Value> = guide.iter().copied().collect();
    let mut addable: Vec<Value> = Vec::new();
    let mut neighbors: Vec<Value> = Vec::new();
    let mut steps = 0;
    loop {
        addable.clear();
        for &value in guide {
            if set.contains(value) {
                continue;
            }
            set.enumerate(value);
            if set.relations_derive() {
                addable.push(value);
            }
        }
        if addable.is_empty() {
            break;
        }
        for index in (1..addable.len()).rev() {
            addable.swap(index, random.below(index + 1));
        }
        addable.truncate(RELINK_CANDIDATES);
        // Score: non-guide members that could each go once the value is in.
        let mut chosen = (addable[0], 0usize);
        if addable.len() > 1 {
            chosen.1 = usize::MAX;
            for &value in &addable {
                set.enumerate(value);
                set.add_tentative(value);
                neighbors.clear();
                set.neighbors(value, &mut neighbors);
                neighbors.sort_unstable();
                neighbors.dedup();
                let mut removable = 0;
                for &neighbor in &neighbors {
                    if !in_guide.contains(&neighbor) && set.closure_without(neighbor) {
                        removable += 1;
                    }
                }
                set.remove(value);
                if chosen.1 == usize::MAX || removable > chosen.1 {
                    chosen = (value, removable);
                }
            }
        }
        let value = chosen.0;
        set.enumerate(value);
        set.add(value);
        // Every non-guide member, not only the new value's triple partners: a member may only
        // feed a value the new one now derives another way.
        neighbors = set.member_values();
        neighbors.retain(|member| !in_guide.contains(member) && set.removable(*member));
        for index in (1..neighbors.len()).rev() {
            neighbors.swap(index, random.below(index + 1));
        }
        for &member in &neighbors {
            if set.closure_without(member) {
                set.remove(member);
            }
        }
        steps += 1;
        if guide.iter().all(|&value| set.contains(value)) {
            break;
        }
        visit(&mut set, steps, random);
    }
    steps
}

/// Path relinking over walk end states (R32). `relink_walks` short walks from the input give an
/// elite pool of final sets (plus the input set). Every ordered pair is relinked with
/// [`relink_path`]; a set on a path shorter than the best program is fitted and kept if it fits.
/// The last walk starts from the shortest set on any path that fits the registers, preferring
/// sets far from both ends; with `relink_paths` false it starts from the shortest elite set.
#[allow(clippy::too_many_arguments)]
fn relink_search(
    task: &Task,
    problem: &Problem,
    settings: &Settings,
    walk_seed: &[(Value, Definition)],
    reference_order: Option<&[Value]>,
    seconds: f64,
    random: &mut Random,
    best_length: &mut usize,
    best_program: &mut Option<Vec<Instruction>>,
) -> (Vec<(Value, Definition)>, u64) {
    let debug = std::env::var_os("ELF_DEBUG").is_some();
    let started = Instant::now();
    let walks = settings.relink_walks;
    let segment = seconds * settings.relink_share / walks as f64;
    let mut elites: Vec<Vec<Value>> = vec![walk_seed.iter().map(|&(value, _)| value).collect()];
    let mut best_nodes = walk_seed.to_vec();
    let mut iterations = 0;
    for _ in 0..walks {
        let (nodes, walk_iterations, final_values) = triple_walk(
            task,
            problem,
            settings,
            walk_seed,
            reference_order,
            segment,
            random,
            best_length,
            best_program,
        );
        iterations += walk_iterations;
        if nodes.len() < best_nodes.len() {
            best_nodes = nodes;
        }
        elites.push(final_values);
    }
    let positions: FxHashMap<Value, f64> = match reference_order {
        Some(values) => {
            let mut positions = FxHashMap::default();
            for (step, &value) in values.iter().enumerate() {
                positions.entry(value).or_insert(step as f64);
            }
            positions
        }
        None => {
            let graph = Graph::new(walk_seed, &problem.starting_values);
            let (order, _) = graph.best_order(random, 50, 20_000, problem.registers);
            order_positions(walk_seed, &order)
        }
    };
    // (cost, -distance from the nearer end, values) of path sets, for the last walk's start.
    let mut starts: Vec<(usize, i64, Vec<Value>)> = Vec::new();
    let mut path_sets = 0u64;
    let mut path_gains = 0usize;
    if settings.relink_paths {
        let relink_started = Instant::now();
        for initial in 0..elites.len() {
            for guide in 0..elites.len() {
                if initial == guide {
                    continue;
                }
                let floor = elites[initial].len().min(elites[guide].len());
                let mut lowest_on_path = usize::MAX;
                let mut highest_on_path = 0;
                let first = starts.len();
                let steps = relink_path(
                    problem,
                    &elites[initial],
                    &elites[guide],
                    random,
                    |set, step, random| {
                        path_sets += 1;
                        let cost = set.cost();
                        lowest_on_path = lowest_on_path.min(cost);
                        highest_on_path = highest_on_path.max(cost);
                        if cost <= floor {
                            starts.push((cost, step as i64, set.member_values()));
                        }
                        if cost < *best_length {
                            if let Some(nodes) = guided_nodes(set, &positions) {
                                if let Some(program) = emit(task, problem, &nodes, random)
                                    .filter(|program| program.len() < *best_length)
                                {
                                    path_gains += *best_length - program.len();
                                    *best_length = program.len();
                                    *best_program = Some(program);
                                    best_nodes = nodes;
                                }
                            }
                        }
                    },
                );
                if debug {
                    eprintln!(
                        "{} path {initial}->{guide}: ends {} {}, {steps} steps, interior {}..{}",
                        task.id,
                        elites[initial].len(),
                        elites[guide].len(),
                        lowest_on_path,
                        highest_on_path
                    );
                }
                for start in &mut starts[first..] {
                    start.1 = -(start.1.min(steps as i64 - start.1));
                }
            }
        }
        if debug {
            eprintln!(
                "{} relink: {} elites (costs {:?}), {path_sets} path sets, {} at or below an end, {path_gains} saved on paths, {:.2}s",
                task.id,
                elites.len(),
                elites.iter().map(Vec::len).collect::<Vec<_>>(),
                starts.len(),
                relink_started.elapsed().as_secs_f64()
            );
        }
    }
    starts.sort_by_key(|start| (start.0, start.1));
    let mut start_nodes: Option<Vec<(Value, Definition)>> = None;
    for (cost, _, values) in starts.iter().take(RELINK_START_TRIES) {
        let mut set = load_triples(problem, values);
        if let Some(nodes) = guided_nodes(&mut set, &positions) {
            if emit(task, problem, &nodes, random).is_some() {
                if debug {
                    eprintln!(
                        "{} relink: last walk from a path set of cost {cost}",
                        task.id
                    );
                }
                start_nodes = Some(nodes);
                break;
            }
        }
    }
    let start_nodes = start_nodes.unwrap_or_else(|| {
        // Shortest elite final set that fits, else the best set found.
        let mut ordered: Vec<&Vec<Value>> = elites.iter().skip(1).collect();
        ordered.sort_by_key(|values| values.len());
        ordered
            .into_iter()
            .find_map(|values| {
                let mut set = load_triples(problem, values);
                guided_nodes(&mut set, &positions)
                    .filter(|nodes| emit(task, problem, nodes, random).is_some())
            })
            .unwrap_or_else(|| best_nodes.clone())
    });
    let remaining = (seconds - started.elapsed().as_secs_f64()).max(0.0);
    let (nodes, walk_iterations, _) = triple_walk(
        task,
        problem,
        settings,
        &start_nodes,
        None,
        remaining,
        random,
        best_length,
        best_program,
    );
    iterations += walk_iterations;
    if nodes.len() < best_nodes.len() {
        best_nodes = nodes;
    }
    (best_nodes, iterations)
}

/// Computed value -> number of targets whose derivation reads it (a target counts itself).
fn target_reach(problem: &Problem, nodes: &[(Value, Definition)]) -> FxHashMap<Value, usize> {
    let definitions: FxHashMap<Value, Definition> = nodes.iter().copied().collect();
    let mut reach: FxHashMap<Value, usize> = FxHashMap::default();
    let mut seen: FxHashSet<Value> = FxHashSet::default();
    for &target in &problem.targets {
        if !definitions.contains_key(&target) {
            continue;
        }
        seen.clear();
        let mut stack = vec![target];
        while let Some(value) = stack.pop() {
            let Some(definition) = definitions.get(&value) else {
                continue;
            };
            if !seen.insert(value) {
                continue;
            }
            *reach.entry(value).or_insert(0) += 1;
            stack.push(definition.left);
            stack.push(definition.right);
        }
    }
    reach
}

/// The program's own nodes: each computed value with the instruction that first computes it, dead
/// values pruned.
fn program_nodes(
    task: &Task,
    problem: &Problem,
    program: &[Instruction],
) -> Option<Vec<(Value, Definition)>> {
    let mut registers: Vec<Option<Value>> = vec![None; task.registers];
    for (index, &value) in task.starting_values.iter().enumerate() {
        registers[index] = Some(value);
    }
    let mut seen: FxHashSet<Value> = problem.starting_values.iter().copied().collect();
    let mut nodes = Vec::with_capacity(program.len());
    for (symbol, left, right, destination) in program {
        let operator = Operator::from_symbol(symbol)?;
        let (a, b) = ((*registers.get(*left)?)?, (*registers.get(*right)?)?);
        let value = apply(operator, a, b, task.value_limit)?;
        registers[*destination] = Some(value);
        if seen.insert(value) {
            nodes.push((value, Definition::new(operator, a, b)));
        }
    }
    Some(prune_dead(problem, &nodes))
}

/// Rebuild every target from the `core` nodes (kept with their own definitions where their
/// operands survive, re-derived otherwise) and the starting values; dead values pruned.
fn rebuild_from_core(
    problem: &Problem,
    settings: &Settings,
    core: &[(Value, Definition)],
    random: &mut Random,
) -> Vec<(Value, Definition)> {
    let mut targets = problem.targets.clone();
    for index in (1..targets.len()).rev() {
        targets.swap(index, random.below(index + 1));
    }
    let mut pool = ClosurePool::new(&problem.starting_values, problem.value_limit);
    let mut orphans: Vec<Value> = Vec::new();
    for &(value, definition) in core {
        if pool.has(definition.left) && pool.has(definition.right) {
            pool.insert_node(value, definition);
        } else {
            orphans.push(value);
        }
    }
    pool.derive_all(&orphans);
    pool.build_table();
    let mut repairer = Repairer::new(&mut pool, &settings.repair, random);
    for &target in &targets {
        repairer.build(target);
    }
    prune_dead(problem, &pool.nodes)
}

/// Nodes that at least `min_reach` targets read, in derivation order.
fn shared_core(
    problem: &Problem,
    nodes: &[(Value, Definition)],
    min_reach: usize,
) -> Vec<(Value, Definition)> {
    let reach = target_reach(problem, nodes);
    nodes
        .iter()
        .copied()
        .filter(|(value, _)| reach.get(value).is_some_and(|&count| count >= min_reach))
        .collect()
}

/// R35 core search: annealing over programs where a move edits only the shared core (drop a
/// value, add one made from two core or starting values, or both) and every target's private
/// chain is then rebuilt from the edited core. Keeps fitting programs shorter than the best.
/// Returns the shortest set found (which may not fit the registers) and the number of moves.
#[allow(clippy::too_many_arguments)]
fn core_search(
    task: &Task,
    problem: &Problem,
    settings: &Settings,
    seed_nodes: &[(Value, Definition)],
    reference_order: Option<&[Value]>,
    program: Option<&[Instruction]>,
    seconds: f64,
    random: &mut Random,
    best_length: &mut usize,
    best_program: &mut Option<Vec<Instruction>>,
) -> (Vec<Value>, u64) {
    let started = Instant::now();
    // The program's own definitions fit the registers far better than re-derived ones.
    let mut current = program
        .and_then(|program| program_nodes(task, problem, program))
        .filter(|nodes| nodes.len() <= seed_nodes.len())
        .unwrap_or_else(|| seed_nodes.to_vec());
    let mut positions: FxHashMap<Value, f64> = FxHashMap::default();
    match reference_order {
        Some(values) => {
            for (step, &value) in values.iter().enumerate() {
                positions.entry(value).or_insert(step as f64);
            }
        }
        None => {
            for (step, &(value, _)) in current.iter().enumerate() {
                positions.insert(value, step as f64);
            }
        }
    }
    let anneal = settings.walk_register_anneal;
    let mut core = shared_core(problem, &current, settings.core_min_reach);
    let start_rebuilt = rebuild_from_core(problem, settings, &core, random).len();
    let objective = |length: usize, peak: usize| {
        length as f64
            + settings.core_register_penalty * peak.saturating_sub(problem.registers) as f64
    };
    let (seed_peak, seed_order, _) =
        fit_guided(task, problem, &current, &positions, anneal, random);
    let mut current_objective = objective(current.len(), seed_peak);
    // The set with the lowest objective, in its fitted order: the walk's start.
    let mut shortest: Vec<Value> = seed_order.iter().map(|&index| current[index].0).collect();
    let mut shortest_objective = current_objective;
    let mut peaks_over = 0u64;
    let mut moves = 0u64;
    let mut accepted = 0u64;
    let mut gains = 0usize;
    let (temperature_start, temperature_end) = settings.core_temperature;
    let operators = [
        Operator::Add,
        Operator::Subtract,
        Operator::Multiply,
        Operator::Divide,
    ];
    loop {
        let elapsed = started.elapsed().as_secs_f64();
        if elapsed >= seconds {
            break;
        }
        moves += 1;
        let temperature =
            temperature_start * (temperature_end / temperature_start).powf(elapsed / seconds);
        let mut candidate = if settings.core_local {
            current.clone()
        } else {
            core.clone()
        };
        let kind = if settings.core_local {
            0.4 + 0.3 * random.unit()
        } else {
            random.unit()
        };
        if kind < 0.7 && !core.is_empty() {
            let removed = core[random.below(core.len())].0;
            candidate.retain(|&(value, _)| value != removed);
        }
        if kind >= 0.4 {
            let operands: Vec<Value> = problem
                .starting_values
                .iter()
                .copied()
                .chain(candidate.iter().map(|&(value, _)| value))
                .collect();
            for _ in 0..16 {
                let a = operands[random.below(operands.len())];
                let b = operands[random.below(operands.len())];
                let (larger, smaller) = if a >= b { (a, b) } else { (b, a) };
                let operator = operators[random.below(operators.len())];
                if let Some(value) = apply(operator, larger, smaller, problem.value_limit) {
                    if value > 1 && !operands.contains(&value) {
                        candidate.push((value, Definition::new(operator, larger, smaller)));
                        break;
                    }
                }
            }
        }
        let rebuilt = rebuild_from_core(problem, settings, &candidate, random);
        let threshold = current_objective - temperature * random.unit().max(1e-300).ln();
        if rebuilt.len() as f64 > threshold {
            continue;
        }
        let (peak, order, program) =
            fit_guided(task, problem, &rebuilt, &positions, anneal, random);
        if program.is_none() && rebuilt.len() < *best_length {
            let ordered: Vec<(Value, Definition)> =
                order.iter().map(|&index| rebuilt[index]).collect();
            record_near_miss(task, &ordered, peak, problem.registers);
        }
        let candidate_objective = objective(rebuilt.len(), peak);
        if candidate_objective > threshold {
            continue;
        }
        if peak > problem.registers {
            peaks_over += 1;
        }
        accepted += 1;
        current_objective = candidate_objective;
        positions = order
            .iter()
            .enumerate()
            .map(|(step, &index)| (rebuilt[index].0, step as f64))
            .collect();
        if candidate_objective < shortest_objective {
            shortest = order.iter().map(|&index| rebuilt[index].0).collect();
            shortest_objective = candidate_objective;
        }
        if let Some(program) = program.filter(|program| program.len() < *best_length) {
            gains += *best_length - program.len();
            *best_length = program.len();
            *best_program = Some(program);
        }
        core = shared_core(problem, &rebuilt, settings.core_min_reach);
        current = rebuilt;
    }
    if std::env::var_os("ELF_DEBUG").is_some() {
        eprintln!(
            "{} core search: start {} (core {}, first rebuild {start_rebuilt}), {moves} moves, {accepted} accepted ({peaks_over} over the registers), best objective {shortest_objective:.1} at {}, final {} (core {}), {gains} saved",
            task.id,
            seed_nodes.len(),
            shared_core(problem, seed_nodes, settings.core_min_reach).len(),
            shortest.len(),
            current.len(),
            core.len()
        );
    }
    (shortest, moves)
}

/// R35 diagnostic: peak registers of a fitting input program's own order against orders the
/// scheduler finds from scratch (quick and thorough effort).
pub fn schedule_report(task: &Task, seed: u64) -> Option<(usize, usize, usize, usize)> {
    let problem = Problem::new(task);
    let mut random = Random::new(seed ^ fxhash_str(&task.id));
    let values = replay(task, task.program.as_ref()?).ok()?;
    let settings = Settings::default();
    let nodes = construct_from(&problem, &settings, &values, &mut random);
    let positions: FxHashMap<Value, usize> = values
        .iter()
        .enumerate()
        .map(|(step, &value)| (value, step))
        .collect();
    let mut own: Vec<usize> = (0..nodes.len()).collect();
    own.sort_by_key(|&index| {
        positions
            .get(&nodes[index].0)
            .copied()
            .unwrap_or(usize::MAX)
    });
    let graph = Graph::new(&nodes, &problem.starting_values);
    let own_peak = graph.peak(&own);
    let (_, quick) = graph.best_order(&mut random, 3, 1_000, problem.registers);
    let (_, thorough) = graph.best_order(&mut random, 200, 50_000, problem.registers);
    Some((nodes.len(), own_peak, quick, thorough))
}

/// An order of `nodes` that keeps values with a known position in that order and puts every other
/// value just before its first reader, so a target's private chain is computed right before it and
/// lives briefly. A topological sort by those keys.
fn guided_order(nodes: &[(Value, Definition)], positions: &FxHashMap<Value, f64>) -> Vec<usize> {
    let index_of: FxHashMap<Value, usize> = nodes
        .iter()
        .enumerate()
        .map(|(index, &(value, _))| (value, index))
        .collect();
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    let mut waiting = vec![0usize; nodes.len()];
    for (index, &(_, definition)) in nodes.iter().enumerate() {
        let mut operands = vec![definition.left];
        if definition.right != definition.left {
            operands.push(definition.right);
        }
        for operand in operands {
            if let Some(&operand_index) = index_of.get(&operand) {
                readers[operand_index].push(index);
                waiting[index] += 1;
            }
        }
    }
    // Nodes come in dependency order, so readers are keyed before the values they read.
    let mut key = vec![0.0f64; nodes.len()];
    for index in (0..nodes.len()).rev() {
        key[index] = match positions.get(&nodes[index].0) {
            Some(&position) => position,
            None => {
                readers[index]
                    .iter()
                    .map(|&reader| key[reader])
                    .fold(f64::INFINITY, f64::min)
                    .min(1e9)
                    - 1e-3
            }
        };
    }
    let mut ready: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>> = (0..nodes.len())
        .filter(|&index| waiting[index] == 0)
        .map(|index| std::cmp::Reverse((ordered_key(key[index]), index)))
        .collect();
    let mut order = Vec::with_capacity(nodes.len());
    while let Some(std::cmp::Reverse((_, index))) = ready.pop() {
        order.push(index);
        for &reader in &readers[index] {
            waiting[reader] -= 1;
            if waiting[reader] == 0 {
                ready.push(std::cmp::Reverse((ordered_key(key[reader]), reader)));
            }
        }
    }
    order
}

/// A float as a u64 that sorts the same way (for heap keys).
fn ordered_key(value: f64) -> u64 {
    let bits = value.to_bits();
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | (1 << 63)
    }
}

/// Fit `nodes` into the registers starting from [`guided_order`], annealing the order only when it
/// is over. Returns the peak, the order (node indices) and the program when it fits.
fn fit_guided(
    task: &Task,
    problem: &Problem,
    nodes: &[(Value, Definition)],
    positions: &FxHashMap<Value, f64>,
    anneal: usize,
    random: &mut Random,
) -> (usize, Vec<usize>, Option<Vec<Instruction>>) {
    let graph = Graph::new(nodes, &problem.starting_values);
    let mut order = guided_order(nodes, positions);
    let mut peak = graph.peak(&order);
    if peak > problem.registers {
        (order, peak) = graph.anneal_order(order, anneal, problem.registers, random);
    }
    let program = (peak <= problem.registers)
        .then(|| graph.emit(&order, problem.registers))
        .flatten()
        .filter(|program| replay(task, program).is_ok());
    (peak, order, program)
}

/// Result of [`core_rebuild`].
pub struct CoreReport {
    pub length: usize,
    pub core: usize,
    pub rebuilt: usize,
    pub program: Option<Vec<Instruction>>,
}

/// R35 diagnostic: keep only the program's shared core (values at least `min_reach` targets read),
/// drop every private chain and rebuild all targets from the core with the repair, over `orders`
/// random target orders. Reports the shortest rebuilt set and its program if it fits.
pub fn core_rebuild(
    task: &Task,
    settings: &Settings,
    min_reach: usize,
    orders: usize,
    seed: u64,
) -> Option<CoreReport> {
    let problem = Problem::new(task);
    let mut random = Random::new(seed ^ fxhash_str(&task.id));
    let nodes = program_nodes(task, &problem, task.program.as_ref()?)?;
    let core = shared_core(&problem, &nodes, min_reach);
    let mut best: Option<Vec<(Value, Definition)>> = None;
    for _ in 0..orders.max(1) {
        let rebuilt = rebuild_from_core(&problem, settings, &core, &mut random);
        if best
            .as_ref()
            .is_none_or(|nodes| rebuilt.len() < nodes.len())
        {
            best = Some(rebuilt);
        }
    }
    let best = best?;
    let program = emit(task, &problem, &best, &mut random);
    Some(CoreReport {
        length: nodes.len(),
        core: core.len(),
        rebuilt: best.len(),
        program,
    })
}

pub struct Outcome {
    pub program: Option<Vec<Instruction>>,
    pub start_length: Option<usize>,
    pub iterations: u64,
    pub final_program: Option<Vec<Instruction>>,
}

/// Improve `task`'s program for `seconds`; returns the best valid program found if it beats the input.
pub fn improve(task: &Task, settings: &Settings, seconds: f64, seed: u64) -> Outcome {
    let mut problem = Problem::new(task);
    problem.rematerialize = settings.rematerialize;
    let mut random = Random::new(seed ^ fxhash_str(&task.id));
    let debug = std::env::var_os("ELF_DEBUG").is_some();
    let replayed = task
        .program
        .as_ref()
        .and_then(|program| replay(task, program).ok());
    let start_length = replayed.as_ref().map(Vec::len);

    let mut seeds: Vec<(String, Vec<(Value, Definition)>)> = Vec::new();
    if let Some(values) = &replayed {
        seeds.push((
            "input".into(),
            construct_from(&problem, settings, values, &mut random),
        ));
    }
    if let Some(program) = &task.seed_program {
        let width = program
            .iter()
            .map(|&(_, left, right, destination)| left.max(right).max(destination) + 1)
            .max()
            .unwrap_or(0)
            .max(task.registers);
        if let Ok(values) = replay_with_registers(task, program, width) {
            seeds.push((
                "seed program".into(),
                construct_from(&problem, settings, &values, &mut random),
            ));
        }
    }
    let build_seeds = replayed.is_none() || settings.seeds_with_input;
    if build_seeds {
        seeds.push((
            "scratch".into(),
            construct_from(&problem, settings, &[], &mut random),
        ));
        for window in [1, 2, 4] {
            let nodes = construct_windowed(&problem, settings, window, &mut random);
            seeds.push((format!("window {window}"), nodes));
        }
    }
    for beam in settings.beams.iter().filter(|_| build_seeds) {
        let nodes = beam::construct(
            &problem.starting_values,
            &problem.targets,
            problem.value_limit,
            beam,
        );
        seeds.push((
            format!("beam width {} alpha {}", beam.width, beam.alpha),
            prune_dead(&problem, &nodes),
        ));
    }
    let input_nodes: Option<Vec<(Value, Definition)>> = seeds
        .iter()
        .find(|(label, _)| label == "input")
        .map(|(_, nodes)| nodes.clone());
    let mut best_seed: Option<(Vec<(Value, Definition)>, usize, f64)> = None;
    for (label, nodes) in seeds {
        if settings.walk_from_seed && label == "input" {
            continue;
        }
        let (peak, objective) = evaluate(&problem, settings, &nodes, &mut random);
        if debug {
            eprintln!(
                "{} seed {label}: {} nodes, peak {peak}",
                task.id,
                nodes.len()
            );
        }
        if best_seed
            .as_ref()
            .is_none_or(|(_, _, best)| objective < *best)
        {
            best_seed = Some((nodes, peak, objective));
        }
    }
    let (seed_nodes, mut current_peak, mut current_objective) =
        best_seed.expect("at least one seed");

    let mut best_length = start_length.unwrap_or(usize::MAX);
    let mut best_program: Option<Vec<Instruction>> = None;
    if current_peak <= problem.registers + problem.rematerialize && seed_nodes.len() < best_length {
        if let Some(program) = emit(task, &problem, &seed_nodes, &mut random)
            .filter(|program| program.len() < best_length)
        {
            best_length = program.len();
            best_program = Some(program);
        }
    }
    let mut seed_nodes = seed_nodes;
    let mut walk_iterations = 0;
    let mut final_program = None;
    if settings.triple_walk_share > 0.0 {
        // The input program is known to fit the registers; prefer it unless a seed is shorter.
        let (walk_seed, reference_order) = match &input_nodes {
            Some(nodes) if nodes.len() <= seed_nodes.len() && !settings.walk_from_seed => {
                (nodes.clone(), replayed.as_deref())
            }
            _ => (seed_nodes.clone(), None),
        };
        let mut walk_seconds = seconds * settings.triple_walk_share * (1.0 - settings.window_share);
        let eligible = settings.core_share > 0.0 && walk_seed.len() >= settings.core_min_length;
        let round_values: Vec<Value>;
        let round_program: Option<Vec<Instruction>>;
        let (walk_seed, reference_order) = if eligible && settings.core_rounds > 1 {
            let rounds = settings.core_rounds;
            let round_seconds = walk_seconds / rounds as f64;
            for _ in 1..rounds {
                let program = best_program.clone().or_else(|| task.program.clone());
                let Some(program) = program else { break };
                let Ok(values) = replay(task, &program) else {
                    break;
                };
                let nodes = construct_from(&problem, settings, &values, &mut random);
                let (shortest, moves) = core_search(
                    task,
                    &problem,
                    settings,
                    &nodes,
                    Some(&values),
                    Some(&program),
                    round_seconds * settings.core_share,
                    &mut random,
                    &mut best_length,
                    &mut best_program,
                );
                walk_iterations += moves;
                let (start, order): (Vec<(Value, Definition)>, Vec<Value>) =
                    if shortest.len() < nodes.len() {
                        let mut set = load_triples(&problem, &shortest);
                        let positions: FxHashMap<Value, f64> = shortest
                            .iter()
                            .enumerate()
                            .map(|(step, &value)| (value, step as f64))
                            .collect();
                        match guided_nodes(&mut set, &positions) {
                            Some(start) => (start, shortest),
                            None => (nodes, values),
                        }
                    } else {
                        (nodes, values)
                    };
                let (_, iterations, _) = triple_walk(
                    task,
                    &problem,
                    settings,
                    &start,
                    Some(&order),
                    round_seconds * (1.0 - settings.core_share),
                    &mut random,
                    &mut best_length,
                    &mut best_program,
                );
                walk_iterations += iterations;
            }
            walk_seconds = round_seconds;
            round_program = best_program.clone().or_else(|| task.program.clone());
            match round_program.as_ref().and_then(|program| replay(task, program).ok()) {
                Some(values) => {
                    let nodes = construct_from(&problem, settings, &values, &mut random);
                    round_values = values;
                    (nodes, Some(round_values.as_slice()))
                }
                None => (walk_seed, reference_order),
            }
        } else {
            round_program = None;
            (walk_seed, reference_order)
        };
        let core_order: Vec<Value>;
        let (walk_seed, reference_order) =
            if eligible {
                let core_seconds = walk_seconds * settings.core_share;
                walk_seconds -= core_seconds;
                let (shortest, moves) = core_search(
                    task,
                    &problem,
                    settings,
                    &walk_seed,
                    reference_order,
                    round_program.as_deref().or(task.program.as_deref()),
                    core_seconds,
                    &mut random,
                    &mut best_length,
                    &mut best_program,
                );
                walk_iterations += moves;
                // The walk polishes the core search's shortest set, even one that does not fit the
                // registers yet: it only keeps programs that fit.
                if shortest.len() < walk_seed.len() {
                    core_order = shortest;
                    let mut set = load_triples(&problem, &core_order);
                    let positions: FxHashMap<Value, f64> = core_order
                        .iter()
                        .enumerate()
                        .map(|(step, &value)| (value, step as f64))
                        .collect();
                    match guided_nodes(&mut set, &positions) {
                        Some(nodes) => (nodes, Some(core_order.as_slice())),
                        None => (walk_seed, reference_order),
                    }
                } else {
                    (walk_seed, reference_order)
                }
            } else {
                (walk_seed, reference_order)
            };
        let (nodes, iterations) = if settings.relink_walks > 0 {
            relink_search(
                task,
                &problem,
                settings,
                &walk_seed,
                reference_order,
                walk_seconds,
                &mut random,
                &mut best_length,
                &mut best_program,
            )
        } else {
            let (nodes, iterations, _) = triple_walk(
                task,
                &problem,
                settings,
                &walk_seed,
                reference_order,
                walk_seconds,
                &mut random,
                &mut best_length,
                &mut best_program,
            );
            (nodes, iterations)
        };
        walk_iterations += iterations;
        if debug {
            eprintln!(
                "{} walk: {iterations} iterations, best {best_length}",
                task.id
            );
        }
        seed_nodes = nodes;
        (current_peak, current_objective) = evaluate(&problem, settings, &seed_nodes, &mut random);
        if settings.emit_final && current_peak <= problem.registers {
            final_program = emit(task, &problem, &seed_nodes, &mut random);
        }
    }
    if settings.window_share > 0.0 {
        let current = best_program.clone().or_else(|| task.program.clone());
        if let Some(program) = current {
            let (found, stats) = window_search(
                task,
                settings,
                &program,
                seconds * settings.triple_walk_share * settings.window_share,
                &mut random,
            );
            if debug {
                eprintln!(
                    "{} windows: {} tried, {} shorter, {} accepted",
                    task.id, stats.windows, stats.shorter, stats.accepted
                );
            }
            if let Some(program) = found {
                if program.len() < best_length {
                    best_length = program.len();
                    best_program = Some(program);
                }
            }
        }
    }
    let seconds = seconds * (1.0 - settings.triple_walk_share);
    let mut state = ValueSet::new(&problem.starting_values, problem.value_limit);
    for &(value, definition) in &seed_nodes {
        state.insert(value, definition);
    }

    let started = Instant::now();
    let mut iterations = 0u64;
    let mut scheduled = 0u64;
    loop {
        let elapsed = started.elapsed().as_secs_f64();
        if elapsed >= seconds {
            break;
        }
        iterations += 1;
        let temperature = settings.temperature_start
            * (settings.temperature_end / settings.temperature_start).powf(elapsed / seconds);
        // Metropolis: accept iff objective <= current + T * ln(1 / u). Drawing u first lets
        // candidates that are already too long be rejected before they are scheduled.
        let threshold = current_objective - temperature * random.unit().max(1e-300).ln();

        state.checkpoint();
        let move_choice = random.unit();
        if move_choice < settings.swap_probability {
            swap(&problem, settings, &mut state, &mut random);
        } else if move_choice < settings.swap_probability + settings.drop_probability {
            drop_one(&problem, &mut state, &mut random);
        } else {
            ruin_and_recreate(&problem, settings, &mut state, &mut random);
        }
        if state.len() as f64 > threshold {
            state.rollback();
            continue;
        }
        if settings.register_penalty == 0.0 {
            // Registers ignored during the walk: schedule only a new best length.
            current_objective = state.len() as f64;
            if state.len() < best_length {
                scheduled += 1;
                let nodes = state.ordered_nodes();
                if let Some(program) = emit(task, &problem, &nodes, &mut random)
                    .filter(|program| program.len() < best_length)
                {
                    best_length = program.len();
                    best_program = Some(program);
                }
            }
            continue;
        }
        scheduled += 1;
        let nodes = state.ordered_nodes();
        let (peak, objective) = evaluate(&problem, settings, &nodes, &mut random);
        if objective > threshold {
            state.rollback();
            continue;
        }
        current_peak = peak;
        current_objective = objective;
        if peak <= problem.registers + problem.rematerialize && nodes.len() < best_length {
            if let Some(program) = emit(task, &problem, &nodes, &mut random)
                .filter(|program| program.len() < best_length)
            {
                best_length = program.len();
                best_program = Some(program);
            }
        }
    }
    if debug {
        let stats = crate::pool::take_stats();
        eprintln!(
            "{} repair: {} builds, one-step {} | two-step {}/{} in {:.2}s | three-step {}/{} in {:.2}s | decompose {} scans {:.2}s | beam {}",
            task.id,
            stats.builds,
            stats.one_step_hits,
            stats.two_step_hits,
            stats.two_step_calls,
            stats.two_step_seconds,
            stats.three_step_hits,
            stats.three_step_calls,
            stats.three_step_seconds,
            stats.decompose_calls,
            stats.decompose_scan_seconds,
            stats.beam_hits,
        );
        eprintln!(
            "{} end: current {} nodes, peak {current_peak}, best {best_length}, iterations {iterations} ({scheduled} scheduled)",
            task.id,
            state.len(),
        );
    }
    flush_value_pool(task, replayed.as_deref().unwrap_or(&[]));
    Outcome {
        program: best_program,
        start_length,
        iterations: iterations + walk_iterations,
        final_program,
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
            seed_program: None,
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

    #[test]
    fn relink_path_keeps_valid_sets_and_reaches_the_guide() {
        let case = task(
            vec![2, 6, 16, 24],
            vec![2563, 5744, 7894, 15588, 22583, 23368, 26760, 29435],
            1321271724,
        );
        let problem = Problem::new(&case);
        let mut sets: Vec<Vec<Value>> = Vec::new();
        for seed in [3, 4, 5, 6] {
            let program = improve(&case, &Settings::default(), 0.1, seed)
                .program
                .expect("a program");
            sets.push(replay(&case, &program).expect("valid program"));
        }
        let mut random = Random::new(7);
        let mut relinked = 0;
        for initial in 0..sets.len() {
            for guide in 0..sets.len() {
                let mut visited = 0;
                let steps = relink_path(
                    &problem,
                    &sets[initial],
                    &sets[guide],
                    &mut random,
                    |set, _, _| {
                        visited += 1;
                        let nodes = set.derivations().expect("every member derivable");
                        for target in &problem.targets {
                            assert!(nodes.iter().any(|(value, _)| value == target));
                        }
                    },
                );
                assert!(visited < steps.max(1));
                let guide_set: FxHashSet<Value> = sets[guide].iter().copied().collect();
                let initial_set: FxHashSet<Value> = sets[initial].iter().copied().collect();
                if !guide_set.is_subset(&initial_set) {
                    assert!(steps > 0);
                    relinked += 1;
                }
            }
        }
        assert!(relinked > 0, "the seeds should give different programs");
    }

    #[test]
    fn relink_search_produces_valid_programs() {
        let case = task(
            vec![2, 6, 16, 24],
            vec![2563, 5744, 7894, 15588, 22583, 23368, 26760, 29435],
            1321271724,
        );
        let start = improve(&case, &Settings::default(), 0.1, 3)
            .program
            .expect("a program");
        let with_program = Task {
            program: Some(start.clone()),
            ..task(
                case.starting_values.clone(),
                case.targets.clone(),
                case.value_limit,
            )
        };
        for relink_paths in [true, false] {
            let settings = Settings {
                relink_walks: 3,
                relink_paths,
                ..Settings::default()
            };
            let outcome = improve(&with_program, &settings, 0.3, 9);
            if let Some(program) = outcome.program {
                assert!(program.len() < start.len());
                replay(&with_program, &program).expect("valid program");
            }
        }
    }
}
