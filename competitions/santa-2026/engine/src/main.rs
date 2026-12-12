//! elf-engine: improve Santa 2026 programs by local search.
//!
//! Reads JSON lines (`id, starting_values, targets, value_limit, registers, program`) and writes a
//! JSON line `{id, program, start_length}` for every puzzle whose program got shorter.
//!
//!     elf-engine --input tasks.jsonl --output improved.jsonl --seconds 2 --seed 1

mod arithmetic;
mod beam;
mod closure;
mod gpu;
mod pool;
mod puzzle;
mod random;
mod schedule;
mod search;
mod triples;
mod value_set;
mod window;

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::panic::catch_unwind;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use puzzle::{Solution, Task};
use search::{Settings, core_rebuild, improve, schedule_report};

struct Arguments {
    input: String,
    output: String,
    seconds: f64,
    seed: u64,
    threads: usize,
    /// Per-puzzle time grows as (program length)^exponent, keeping the total budget; 0 is uniform.
    size_exponent: f64,
    settings: Settings,
    /// R35 diagnostic instead of a search: (min_reach, orders) for [`search::core_rebuild`].
    core_rebuild: Option<(usize, usize)>,
}

fn parse_arguments() -> Arguments {
    let mut arguments = Arguments {
        input: String::new(),
        output: String::new(),
        seconds: 1.0,
        seed: 1,
        threads: 0,
        size_exponent: 0.0,
        settings: Settings::default(),
        core_rebuild: None,
    };
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut index = 0;
    while index < raw.len() {
        let value = raw.get(index + 1).cloned().unwrap_or_default();
        match raw[index].as_str() {
            "--input" => arguments.input = value,
            "--output" => arguments.output = value,
            "--seconds" => arguments.seconds = value.parse().expect("--seconds"),
            "--seed" => arguments.seed = value.parse().expect("--seed"),
            "--threads" => arguments.threads = value.parse().expect("--threads"),
            "--size-exponent" => arguments.size_exponent = value.parse().expect("--size-exponent"),
            "--emit-final" => arguments.settings.emit_final = value.parse().expect("--emit-final"),
            "--near-miss" => {
                let file = File::create(&value).expect("--near-miss");
                search::NEAR_MISS
                    .set(Mutex::new(file))
                    .expect("--near-miss given once");
            }
            "--value-pool" => {
                let file = File::create(&value).expect("--value-pool");
                search::VALUE_POOL
                    .set(Mutex::new(file))
                    .expect("--value-pool given once");
            }
            "--gpu-socket" => arguments.settings.gpu_socket = Some(value),
            "--gpu-share" => arguments.settings.gpu_share = value.parse().expect("--gpu-share"),
            "--walk-from-seed" => {
                arguments.settings.walk_from_seed = value.parse().expect("--walk-from-seed")
            }
            "--all-seeds" => {
                arguments.settings.seeds_with_input = value.parse().expect("--all-seeds")
            }
            "--register-penalty" => {
                arguments.settings.register_penalty = value.parse().expect("--register-penalty")
            }
            "--three-step-budget" => {
                arguments.settings.repair.three_step_budget =
                    value.parse().expect("--three-step-budget")
            }
            "--factor-budget" => {
                arguments.settings.repair.factor_budget = value.parse().expect("--factor-budget")
            }
            "--order-anneal" => {
                arguments.settings.order_anneal_iterations = value.parse().expect("--order-anneal")
            }
            "--small-limit" => {
                arguments.settings.small_limit = value.parse().expect("--small-limit")
            }
            "--swap-probability" => {
                arguments.settings.swap_probability = value.parse().expect("--swap-probability")
            }
            "--drop-probability" => {
                arguments.settings.drop_probability = value.parse().expect("--drop-probability")
            }
            "--beam" => {
                // Comma-separated width:alpha[:leaves_with_targets:leaves_with_recent[:order]];
                // "none" disables beam seeds.
                arguments.settings.beams = if value == "none" {
                    Vec::new()
                } else {
                    value.split(',').map(parse_beam).collect()
                };
            }
            "--repair-beam" => {
                // width:alpha:probability of a pool beam before the greedy split (width 0: off).
                let fields: Vec<&str> = value.split(':').collect();
                let repair = &mut arguments.settings.repair;
                repair.beam_width = fields[0].parse().expect("--repair-beam width");
                if let Some(alpha) = fields.get(1) {
                    repair.beam_alpha = alpha.parse().expect("--repair-beam alpha");
                }
                if let Some(probability) = fields.get(2) {
                    repair.beam_probability =
                        probability.parse().expect("--repair-beam probability");
                }
            }
            "--swap-candidates" => {
                arguments.settings.swap_candidates = value.parse().expect("--swap-candidates")
            }
            "--targeted-ruin" => {
                arguments.settings.targeted_ruin_probability =
                    value.parse().expect("--targeted-ruin")
            }
            "--triple-walk" => {
                arguments.settings.triple_walk_share = value.parse().expect("--triple-walk")
            }
            "--walk-up" => {
                let (start, end) = value.split_once(':').expect("--walk-up start:end");
                arguments.settings.walk_up_start = start.parse().expect("--walk-up start");
                arguments.settings.walk_up_end = end.parse().expect("--walk-up end");
            }
            "--walk-register-patience" => {
                arguments.settings.walk_register_patience =
                    value.parse().expect("--walk-register-patience")
            }
            "--rematerialize" => {
                arguments.settings.rematerialize = value.parse().expect("--rematerialize")
            }
            "--walk-pick" => arguments.settings.walk_pick = value.parse().expect("--walk-pick"),
            "--core-rebuild" => {
                // min_reach:orders
                let fields: Vec<&str> = value.split(':').collect();
                arguments.core_rebuild = Some((
                    fields[0].parse().expect("--core-rebuild min_reach"),
                    fields
                        .get(1)
                        .map_or(20, |text| text.parse().expect("--core-rebuild orders")),
                ));
            }
            "--core-share" => arguments.settings.core_share = value.parse().expect("--core-share"),
            "--core-register-penalty" => {
                arguments.settings.core_register_penalty =
                    value.parse().expect("--core-register-penalty")
            }
            "--core-local" => arguments.settings.core_local = value.parse().expect("--core-local"),
            "--core-rounds" => {
                arguments.settings.core_rounds = value.parse().expect("--core-rounds")
            }
            "--core-min-length" => {
                arguments.settings.core_min_length = value.parse().expect("--core-min-length")
            }
            "--core-min-reach" => {
                arguments.settings.core_min_reach = value.parse().expect("--core-min-reach")
            }
            "--core-temperature" => {
                let fields: Vec<&str> = value.split(':').collect();
                arguments.settings.core_temperature = (
                    fields[0].parse().expect("--core-temperature start"),
                    fields[1].parse().expect("--core-temperature end"),
                );
            }
            "--relink-walks" => {
                arguments.settings.relink_walks = value.parse().expect("--relink-walks")
            }
            "--relink-share" => {
                arguments.settings.relink_share = value.parse().expect("--relink-share")
            }
            "--relink-paths" => {
                arguments.settings.relink_paths = value.parse().expect("--relink-paths")
            }
            "--walk-chain" => {
                // share[:depth]
                let fields: Vec<&str> = value.split(':').collect();
                arguments.settings.walk_chain_share =
                    fields[0].parse().expect("--walk-chain share");
                if let Some(depth) = fields.get(1) {
                    arguments.settings.walk_chain_depth =
                        depth.parse().expect("--walk-chain depth");
                }
            }
            "--walk-adaptive" => {
                arguments.settings.walk_adaptive =
                    value.parse().expect("--walk-adaptive true|false")
            }
            "--walk-greedy-prune" => {
                arguments.settings.walk_greedy_prune = value.parse().expect("--walk-greedy-prune")
            }
            "--walk-rebuild" => {
                arguments.settings.walk_rebuild_share = value.parse().expect("--walk-rebuild")
            }
            "--walk-cluster" => {
                let (share, size) = value.split_once(':').unwrap_or((value.as_str(), "4"));
                arguments.settings.walk_cluster_share = share.parse().expect("--walk-cluster share");
                arguments.settings.walk_cluster_size = size.parse().expect("--walk-cluster size");
            }
            "--walk-deep" => {
                arguments.settings.walk_deep_probability = value.parse().expect("--walk-deep")
            }
            "--walk-register-check" => {
                let (size, every) = value
                    .split_once(':')
                    .expect("--walk-register-check size:every");
                arguments.settings.walk_register_check_size = size.parse().expect("size");
                arguments.settings.walk_register_check_every = every.parse().expect("every");
            }
            "--walk-register-check-min" => {
                arguments.settings.walk_register_check_min =
                    value.parse().expect("--walk-register-check-min")
            }
            "--walk-register-anneal" => {
                arguments.settings.walk_register_anneal =
                    value.parse().expect("--walk-register-anneal")
            }
            "--window-exact" => {
                arguments.settings.window_exact = value.parse().expect("--window-exact true|false")
            }
            "--window-all-prefix" => {
                arguments.settings.window_all_prefix = value.parse().expect("--window-all-prefix")
            }
            "--window" => {
                // share:low:high:seconds
                let fields: Vec<&str> = value.split(':').collect();
                let settings = &mut arguments.settings;
                settings.window_share = fields[0].parse().expect("--window share");
                if fields.len() >= 3 {
                    settings.window_size = (
                        fields[1].parse().expect("--window low"),
                        fields[2].parse().expect("--window high"),
                    );
                }
                if let Some(seconds) = fields.get(3) {
                    settings.window_seconds = seconds.parse().expect("--window seconds");
                }
            }
            "--walk-register-gate" => {
                arguments.settings.walk_register_gate = if value == "off" {
                    None
                } else {
                    Some(value.parse().expect("--walk-register-gate margin or off"))
                }
            }
            "--walk-slack" => arguments.settings.walk_slack = value.parse().expect("--walk-slack"),
            "--max-removed" => {
                arguments.settings.max_removed = value.parse().expect("--max-removed")
            }
            other => panic!("unknown argument {other}"),
        }
        index += 2;
    }
    assert!(
        !arguments.input.is_empty() && !arguments.output.is_empty(),
        "--input and --output are required"
    );
    arguments
}

fn main() {
    let arguments = parse_arguments();
    if arguments.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(arguments.threads)
            .build_global()
            .expect("thread pool");
    }
    let reader = BufReader::new(File::open(&arguments.input).expect("open input"));
    let mut tasks: Vec<Task> = reader
        .lines()
        .map(|line| serde_json::from_str(&line.expect("read line")).expect("parse task"))
        .collect();
    // Long programs hold most of the gap; give them more of the same total time, and start them
    // first so the long runs do not end up alone at the tail of the pass.
    let size = |task: &Task| {
        task.program
            .as_ref()
            .map_or(4 * task.targets.len(), Vec::len)
            .max(1) as f64
    };
    let weights: Vec<f64> = tasks
        .iter()
        .map(|task| size(task).powf(arguments.size_exponent))
        .collect();
    let mean_weight = weights.iter().sum::<f64>() / weights.len().max(1) as f64;
    let mut timed: Vec<(f64, Task)> = weights
        .into_iter()
        .zip(tasks.drain(..))
        .map(|(weight, task)| (arguments.seconds * weight / mean_weight, task))
        .collect();
    timed.sort_by(|left, right| right.0.total_cmp(&left.0));
    let writer = Mutex::new(BufWriter::new(
        File::create(&arguments.output).expect("create output"),
    ));
    let settings = arguments.settings;
    if std::env::var_os("ELF_SCHEDULE_TEST").is_some() {
        timed.par_iter().with_max_len(1).for_each(|(_, task)| {
            if let Some((length, own, quick, thorough)) = schedule_report(task, arguments.seed) {
                let line = serde_json::json!({
                    "id": task.id, "length": length, "own": own, "quick": quick, "thorough": thorough
                });
                writeln!(writer.lock().expect("writer lock"), "{line}").expect("write");
            }
        });
        writer.lock().expect("writer lock").flush().expect("flush");
        return;
    }
    if let Some((min_reach, orders)) = arguments.core_rebuild {
        timed.par_iter().with_max_len(1).for_each(|(_, task)| {
            let Some(report) = core_rebuild(task, &settings, min_reach, orders, arguments.seed)
            else {
                return;
            };
            let line = serde_json::json!({
                "id": task.id,
                "length": report.length,
                "core": report.core,
                "rebuilt": report.rebuilt,
                "program": report.program,
            });
            let mut writer = writer.lock().expect("writer lock");
            writeln!(writer, "{line}").expect("write");
        });
        writer.lock().expect("writer lock").flush().expect("flush");
        return;
    }
    let done = AtomicUsize::new(0);
    let saved = AtomicUsize::new(0);
    let total = timed.len();

    timed.par_iter().with_max_len(1).for_each(|(seconds, task)| {
        // A bug on one puzzle must not lose the others' results: skip it and report.
        let Ok(outcome) =
            catch_unwind(|| improve(task, &settings, *seconds, arguments.seed))
        else {
            eprintln!("{}: engine panicked, puzzle skipped", task.id);
            done.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(program) = &outcome.final_program {
            let solution = Solution {
                id: format!("{}#final", task.id),
                start_length: outcome.start_length,
                program: program.clone(),
            };
            let line = serde_json::to_string(&solution).expect("serialize");
            let mut writer = writer.lock().expect("writer lock");
            writeln!(writer, "{line}").expect("write");
        }
        if let Some(program) = outcome.program {
            let gain = outcome
                .start_length
                .map_or(0, |length| length - program.len());
            let total_saved = saved.fetch_add(gain, Ordering::Relaxed) + gain;
            let solution = Solution {
                id: task.id.clone(),
                start_length: outcome.start_length,
                program,
            };
            let line = serde_json::to_string(&solution).expect("serialize");
            let mut writer = writer.lock().expect("writer lock");
            writeln!(writer, "{line}").expect("write");
            writer.flush().expect("flush");
            eprintln!(
                "[{finished}/{total}] {} {:?} -> {} ({} iterations, saved so far {total_saved})",
                task.id,
                outcome.start_length,
                solution.program.len(),
                outcome.iterations
            );
        } else if finished % 50 == 0 {
            eprintln!(
                "[{finished}/{total}] saved so far {}",
                saved.load(Ordering::Relaxed)
            );
        }
    });
}

fn parse_beam(text: &str) -> beam::BeamSettings {
    let fields: Vec<&str> = text.split(':').collect();
    let mut settings = beam::BeamSettings::default();
    settings.width = fields[0].parse().expect("--beam width");
    if let Some(alpha) = fields.get(1) {
        settings.alpha = alpha.parse().expect("--beam alpha");
    }
    if let Some(leaves) = fields.get(2) {
        settings.leaves_with_targets = leaves.parse().expect("--beam leaves with targets");
    }
    if let Some(leaves) = fields.get(3) {
        settings.leaves_with_recent = leaves.parse().expect("--beam leaves with recent");
    }
    if let Some(order) = fields.get(4) {
        // a: ascending, d: descending, s<seed>: shuffled.
        settings.order = match *order {
            "a" => beam::TargetOrder::Ascending,
            "d" => beam::TargetOrder::Descending,
            shuffled => beam::TargetOrder::Shuffled(
                shuffled[1..]
                    .parse()
                    .expect("--beam order: a, d or s<seed>"),
            ),
        };
    }
    settings
}
