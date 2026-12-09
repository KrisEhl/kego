//! Puzzle and program I/O (JSON lines) and exact replay.

use serde::{Deserialize, Serialize};

use crate::arithmetic::{Operator, Value, apply};

pub type Instruction = (String, usize, usize, usize);

#[derive(Debug, Deserialize)]
pub struct Task {
    pub id: String,
    pub starting_values: Vec<Value>,
    pub targets: Vec<Value>,
    pub value_limit: Value,
    pub registers: usize,
    #[serde(default)]
    pub program: Option<Vec<Instruction>>,
    /// An extra seed that need not fit the registers (e.g. a recombined value set).
    #[serde(default)]
    pub seed_program: Option<Vec<Instruction>>,
}

#[derive(Debug, Serialize)]
pub struct Solution {
    pub id: String,
    pub program: Vec<Instruction>,
    pub start_length: Option<usize>,
}

/// Values the program computes, in order; `Err` if any instruction is illegal or a target is missed.
pub fn replay(task: &Task, program: &[Instruction]) -> Result<Vec<Value>, String> {
    replay_with_registers(task, program, task.registers)
}

/// [`replay`] on a machine with `width` registers.
pub fn replay_with_registers(
    task: &Task,
    program: &[Instruction],
    width: usize,
) -> Result<Vec<Value>, String> {
    let mut registers: Vec<Option<Value>> = vec![None; width];
    for (index, &value) in task.starting_values.iter().enumerate() {
        registers[index] = Some(value);
    }
    let mut computed = Vec::with_capacity(program.len());
    for (step, (symbol, left, right, destination)) in program.iter().enumerate() {
        let operator = Operator::from_symbol(symbol).ok_or(format!("step {step}: bad operator"))?;
        if *left >= width || *right >= width || *destination >= width {
            return Err(format!("step {step}: register out of range"));
        }
        let (Some(a), Some(b)) = (registers[*left], registers[*right]) else {
            return Err(format!("step {step}: undefined register"));
        };
        let result = apply(operator, a, b, task.value_limit)
            .ok_or(format!("step {step}: illegal {a} {symbol} {b}"))?;
        registers[*destination] = Some(result);
        computed.push(result);
    }
    let produced: rustc_hash::FxHashSet<Value> = computed
        .iter()
        .chain(task.starting_values.iter())
        .copied()
        .collect();
    if task.targets.iter().any(|target| !produced.contains(target)) {
        return Err("target never produced".to_string());
    }
    Ok(computed)
}
