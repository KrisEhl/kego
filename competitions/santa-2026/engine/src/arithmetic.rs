//! Values, operators and the derivation rules of the Elf Calculator.

use rustc_hash::FxHashSet;

pub type Value = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Operator {
    Add,
    Subtract,
    Multiply,
    Divide,
}

impl Operator {
    pub fn symbol(self) -> &'static str {
        match self {
            Operator::Add => "+",
            Operator::Subtract => "-",
            Operator::Multiply => "*",
            Operator::Divide => "/",
        }
    }

    pub fn from_symbol(symbol: &str) -> Option<Operator> {
        match symbol {
            "+" => Some(Operator::Add),
            "-" => Some(Operator::Subtract),
            "*" => Some(Operator::Multiply),
            "/" => Some(Operator::Divide),
            _ => None,
        }
    }
}

/// `value = left operator right`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Definition {
    pub operator: Operator,
    pub left: Value,
    pub right: Value,
}

impl Definition {
    pub fn new(operator: Operator, left: Value, right: Value) -> Definition {
        Definition {
            operator,
            left,
            right,
        }
    }
}

/// Result of `left operator right` if it is legal and within `value_limit`.
pub fn apply(operator: Operator, left: Value, right: Value, value_limit: Value) -> Option<Value> {
    let result = match operator {
        Operator::Add => left.checked_add(right)?,
        Operator::Subtract => {
            if left <= right {
                return None;
            }
            left - right
        }
        Operator::Multiply => left.checked_mul(right)?,
        Operator::Divide => {
            if right == 0 || left % right != 0 {
                return None;
            }
            left / right
        }
    };
    (result > 0 && result <= value_limit).then_some(result)
}

/// One way to compute `value` from two members of `available` (never from `value` itself).
pub fn find_definition(
    value: Value,
    available: &FxHashSet<Value>,
    available_list: &[Value],
) -> Option<Definition> {
    for &operand in available_list {
        if operand == value {
            continue;
        }
        if operand < value {
            let other = value - operand;
            if available.contains(&other) {
                return Some(Definition::new(Operator::Add, operand, other));
            }
            if operand > 1 && value % operand == 0 {
                let other = value / operand;
                if available.contains(&other) {
                    return Some(Definition::new(Operator::Multiply, operand, other));
                }
            }
        } else {
            let other = operand - value;
            if other != value && available.contains(&other) {
                return Some(Definition::new(Operator::Subtract, operand, other));
            }
            if operand % value == 0 {
                let other = operand / value;
                if other != value && available.contains(&other) {
                    return Some(Definition::new(Operator::Divide, operand, other));
                }
            }
        }
    }
    if value == 1 {
        if let Some(&operand) = available_list.first() {
            return Some(Definition::new(Operator::Divide, operand, operand));
        }
    }
    None
}

/// Every `(helper, definition of target)` with `target = partner op helper` or `target = helper op partner`.
pub fn partner_candidates(
    target: Value,
    partner: Value,
    value_limit: Value,
    out: &mut Vec<(Value, Definition)>,
) {
    out.clear();
    if target > partner {
        out.push((
            target - partner,
            Definition::new(Operator::Add, partner, target - partner),
        ));
    }
    if let Some(sum) = target.checked_add(partner) {
        if sum <= value_limit {
            out.push((sum, Definition::new(Operator::Subtract, sum, partner)));
        }
    }
    if partner > target {
        out.push((
            partner - target,
            Definition::new(Operator::Subtract, partner, partner - target),
        ));
    }
    if partner > 1 && target % partner == 0 {
        out.push((
            target / partner,
            Definition::new(Operator::Multiply, partner, target / partner),
        ));
    }
    if let Some(product) = target.checked_mul(partner) {
        if product <= value_limit && partner > 1 {
            out.push((product, Definition::new(Operator::Divide, product, partner)));
        }
    }
    if partner > target && partner % target == 0 {
        out.push((
            partner / target,
            Definition::new(Operator::Divide, partner, partner / target),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(values: &[Value]) -> (FxHashSet<Value>, Vec<Value>) {
        (values.iter().copied().collect(), values.to_vec())
    }

    #[test]
    fn apply_follows_calculator_rules() {
        assert_eq!(apply(Operator::Subtract, 3, 3, 100), None);
        assert_eq!(apply(Operator::Divide, 7, 2, 100), None);
        assert_eq!(apply(Operator::Multiply, 10, 10, 99), None);
        assert_eq!(apply(Operator::Multiply, u64::MAX, 2, u64::MAX), None);
        assert_eq!(apply(Operator::Divide, 12, 4, 100), Some(3));
    }

    #[test]
    fn find_definition_uses_every_operator() {
        let (available, list) = set(&[3, 5, 15, 20]);
        for (value, expected) in [
            (8, Operator::Add),
            (17, Operator::Subtract),
            (60, Operator::Multiply),
            (4, Operator::Divide),
        ] {
            let definition = find_definition(value, &available, &list).expect("derivable");
            assert_eq!(
                apply(definition.operator, definition.left, definition.right, 1000),
                Some(value)
            );
            if value != 8 && value != 60 {
                assert_eq!(definition.operator, expected);
            }
        }
        assert!(find_definition(1000, &available, &list).is_none());
        let one = find_definition(1, &available, &list).expect("x / x");
        assert_eq!(apply(one.operator, one.left, one.right, 1000), Some(1));
    }

    #[test]
    fn partner_candidates_rebuild_the_target() {
        let mut out = Vec::new();
        for (target, partner) in [(100, 7), (100, 250), (100, 4), (12, 600)] {
            partner_candidates(target, partner, 10_000, &mut out);
            assert!(!out.is_empty());
            for &(helper, definition) in &out {
                assert!(definition.left == helper || definition.right == helper);
                assert!(definition.left == partner || definition.right == partner);
                assert_eq!(
                    apply(
                        definition.operator,
                        definition.left,
                        definition.right,
                        10_000
                    ),
                    Some(target)
                );
            }
        }
    }
}
