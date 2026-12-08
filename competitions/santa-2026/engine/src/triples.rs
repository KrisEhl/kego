//! A value set held as triples: every `a + b = c` and `a * b = c` among its members.
//!
//! Any two members of a triple give the third (`c = a + b`, `a = c - b`, `b = c - a`, and the same
//! with products and quotients), so the set is a valid program exactly when the starting values
//! generate every member through its triples. Which derivation and which order a program uses is
//! left open, so all programs computing the same values are one state. A pair table counts, for
//! every value outside the set, the pairs of members it relates to; values related to at least two
//! pairs can be derived and also help another member, which makes them the walk's candidates.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rustc_hash::FxHashMap;

use crate::arithmetic::{Definition, Operator, Value};

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Triple {
    /// `a (op) b = c`; `a == b` means `c = a (op) a`, which derives only `c`.
    a: u32,
    b: u32,
    c: u32,
    multiply: bool,
}

/// A relation of a value `w` outside the set with members, as the triple it would form.
#[derive(Clone, Copy)]
pub struct Relation {
    a: u32,
    b: u32,
    c: u32,
    multiply: bool,
}

/// Slot standing for the value being added in a [`Relation`].
const NEW: u32 = u32::MAX - 1;

pub struct TripleSet {
    value_limit: Value,
    values: Vec<Value>,
    alive: Vec<bool>,
    fixed: Vec<bool>,
    target: Vec<bool>,
    slot_of: FxHashMap<Value, u32>,
    members: Vec<u32>,
    member_position: Vec<u32>,
    free_slots: Vec<u32>,
    triples: Vec<Triple>,
    free_triples: Vec<u32>,
    incident: Vec<Vec<u32>>,
    start_slots: Vec<u32>,
    pair_counts: FxHashMap<Value, (u32, u32)>,
    candidates: Vec<Value>,
    // Scratch for closure tests (stamped, so nothing is cleared between calls).
    stamp: u32,
    known_stamp: Vec<u32>,
    blocked_stamp: Vec<u32>,
    triple_stamp: Vec<u32>,
    triple_seen: Vec<u8>,
    queue: Vec<u32>,
    pub relations: Vec<Relation>,
}

impl TripleSet {
    pub fn new(starting_values: &[Value], targets: &[Value], value_limit: Value) -> TripleSet {
        let mut set = TripleSet {
            value_limit,
            values: Vec::new(),
            alive: Vec::new(),
            fixed: Vec::new(),
            target: Vec::new(),
            slot_of: FxHashMap::default(),
            members: Vec::new(),
            member_position: Vec::new(),
            free_slots: Vec::new(),
            triples: Vec::new(),
            free_triples: Vec::new(),
            incident: Vec::new(),
            start_slots: Vec::new(),
            pair_counts: FxHashMap::default(),
            candidates: Vec::new(),
            stamp: 0,
            known_stamp: Vec::new(),
            blocked_stamp: Vec::new(),
            triple_stamp: Vec::new(),
            triple_seen: Vec::new(),
            queue: Vec::new(),
            relations: Vec::new(),
        };
        for &value in starting_values {
            if !set.slot_of.contains_key(&value) {
                set.enumerate(value);
                let slot = set.add(value);
                set.fixed[slot as usize] = true;
                set.start_slots.push(slot);
            }
        }
        for &value in targets {
            if let Some(&slot) = set.slot_of.get(&value) {
                set.target[slot as usize] = true;
            }
        }
        set
    }

    /// Mark targets that are members (call after loading the program's values).
    pub fn mark_targets(&mut self, targets: &[Value]) {
        for &value in targets {
            if let Some(&slot) = self.slot_of.get(&value) {
                self.target[slot as usize] = true;
            }
        }
    }

    pub fn contains(&self, value: Value) -> bool {
        self.slot_of.contains_key(&value)
    }

    /// Instructions: members that are not starting values.
    pub fn cost(&self) -> usize {
        self.members.len() - self.start_slots.len()
    }

    pub fn member_values(&self) -> Vec<Value> {
        self.members
            .iter()
            .filter(|&&slot| !self.fixed[slot as usize])
            .map(|&slot| self.values[slot as usize])
            .collect()
    }

    pub fn triple_count(&self) -> usize {
        self.triples.len() - self.free_triples.len()
    }

    pub fn candidate_count(&self) -> usize {
        self.candidates.len()
    }

    pub fn candidate(&self, index: usize) -> Value {
        self.candidates[index]
    }

    pub fn removable(&self, value: Value) -> bool {
        self.slot_of
            .get(&value)
            .is_some_and(|&slot| !self.fixed[slot as usize] && !self.target[slot as usize])
    }

    /// Fill `relations` with the triples `w` (not a member) forms with pairs of members.
    pub fn enumerate(&mut self, w: Value) {
        self.relations.clear();
        let limit = self.value_limit;
        for index in 0..self.members.len() {
            let slot = self.members[index];
            let y = self.values[slot as usize];
            if y <= limit - w {
                if let Some(&z) = self.slot_of.get(&(w + y)) {
                    self.relations.push(Relation { a: slot, b: NEW, c: z, multiply: false });
                }
            }
            if w > y {
                let difference = w - y;
                if difference >= y {
                    if let Some(&z) = self.slot_of.get(&difference) {
                        self.relations.push(Relation { a: slot, b: z, c: NEW, multiply: false });
                    }
                }
                if y > 1 && w % y == 0 {
                    let quotient = w / y;
                    if quotient >= y {
                        if let Some(&z) = self.slot_of.get(&quotient) {
                            self.relations.push(Relation { a: slot, b: z, c: NEW, multiply: true });
                        }
                    }
                }
            }
            if w > 1 && y > 1 && y <= limit / w {
                if let Some(&z) = self.slot_of.get(&(w * y)) {
                    self.relations.push(Relation { a: slot, b: NEW, c: z, multiply: true });
                }
            }
        }
        if w <= limit - w {
            if let Some(&z) = self.slot_of.get(&(w + w)) {
                self.relations.push(Relation { a: NEW, b: NEW, c: z, multiply: false });
            }
        }
        if w > 1 && w <= limit / w {
            if let Some(&z) = self.slot_of.get(&(w * w)) {
                self.relations.push(Relation { a: NEW, b: NEW, c: z, multiply: true });
            }
        }
    }

    /// Whether the enumerated relations can derive `w` (some relation not of the form `w op w`).
    pub fn relations_derive(&self) -> bool {
        self.relations.iter().any(|relation| relation.a != NEW)
    }

    /// Members appearing in the enumerated relations.
    pub fn relation_partners(&self, out: &mut Vec<Value>) {
        out.clear();
        for relation in &self.relations {
            for slot in [relation.a, relation.b, relation.c] {
                if slot != NEW {
                    out.push(self.values[slot as usize]);
                }
            }
        }
    }

    /// Every member sharing a triple with `value` (appended to `out`).
    pub fn partners(&self, value: Value, out: &mut Vec<Value>) {
        let Some(&slot) = self.slot_of.get(&value) else {
            return;
        };
        for &id in &self.incident[slot as usize] {
            let triple = self.triples[id as usize];
            for member in [triple.a, triple.b, triple.c] {
                if member != slot {
                    out.push(self.values[member as usize]);
                }
            }
        }
    }

    /// Removable members sharing a triple with `value` (appended to `out`).
    pub fn neighbors(&self, value: Value, out: &mut Vec<Value>) {
        let Some(&slot) = self.slot_of.get(&value) else {
            return;
        };
        for &id in &self.incident[slot as usize] {
            let triple = self.triples[id as usize];
            for member in [triple.a, triple.b, triple.c] {
                if member != slot && !self.fixed[member as usize] && !self.target[member as usize] {
                    out.push(self.values[member as usize]);
                }
            }
        }
    }

    /// Add `w` with the relations from the last `enumerate(w)`; updates the pair table.
    pub fn add(&mut self, w: Value) -> u32 {
        let slot = if let Some(slot) = self.free_slots.pop() {
            slot
        } else {
            let slot = self.values.len() as u32;
            self.values.push(0);
            self.alive.push(false);
            self.fixed.push(false);
            self.target.push(false);
            self.member_position.push(NONE);
            self.incident.push(Vec::new());
            self.known_stamp.push(0);
            self.blocked_stamp.push(0);
            slot
        };
        let index = slot as usize;
        self.values[index] = w;
        self.alive[index] = true;
        self.fixed[index] = false;
        self.target[index] = false;
        self.incident[index].clear();
        self.member_position[index] = self.members.len() as u32;
        self.members.push(slot);
        self.slot_of.insert(w, slot);
        for position in 0..self.relations.len() {
            let relation = self.relations[position];
            let resolve = |member: u32| if member == NEW { slot } else { member };
            self.add_triple(Triple {
                a: resolve(relation.a),
                b: resolve(relation.b),
                c: resolve(relation.c),
                multiply: relation.multiply,
            });
        }
        self.pairs(w, true);
        slot
    }

    pub fn remove(&mut self, w: Value) {
        let slot = self.slot_of[&w];
        self.pairs(w, false);
        while let Some(&triple) = self.incident[slot as usize].last() {
            self.delete_triple(triple);
        }
        let position = self.member_position[slot as usize] as usize;
        let last = *self.members.last().expect("member");
        self.members.swap_remove(position);
        if last != slot {
            self.member_position[last as usize] = position as u32;
        }
        self.member_position[slot as usize] = NONE;
        self.alive[slot as usize] = false;
        self.slot_of.remove(&w);
        self.free_slots.push(slot);
    }

    fn add_triple(&mut self, triple: Triple) {
        let id = if let Some(id) = self.free_triples.pop() {
            self.triples[id as usize] = triple;
            id
        } else {
            self.triples.push(triple);
            self.triple_stamp.push(0);
            self.triple_seen.push(0);
            (self.triples.len() - 1) as u32
        };
        self.incident[triple.a as usize].push(id);
        if triple.b != triple.a {
            self.incident[triple.b as usize].push(id);
        }
        self.incident[triple.c as usize].push(id);
    }

    fn delete_triple(&mut self, id: u32) {
        let triple = self.triples[id as usize];
        let mut unlink = |slot: u32| {
            let list = &mut self.incident[slot as usize];
            let position = list.iter().position(|&t| t == id).expect("incident triple");
            list.swap_remove(position);
        };
        unlink(triple.a);
        if triple.b != triple.a {
            unlink(triple.b);
        }
        unlink(triple.c);
        self.free_triples.push(id);
    }

    fn count(&mut self, value: Value, add: bool) {
        if value == 0 || value > self.value_limit {
            return;
        }
        if add {
            let entry = self.pair_counts.entry(value).or_insert((0, NONE));
            entry.0 += 1;
            if entry.0 == 2 {
                entry.1 = self.candidates.len() as u32;
                self.candidates.push(value);
            }
        } else {
            let entry = self.pair_counts.get_mut(&value).expect("counted pair");
            entry.0 -= 1;
            if entry.0 == 1 {
                let position = entry.1 as usize;
                entry.1 = NONE;
                let last = self.candidates.pop().expect("candidate");
                if last != value {
                    self.candidates[position] = last;
                    self.pair_counts.get_mut(&last).expect("candidate count").1 = position as u32;
                }
            } else if entry.0 == 0 {
                self.pair_counts.remove(&value);
            }
        }
    }

    /// Count (or uncount) every result of `w` with each member (`w` itself a member).
    fn pairs(&mut self, w: Value, add: bool) {
        let limit = self.value_limit;
        for index in 0..self.members.len() {
            let y = self.values[self.members[index] as usize];
            if y <= limit - w {
                self.count(w + y, add);
            }
            if y <= limit / w {
                self.count(w * y, add);
            }
            if w > y {
                self.count(w - y, add);
                if w % y == 0 {
                    self.count(w / y, add);
                }
            } else if y > w {
                self.count(y - w, add);
                if y % w == 0 {
                    self.count(y / w, add);
                }
            }
        }
        if w % 2 == 0 {
            self.count(w / 2, add);
        }
    }

    /// Whether the starting values still generate every member except `excluded`.
    pub fn closure_without(&mut self, excluded: Value) -> bool {
        let excluded_slot = self.slot_of.get(&excluded).copied().unwrap_or(NONE);
        self.stamp += 1;
        let stamp = self.stamp;
        self.queue.clear();
        for index in 0..self.start_slots.len() {
            let slot = self.start_slots[index];
            self.known_stamp[slot as usize] = stamp;
            self.queue.push(slot);
        }
        if let Some(&one) = self.slot_of.get(&1) {
            if one != excluded_slot && self.known_stamp[one as usize] != stamp {
                self.known_stamp[one as usize] = stamp;
                self.queue.push(one);
            }
        }
        if excluded_slot != NONE {
            self.known_stamp[excluded_slot as usize] = stamp;
        }
        let mut head = 0;
        while head < self.queue.len() {
            let slot = self.queue[head];
            head += 1;
            for position in 0..self.incident[slot as usize].len() {
                let id = self.incident[slot as usize][position] as usize;
                let triple = self.triples[id];
                if triple.a == excluded_slot || triple.b == excluded_slot || triple.c == excluded_slot {
                    continue;
                }
                let third = if triple.a == triple.b {
                    if triple.a != slot {
                        continue;
                    }
                    triple.c
                } else {
                    if self.triple_stamp[id] != stamp {
                        self.triple_stamp[id] = stamp;
                        self.triple_seen[id] = 0;
                    }
                    self.triple_seen[id] += 1;
                    if self.triple_seen[id] != 2 {
                        continue;
                    }
                    [triple.a, triple.b, triple.c]
                        .into_iter()
                        .find(|&member| self.known_stamp[member as usize] != stamp)
                        .unwrap_or(NONE)
                };
                if third != NONE && self.known_stamp[third as usize] != stamp {
                    self.known_stamp[third as usize] = stamp;
                    self.queue.push(third);
                }
            }
        }
        let expected = self.members.len() - usize::from(excluded_slot != NONE);
        self.queue.len() == expected
    }

    /// Whether the starting values, with `extra` taken as given, generate every member outside
    /// `blocked` without using `blocked`. The members reached are written to `reached`.
    pub fn derivable(&mut self, extra: Option<Value>, blocked: &[Value], reached: &mut Vec<Value>) -> bool {
        self.stamp += 1;
        let stamp = self.stamp;
        let mut blocked_members = 0;
        for value in blocked {
            if let Some(&slot) = self.slot_of.get(value) {
                if self.blocked_stamp[slot as usize] != stamp {
                    self.blocked_stamp[slot as usize] = stamp;
                    self.known_stamp[slot as usize] = stamp;
                    blocked_members += 1;
                }
            }
        }
        self.queue.clear();
        let seed = |set: &mut TripleSet, slot: u32| {
            if set.known_stamp[slot as usize] != stamp {
                set.known_stamp[slot as usize] = stamp;
                set.queue.push(slot);
            }
        };
        for index in 0..self.start_slots.len() {
            let slot = self.start_slots[index];
            seed(self, slot);
        }
        for value in [Some(1), extra].into_iter().flatten() {
            if let Some(&slot) = self.slot_of.get(&value) {
                seed(self, slot);
            }
        }
        let mut head = 0;
        while head < self.queue.len() {
            let slot = self.queue[head];
            head += 1;
            for position in 0..self.incident[slot as usize].len() {
                let id = self.incident[slot as usize][position] as usize;
                let triple = self.triples[id];
                if self.blocked_stamp[triple.a as usize] == stamp
                    || self.blocked_stamp[triple.b as usize] == stamp
                    || self.blocked_stamp[triple.c as usize] == stamp
                {
                    continue;
                }
                let third = if triple.a == triple.b {
                    if triple.a != slot {
                        continue;
                    }
                    triple.c
                } else {
                    if self.triple_stamp[id] != stamp {
                        self.triple_stamp[id] = stamp;
                        self.triple_seen[id] = 0;
                    }
                    self.triple_seen[id] += 1;
                    if self.triple_seen[id] != 2 {
                        continue;
                    }
                    [triple.a, triple.b, triple.c]
                        .into_iter()
                        .find(|&member| self.known_stamp[member as usize] != stamp)
                        .unwrap_or(NONE)
                };
                if third != NONE && self.known_stamp[third as usize] != stamp {
                    self.known_stamp[third as usize] = stamp;
                    self.queue.push(third);
                }
            }
        }
        reached.clear();
        reached.extend(self.queue.iter().map(|&slot| self.values[slot as usize]));
        self.queue.len() + blocked_members == self.members.len()
    }

    /// Like [`Self::derivations`], but among the values ready to be computed the one with the
    /// smallest `position` comes first, so the order stays close to a reference schedule.
    pub fn derivations_by(
        &mut self,
        position: impl Fn(Value) -> f64,
    ) -> Option<Vec<(Value, Definition)>> {
        self.stamp += 1;
        let stamp = self.stamp;
        let mut nodes = Vec::new();
        // (position key, slot, definition); keys are positions scaled to integers.
        // Ties on position prefer operands computed most recently (short register lifetimes).
        let mut ready: BinaryHeap<Reverse<(i64, i64, u32, u8, Value, Value)>> = BinaryHeap::new();
        let key = |value: Value| (position(value) * 1024.0) as i64;
        let encode = |operator: Operator| match operator {
            Operator::Add => 0u8,
            Operator::Subtract => 1,
            Operator::Multiply => 2,
            Operator::Divide => 3,
        };
        let decode = |code: u8| match code {
            0 => Operator::Add,
            1 => Operator::Subtract,
            2 => Operator::Multiply,
            _ => Operator::Divide,
        };
        let mut known_count = 0usize;
        let mut pending: Vec<u32> = Vec::new();
        for index in 0..self.start_slots.len() {
            let slot = self.start_slots[index];
            self.known_stamp[slot as usize] = stamp;
            known_count += 1;
            pending.push(slot);
        }
        if let Some(&one) = self.slot_of.get(&1) {
            if self.known_stamp[one as usize] != stamp {
                let start = self.values[self.start_slots[0] as usize];
                ready.push(Reverse((key(1), 0, one, encode(Operator::Divide), start, start)));
            }
        }
        loop {
            while let Some(slot) = pending.pop() {
                for position_in_list in 0..self.incident[slot as usize].len() {
                    let id = self.incident[slot as usize][position_in_list] as usize;
                    let triple = self.triples[id];
                    let (third, operator, left, right) = if triple.a == triple.b {
                        if triple.a != slot {
                            continue;
                        }
                        let value = self.values[triple.a as usize];
                        let operator = if triple.multiply { Operator::Multiply } else { Operator::Add };
                        (triple.c, operator, value, value)
                    } else {
                        if self.triple_stamp[id] != stamp {
                            self.triple_stamp[id] = stamp;
                            self.triple_seen[id] = 0;
                        }
                        self.triple_seen[id] += 1;
                        if self.triple_seen[id] != 2 {
                            continue;
                        }
                        let (a, b, c) = (
                            self.values[triple.a as usize],
                            self.values[triple.b as usize],
                            self.values[triple.c as usize],
                        );
                        let (forward, inverse) = if triple.multiply {
                            (Operator::Multiply, Operator::Divide)
                        } else {
                            (Operator::Add, Operator::Subtract)
                        };
                        if self.known_stamp[triple.c as usize] != stamp {
                            (triple.c, forward, a, b)
                        } else if self.known_stamp[triple.a as usize] != stamp {
                            (triple.a, inverse, c, b)
                        } else if self.known_stamp[triple.b as usize] != stamp {
                            (triple.b, inverse, c, a)
                        } else {
                            continue;
                        }
                    };
                    if self.known_stamp[third as usize] != stamp {
                        let value = self.values[third as usize];
                        let recency = -key(left).max(key(right));
                        ready.push(Reverse((key(value), recency, third, encode(operator), left, right)));
                    }
                }
            }
            let Some(Reverse((_, _, slot, code, left, right))) = ready.pop() else {
                break;
            };
            if self.known_stamp[slot as usize] == stamp {
                continue;
            }
            self.known_stamp[slot as usize] = stamp;
            known_count += 1;
            nodes.push((self.values[slot as usize], Definition::new(decode(code), left, right)));
            pending.push(slot);
        }
        (known_count == self.members.len()).then_some(nodes)
    }

    /// One definition per non-starting member, in an order where operands come first.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn derivations(&mut self) -> Option<Vec<(Value, Definition)>> {
        self.stamp += 1;
        let stamp = self.stamp;
        self.queue.clear();
        let mut nodes = Vec::new();
        for index in 0..self.start_slots.len() {
            let slot = self.start_slots[index];
            self.known_stamp[slot as usize] = stamp;
            self.queue.push(slot);
        }
        if let Some(&one) = self.slot_of.get(&1) {
            if self.known_stamp[one as usize] != stamp {
                let start = self.values[self.start_slots[0] as usize];
                self.known_stamp[one as usize] = stamp;
                self.queue.push(one);
                nodes.push((1, Definition::new(Operator::Divide, start, start)));
            }
        }
        let mut head = 0;
        while head < self.queue.len() {
            let slot = self.queue[head];
            head += 1;
            for position in 0..self.incident[slot as usize].len() {
                let id = self.incident[slot as usize][position] as usize;
                let triple = self.triples[id];
                let (third, definition) = if triple.a == triple.b {
                    if triple.a != slot {
                        continue;
                    }
                    let value = self.values[triple.a as usize];
                    let operator = if triple.multiply { Operator::Multiply } else { Operator::Add };
                    (triple.c, Definition::new(operator, value, value))
                } else {
                    if self.triple_stamp[id] != stamp {
                        self.triple_stamp[id] = stamp;
                        self.triple_seen[id] = 0;
                    }
                    self.triple_seen[id] += 1;
                    if self.triple_seen[id] != 2 {
                        continue;
                    }
                    let (a, b, c) = (
                        self.values[triple.a as usize],
                        self.values[triple.b as usize],
                        self.values[triple.c as usize],
                    );
                    let (forward, inverse) = if triple.multiply {
                        (Operator::Multiply, Operator::Divide)
                    } else {
                        (Operator::Add, Operator::Subtract)
                    };
                    if self.known_stamp[triple.c as usize] != stamp {
                        (triple.c, Definition::new(forward, a, b))
                    } else if self.known_stamp[triple.a as usize] != stamp {
                        (triple.a, Definition::new(inverse, c, b))
                    } else if self.known_stamp[triple.b as usize] != stamp {
                        (triple.b, Definition::new(inverse, c, a))
                    } else {
                        continue;
                    }
                };
                if self.known_stamp[third as usize] != stamp {
                    self.known_stamp[third as usize] = stamp;
                    self.queue.push(third);
                    nodes.push((self.values[third as usize], definition));
                }
            }
        }
        (self.queue.len() == self.members.len()).then_some(nodes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arithmetic::apply;

    #[test]
    fn closure_and_derivations_follow_triples() {
        let mut set = TripleSet::new(&[3], &[7, 20, 140], 1 << 40);
        for value in [1, 6, 7, 21, 20, 140] {
            set.enumerate(value);
            set.add(value);
        }
        set.mark_targets(&[7, 20, 140]);
        assert_eq!(set.cost(), 6);
        let nodes = set.derivations().expect("closed");
        let mut known: Vec<Value> = vec![3];
        for (value, definition) in &nodes {
            assert!(known.contains(&definition.left) && known.contains(&definition.right));
            assert_eq!(
                apply(definition.operator, definition.left, definition.right, 1 << 40),
                Some(*value)
            );
            known.push(*value);
        }
        // 20 = 21 - 1 needs 21 (20 = 140 / 7 would need 140 = 20 * 7 first).
        assert!(!set.closure_without(21));
        assert!(set.removable(21));
        assert!(!set.removable(7));
        // 4 = 3 + 1 helps nobody, so it can be removed again.
        set.enumerate(4);
        set.add(4);
        assert!(set.closure_without(4));
        set.remove(4);
        assert_eq!(set.cost(), 6);
    }
}
