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

/// Random 64-bit key of a value, for the members' Zobrist hash (splitmix64).
fn zobrist(value: Value) -> u64 {
    let mut z = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
/// Parent of a starting value (and of 1, which `s / s` always gives).
const ROOT: u32 = u32::MAX - 2;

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
    /// Member added by `add_tentative` whose pairs are not yet in `pair_counts` (or NONE): most
    /// walk proposals are reverted at once, so their pair-table updates are deferred to `commit`.
    uncounted: u32,
    /// Zobrist hash of the members, and its value just before the tentative member was added.
    hash: u64,
    tentative_base: u64,
    /// Members of the set before the tentative add that `closure_without(v)` cannot re-derive, by
    /// `v`, with the hash of that set: they depend only on the set, so a proposal tests a cached
    /// `v` by re-deriving these few members plus the new value instead of all of `v`'s dependents.
    stranded: FxHashMap<Value, (u64, Vec<u32>)>,
    pub stranded_hits: u64,
    pub stranded_misses: u64,
    pub stranded_quick: u64,
    // Scratch for closure tests (stamped, so nothing is cleared between calls).
    stamp: u32,
    known_stamp: Vec<u32>,
    blocked_stamp: Vec<u32>,
    triple_stamp: Vec<u32>,
    triple_seen: Vec<u8>,
    queue: Vec<u32>,
    pub relations: Vec<Relation>,
    // One derivation of every member: the triple it is computed from (or ROOT). Removing a value
    // then only needs to re-derive the members that depend on it. `parents_valid` is false when a
    // change left some member without a recorded derivation; the next full closure rebuilds them.
    parent: Vec<u32>,
    parents_valid: bool,
    version: u64,
    affected_stamp: Vec<u32>,
    queued_stamp: Vec<u32>,
    affected: Vec<u32>,
    pending_excluded: u32,
    pending_version: u64,
    pending_parents: Vec<(u32, u32)>,
    pub full_closures: u64,
    pub incremental_closures: u64,
    pub affected_total: u64,
    pub members_total: u64,
    pub quick_rejections: u64,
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
            uncounted: NONE,
            hash: 0,
            tentative_base: 0,
            stranded: FxHashMap::default(),
            stranded_hits: 0,
            stranded_misses: 0,
            stranded_quick: 0,
            stamp: 0,
            known_stamp: Vec::new(),
            blocked_stamp: Vec::new(),
            triple_stamp: Vec::new(),
            triple_seen: Vec::new(),
            queue: Vec::new(),
            relations: Vec::new(),
            parent: Vec::new(),
            parents_valid: false,
            version: 0,
            affected_stamp: Vec::new(),
            queued_stamp: Vec::new(),
            affected: Vec::new(),
            pending_excluded: NONE,
            pending_version: 0,
            pending_parents: Vec::new(),
            full_closures: 0,
            incremental_closures: 0,
            affected_total: 0,
            members_total: 0,
            quick_rejections: 0,
        };
        for &value in starting_values {
            if !set.slot_of.contains_key(&value) {
                set.enumerate(value);
                let slot = set.add(value);
                set.fixed[slot as usize] = true;
                set.parent[slot as usize] = ROOT;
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
                    self.relations.push(Relation {
                        a: slot,
                        b: NEW,
                        c: z,
                        multiply: false,
                    });
                }
            }
            if w > y {
                let difference = w - y;
                if difference >= y {
                    if let Some(&z) = self.slot_of.get(&difference) {
                        self.relations.push(Relation {
                            a: slot,
                            b: z,
                            c: NEW,
                            multiply: false,
                        });
                    }
                }
                if y > 1 && w % y == 0 {
                    let quotient = w / y;
                    if quotient >= y {
                        if let Some(&z) = self.slot_of.get(&quotient) {
                            self.relations.push(Relation {
                                a: slot,
                                b: z,
                                c: NEW,
                                multiply: true,
                            });
                        }
                    }
                }
            }
            if w > 1 && y > 1 && y <= limit / w {
                if let Some(&z) = self.slot_of.get(&(w * y)) {
                    self.relations.push(Relation {
                        a: slot,
                        b: NEW,
                        c: z,
                        multiply: true,
                    });
                }
            }
        }
        if w <= limit - w {
            if let Some(&z) = self.slot_of.get(&(w + w)) {
                self.relations.push(Relation {
                    a: NEW,
                    b: NEW,
                    c: z,
                    multiply: false,
                });
            }
        }
        if w > 1 && w <= limit / w {
            if let Some(&z) = self.slot_of.get(&(w * w)) {
                self.relations.push(Relation {
                    a: NEW,
                    b: NEW,
                    c: z,
                    multiply: true,
                });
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
        self.add_inner(w, true)
    }

    /// `add` without the pair-table update, for a proposal that is usually reverted: `commit`
    /// counts its pairs if it is kept, and `remove` of it skips them.
    pub fn add_tentative(&mut self, w: Value) -> u32 {
        self.commit();
        self.tentative_base = self.hash;
        let slot = self.add_inner(w, false);
        self.uncounted = slot;
        slot
    }

    /// Count the pairs of the member added by `add_tentative`, if any.
    pub fn commit(&mut self) {
        if self.uncounted != NONE {
            let w = self.values[self.uncounted as usize];
            self.uncounted = NONE;
            self.pairs(w, true);
        }
    }

    fn add_inner(&mut self, w: Value, count_pairs: bool) -> u32 {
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
            self.parent.push(NONE);
            self.affected_stamp.push(0);
            self.queued_stamp.push(0);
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
        self.hash ^= zobrist(w);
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
        if count_pairs {
            self.pairs(w, true);
        }
        self.version += 1;
        self.parent[index] = if w == 1 {
            ROOT
        } else {
            self.deriving_triple(slot)
        };
        if self.parent[index] == NONE {
            self.parents_valid = false;
        }
        slot
    }

    /// A triple computing `slot` from two other members, or NONE.
    fn deriving_triple(&self, slot: u32) -> u32 {
        for &id in &self.incident[slot as usize] {
            let triple = self.triples[id as usize];
            if triple.a == triple.b {
                if triple.c == slot && triple.a != slot {
                    return id;
                }
            } else {
                return id;
            }
        }
        NONE
    }

    pub fn remove(&mut self, w: Value) {
        let slot = self.slot_of[&w];
        if self.pending_excluded == slot && self.pending_version == self.version {
            for index in 0..self.pending_parents.len() {
                let (member, id) = self.pending_parents[index];
                self.parent[member as usize] = id;
            }
            self.parents_valid = true;
        }
        self.pending_excluded = NONE;
        self.version += 1;
        self.hash ^= zobrist(w);
        if slot == self.uncounted {
            self.uncounted = NONE;
        } else {
            self.pairs(w, false);
        }
        while let Some(&id) = self.incident[slot as usize].last() {
            let triple = self.triples[id as usize];
            for member in [triple.a, triple.b, triple.c] {
                if member != slot && self.parent[member as usize] == id {
                    self.parents_valid = false;
                }
            }
            self.delete_triple(id);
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
            if self.members[index] == self.uncounted {
                continue;
            }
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
        if excluded_slot != NONE && excluded != 1 && self.partner_stranded(excluded_slot) {
            self.quick_rejections += 1;
            return false;
        }
        if excluded_slot != NONE && excluded != 1 {
            if !self.parents_valid {
                // One closure of the whole set records fresh derivations; a closure without
                // `excluded` would leave them unusable, so every later test would be full too.
                self.full_closure(NONE);
            }
            if self.parents_valid {
                self.incremental_closures += 1;
                if self.uncounted != NONE
                    && excluded_slot != self.uncounted
                    && self.hash ^ zobrist(self.values[self.uncounted as usize])
                        == self.tentative_base
                {
                    return self.closure_without_tentative(excluded, excluded_slot);
                }
                return self.rederive_without(excluded_slot);
            }
        }
        self.full_closure(excluded_slot)
    }

    /// `closure_without` while the set is exactly the earlier set plus the tentative member `w`:
    /// the earlier set's stranded members (cached) and `w` must be re-derived with `w`'s triples.
    fn closure_without_tentative(&mut self, excluded: Value, excluded_slot: u32) -> bool {
        let w = self.uncounted;
        self.pending_excluded = NONE;
        let mut unknown = match self.stranded.get(&excluded) {
            Some((base, stranded)) if *base == self.tentative_base => {
                self.stranded_hits += 1;
                stranded.clone()
            }
            _ => {
                self.stranded_misses += 1;
                let affected = self.dependents(&[excluded_slot, w]);
                let candidates: Vec<u32> = affected
                    .into_iter()
                    .filter(|&slot| slot != excluded_slot && slot != w)
                    .collect();
                let stranded = self.settle(excluded_slot, w, &candidates);
                if self.stranded.len() > 4096 {
                    self.stranded.clear();
                }
                self.stranded
                    .insert(excluded, (self.tentative_base, stranded.clone()));
                stranded
            }
        };
        if !unknown.is_empty() && !self.tentative_can_rescue(excluded_slot, w, &unknown) {
            self.stranded_quick += 1;
            return false;
        }
        unknown.push(w);
        self.settle(excluded_slot, NONE, &unknown).is_empty()
    }

    /// Necessary for `closure_without_tentative`: the stranded members cannot be derived without
    /// `w`, so `w` must be derivable from the other members, and some stranded member must then
    /// follow from a triple of `w` whose third member is known. Looks only at `w`'s triples.
    fn tentative_can_rescue(&mut self, excluded: u32, w: u32, stranded: &[u32]) -> bool {
        self.stamp += 1;
        let stamp = self.stamp;
        self.affected_stamp[excluded as usize] = stamp;
        self.affected_stamp[w as usize] = stamp;
        for &slot in stranded {
            self.affected_stamp[slot as usize] = stamp;
        }
        let known = |slot: u32| self.affected_stamp[slot as usize] != stamp;
        let mut w_derivable = false;
        let mut rescues = false;
        for &id in &self.incident[w as usize] {
            let triple = self.triples[id as usize];
            if triple.a == excluded || triple.b == excluded || triple.c == excluded {
                continue;
            }
            if triple.a == triple.b {
                // `c = a (op) a`: derives only `c`.
                if triple.c == w && known(triple.a) {
                    w_derivable = true;
                } else if triple.a == w && !known(triple.c) && triple.c != w {
                    rescues = true;
                }
                continue;
            }
            let others: Vec<u32> = [triple.a, triple.b, triple.c]
                .into_iter()
                .filter(|&member| member != w)
                .collect();
            match (known(others[0]), known(others[1])) {
                (true, true) => w_derivable = true,
                (true, false) | (false, true) => rescues = true,
                (false, false) => {}
            }
        }
        w_derivable && rescues
    }

    /// `roots` and every member whose recorded derivation depends on one of them.
    fn dependents(&mut self, roots: &[u32]) -> Vec<u32> {
        self.stamp += 1;
        let stamp = self.stamp;
        let mut found: Vec<u32> = Vec::new();
        for &root in roots {
            if self.affected_stamp[root as usize] != stamp {
                self.affected_stamp[root as usize] = stamp;
                found.push(root);
            }
        }
        let mut head = 0;
        while head < found.len() {
            let slot = found[head];
            head += 1;
            for position in 0..self.incident[slot as usize].len() {
                let id = self.incident[slot as usize][position];
                let triple = self.triples[id as usize];
                for member in [triple.a, triple.b, triple.c] {
                    if member != slot
                        && self.parent[member as usize] == id
                        && self.affected_stamp[member as usize] != stamp
                    {
                        self.affected_stamp[member as usize] = stamp;
                        found.push(member);
                    }
                }
            }
        }
        found
    }

    /// Derive the `unknown` members from all other members and each other, never using a triple
    /// with `excluded` or `blocked` (NONE: none); return those that stay underivable.
    fn settle(&mut self, excluded: u32, blocked: u32, unknown: &[u32]) -> Vec<u32> {
        self.stamp += 1;
        let stamp = self.stamp;
        self.affected_stamp[excluded as usize] = stamp;
        if blocked != NONE {
            self.affected_stamp[blocked as usize] = stamp;
        }
        self.queue.clear();
        for &slot in unknown {
            self.affected_stamp[slot as usize] = stamp;
            self.queued_stamp[slot as usize] = stamp;
            self.queue.push(slot);
        }
        let mut remaining = unknown.len();
        while let Some(slot) = self.queue.pop() {
            self.queued_stamp[slot as usize] = 0;
            if self.known_stamp[slot as usize] == stamp {
                continue;
            }
            let mut found = false;
            for position in 0..self.incident[slot as usize].len() {
                let id = self.incident[slot as usize][position];
                let triple = self.triples[id as usize];
                if [triple.a, triple.b, triple.c]
                    .iter()
                    .any(|&member| member == excluded || member == blocked)
                {
                    continue;
                }
                let usable = if triple.a == triple.b {
                    triple.c == slot && triple.a != slot && self.known(triple.a, stamp)
                } else {
                    [triple.a, triple.b, triple.c]
                        .into_iter()
                        .all(|member| member == slot || self.known(member, stamp))
                };
                if usable {
                    found = true;
                    break;
                }
            }
            if !found {
                continue;
            }
            self.known_stamp[slot as usize] = stamp;
            remaining -= 1;
            if remaining == 0 {
                break;
            }
            for position in 0..self.incident[slot as usize].len() {
                let id = self.incident[slot as usize][position];
                let triple = self.triples[id as usize];
                for member in [triple.a, triple.b, triple.c] {
                    if member != excluded
                        && member != blocked
                        && self.affected_stamp[member as usize] == stamp
                        && self.known_stamp[member as usize] != stamp
                        && self.queued_stamp[member as usize] != stamp
                    {
                        self.queued_stamp[member as usize] = stamp;
                        self.queue.push(member);
                    }
                }
            }
        }
        for index in 0..self.queue.len() {
            let slot = self.queue[index];
            self.queued_stamp[slot as usize] = 0;
        }
        unknown
            .iter()
            .copied()
            .filter(|&slot| self.known_stamp[slot as usize] != stamp)
            .collect()
    }

    /// Breadth-first closure from the starting values, never using `excluded_slot` (NONE: none).
    fn full_closure(&mut self, excluded_slot: u32) -> bool {
        self.full_closures += 1;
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
                if triple.a == excluded_slot
                    || triple.b == excluded_slot
                    || triple.c == excluded_slot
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
                    self.parent[third as usize] = id as u32;
                    self.queue.push(third);
                }
            }
        }
        let expected = self.members.len() - usize::from(excluded_slot != NONE);
        let closed = self.queue.len() == expected;
        if excluded_slot == NONE {
            // Every member was reached through the recorded parents.
            self.parents_valid = closed;
            for index in 0..self.start_slots.len() {
                let slot = self.start_slots[index];
                self.parent[slot as usize] = ROOT;
            }
            if let Some(&one) = self.slot_of.get(&1) {
                self.parent[one as usize] = ROOT;
            }
        } else if closed {
            // A valid derivation of the set without `excluded`; it becomes current on removal.
            self.parents_valid = false;
            self.pending_excluded = excluded_slot;
            self.pending_version = self.version;
            self.pending_parents.clear();
            for position in 0..self.queue.len() {
                let slot = self.queue[position];
                let parent = self.parent[slot as usize];
                self.pending_parents.push((slot, parent));
            }
        } else {
            self.parents_valid = false;
        }
        closed
    }

    /// `closure_without` from the recorded derivations: only members whose derivation depends on
    /// `excluded` are re-derived, from the members that stay and from each other.
    fn rederive_without(&mut self, excluded: u32) -> bool {
        self.stamp += 1;
        let stamp = self.stamp;
        // Members depending on `excluded`, through the triples their parents name.
        self.affected.clear();
        self.affected_stamp[excluded as usize] = stamp;
        self.affected.push(excluded);
        let mut head = 0;
        while head < self.affected.len() {
            let slot = self.affected[head];
            head += 1;
            for position in 0..self.incident[slot as usize].len() {
                let id = self.incident[slot as usize][position];
                let triple = self.triples[id as usize];
                for member in [triple.a, triple.b, triple.c] {
                    if member != slot
                        && self.parent[member as usize] == id
                        && self.affected_stamp[member as usize] != stamp
                    {
                        self.affected_stamp[member as usize] = stamp;
                        self.affected.push(member);
                    }
                }
            }
        }
        self.affected_total += self.affected.len() as u64;
        self.members_total += self.members.len() as u64;
        // known: not affected, or re-derived (known_stamp) this call.
        self.pending_parents.clear();
        self.queue.clear();
        for index in 1..self.affected.len() {
            let slot = self.affected[index];
            self.queued_stamp[slot as usize] = stamp;
            self.queue.push(slot);
        }
        let mut remaining = self.affected.len() - 1;
        while let Some(slot) = self.queue.pop() {
            self.queued_stamp[slot as usize] = 0;
            if self.known_stamp[slot as usize] == stamp {
                continue;
            }
            let mut found = NONE;
            for position in 0..self.incident[slot as usize].len() {
                let id = self.incident[slot as usize][position];
                let triple = self.triples[id as usize];
                if triple.a == excluded || triple.b == excluded || triple.c == excluded {
                    continue;
                }
                let usable = if triple.a == triple.b {
                    triple.c == slot && triple.a != slot && self.known(triple.a, stamp)
                } else {
                    [triple.a, triple.b, triple.c]
                        .into_iter()
                        .all(|member| member == slot || self.known(member, stamp))
                };
                if usable {
                    found = id;
                    break;
                }
            }
            if found == NONE {
                continue;
            }
            self.known_stamp[slot as usize] = stamp;
            self.pending_parents.push((slot, found));
            remaining -= 1;
            if remaining == 0 {
                break;
            }
            // Affected members sharing a triple with `slot` may now be derivable.
            for position in 0..self.incident[slot as usize].len() {
                let id = self.incident[slot as usize][position];
                let triple = self.triples[id as usize];
                for member in [triple.a, triple.b, triple.c] {
                    if member != excluded
                        && self.affected_stamp[member as usize] == stamp
                        && self.known_stamp[member as usize] != stamp
                        && self.queued_stamp[member as usize] != stamp
                    {
                        self.queued_stamp[member as usize] = stamp;
                        self.queue.push(member);
                    }
                }
            }
        }
        for index in 0..self.queue.len() {
            let slot = self.queue[index];
            self.queued_stamp[slot as usize] = 0;
        }
        if remaining == 0 {
            self.pending_excluded = excluded;
            self.pending_version = self.version;
            true
        } else {
            self.pending_excluded = NONE;
            false
        }
    }

    /// Whether some member sharing a triple with `excluded` is derived only by triples using it,
    /// so the set cannot stay closed without `excluded`.
    fn partner_stranded(&self, excluded: u32) -> bool {
        for &id in &self.incident[excluded as usize] {
            let triple = self.triples[id as usize];
            for member in [triple.a, triple.b, triple.c] {
                if member == excluded {
                    continue;
                }
                if self.fixed[member as usize] || self.values[member as usize] == 1 {
                    continue;
                }
                let derivable = self.incident[member as usize].iter().any(|&other| {
                    let candidate = self.triples[other as usize];
                    if candidate.a == excluded || candidate.b == excluded || candidate.c == excluded
                    {
                        return false;
                    }
                    candidate.a != candidate.b || (candidate.c == member && candidate.a != member)
                });
                if !derivable {
                    return true;
                }
            }
        }
        false
    }

    fn known(&self, slot: u32, stamp: u32) -> bool {
        self.affected_stamp[slot as usize] != stamp || self.known_stamp[slot as usize] == stamp
    }

    /// Whether the starting values, with `extra` taken as given, generate every member outside
    /// `blocked` without using `blocked`. The members reached are written to `reached`.
    pub fn derivable(
        &mut self,
        extra: Option<Value>,
        blocked: &[Value],
        reached: &mut Vec<Value>,
    ) -> bool {
        match extra {
            Some(value) => self.derivable_many(&[value], blocked, reached),
            None => self.derivable_many(&[], blocked, reached),
        }
    }

    /// [`Self::derivable`] with every value of `extras` taken as given (cluster moves, R42).
    pub fn derivable_many(
        &mut self,
        extras: &[Value],
        blocked: &[Value],
        reached: &mut Vec<Value>,
    ) -> bool {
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
        for &value in std::iter::once(&1).chain(extras) {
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
                ready.push(Reverse((
                    key(1),
                    0,
                    one,
                    encode(Operator::Divide),
                    start,
                    start,
                )));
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
                        let operator = if triple.multiply {
                            Operator::Multiply
                        } else {
                            Operator::Add
                        };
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
                        ready.push(Reverse((
                            key(value),
                            recency,
                            third,
                            encode(operator),
                            left,
                            right,
                        )));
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
            nodes.push((
                self.values[slot as usize],
                Definition::new(decode(code), left, right),
            ));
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
                    let operator = if triple.multiply {
                        Operator::Multiply
                    } else {
                        Operator::Add
                    };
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
    use crate::random::Random;

    /// Whether the starting values generate every member except `excluded`, pair by pair.
    fn naive_closure(starts: &[Value], members: &[Value], excluded: Value) -> bool {
        let mut known: Vec<Value> = starts.to_vec();
        if members.contains(&1) && excluded != 1 {
            known.push(1);
        }
        let mut changed = true;
        while changed {
            changed = false;
            for &member in members {
                if member == excluded || known.contains(&member) {
                    continue;
                }
                let derived = known.iter().any(|&a| {
                    known.iter().any(|&b| {
                        a + b == member
                            || a * b == member
                            || a.checked_sub(b) == Some(member)
                            || (b > 0 && a % b == 0 && a / b == member)
                    })
                });
                if derived {
                    known.push(member);
                    changed = true;
                }
            }
        }
        members
            .iter()
            .all(|member| *member == excluded || known.contains(member))
    }

    fn sorted_candidates(set: &TripleSet) -> Vec<Value> {
        let mut candidates: Vec<Value> = (0..set.candidate_count())
            .map(|index| set.candidate(index))
            .collect();
        candidates.sort_unstable();
        candidates
    }

    #[test]
    fn tentative_adds_keep_pair_counts_exact() {
        let starts = [3, 5];
        let mut random = Random::new(11);
        let mut set = TripleSet::new(&starts, &[], 2000);
        let mut members: Vec<Value> = Vec::new();
        for step in 0..20000 {
            let choice = random.below(10);
            if choice < 4 || members.is_empty() {
                let value = 2 + random.below(150) as Value;
                if !set.contains(value) {
                    set.enumerate(value);
                    if random.below(2) == 0 {
                        set.add_tentative(value);
                    } else {
                        set.add(value);
                    }
                    members.push(value);
                }
            } else if choice < 7 {
                let index = random.below(members.len());
                let value = members.swap_remove(index);
                set.remove(value);
            } else {
                set.commit();
            }
            if step % 500 == 0 {
                let mut fresh = TripleSet::new(&starts, &[], 2000);
                for &value in &members {
                    fresh.enumerate(value);
                    fresh.add(value);
                }
                let mut committed = set_snapshot(&mut set);
                committed.sort_unstable();
                assert_eq!(committed, sorted_candidates(&fresh), "step {step}");
            }
        }
    }

    /// Candidates of `set` once any tentative member is committed.
    fn set_snapshot(set: &mut TripleSet) -> Vec<Value> {
        set.commit();
        sorted_candidates(set)
    }

    #[test]
    fn tentative_closures_match_naive_closure() {
        let starts = [3, 5];
        let mut random = Random::new(13);
        let mut set = TripleSet::new(&starts, &[], 2000);
        let mut members: Vec<Value> = Vec::new();
        // A closed starting set, grown one derivable value at a time.
        for value in 2..90 {
            set.enumerate(value);
            if set.relations_derive() && random.below(3) == 0 {
                set.add(value);
                members.push(value);
            }
        }
        let mut checks = 0;
        for _ in 0..4000 {
            let w = 2 + random.below(120) as Value;
            if set.contains(w) {
                continue;
            }
            set.enumerate(w);
            if !set.relations_derive() {
                continue;
            }
            set.add_tentative(w);
            let mut all = starts.to_vec();
            all.extend(&members);
            all.push(w);
            let mut kept = false;
            for _ in 0..6 {
                let excluded = members[random.below(members.len())];
                let closed = set.closure_without(excluded);
                checks += 1;
                assert_eq!(
                    closed,
                    naive_closure(&starts, &all, excluded),
                    "excluded {excluded} with {w}"
                );
                if closed && random.below(2) == 0 {
                    set.remove(excluded);
                    members.retain(|&value| value != excluded);
                    kept = true;
                    break;
                }
            }
            if kept || random.below(8) == 0 {
                set.commit();
                members.push(w);
            } else {
                set.remove(w);
            }
        }
        assert!(
            set.stranded_hits > 100,
            "hits {} of {checks}",
            set.stranded_hits
        );
    }

    #[test]
    fn incremental_closure_matches_naive_closure() {
        let starts = [3, 5];
        let mut random = Random::new(7);
        let mut set = TripleSet::new(&starts, &[], 2000);
        let mut members: Vec<Value> = Vec::new();
        let (mut checks, mut incremental) = (0, 0);
        for _ in 0..20000 {
            let choice = random.below(10);
            if choice < 4 || members.is_empty() {
                let value = 1 + random.below(120) as Value;
                if !set.contains(value) {
                    set.enumerate(value);
                    set.add(value);
                    members.push(value);
                }
            } else if choice < 6 {
                let index = random.below(members.len());
                let value = members.swap_remove(index);
                set.remove(value);
            } else {
                let mut all = starts.to_vec();
                all.extend(&members);
                let excluded = if choice == 9 {
                    0
                } else {
                    members[random.below(members.len())]
                };
                let before = set.incremental_closures;
                let closed = set.closure_without(excluded);
                incremental += set.incremental_closures - before;
                checks += 1;
                assert_eq!(
                    closed,
                    naive_closure(&starts, &all, excluded),
                    "excluded {excluded}, members {members:?}"
                );
                // Removing a value the check accepted keeps the recorded derivations usable.
                if closed && excluded != 0 && random.below(2) == 0 {
                    members.retain(|&value| value != excluded);
                    set.remove(excluded);
                }
            }
        }
        assert!(
            incremental > checks / 10,
            "incremental {incremental} of {checks}"
        );
    }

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
                apply(
                    definition.operator,
                    definition.left,
                    definition.right,
                    1 << 40
                ),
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
