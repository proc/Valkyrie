//! The search tree: selection, expansion and backup.
//!
//! Workers hold the tree lock only while walking or updating it. Everything slow (replaying
//! moves, encoding, the network) happens in `extend` and the backend, outside the lock.
use super::cache::{Cache, Eval};
use super::params::Params;
use crate::chess::{History, Move};
use crate::nn::{Evals, Planes, encode, policy::policy_index};
use crate::syzygy::Tablebases;
use crate::util::Rng;
use std::sync::Arc;

pub const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub struct Edge {
    pub p: f32,
    pub child: u32,
    pub mv: Move,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum State {
    /// Created but without known moves; waiting for (or undergoing) evaluation.
    Leaf,
    Expanded,
    /// Game over, or the value was proven from the children.
    Terminal,
    /// Result from an endgame tablebase.
    Tablebase,
    /// Repeats a position of the current line. A draw for this search, but not a proven one.
    TwoFold,
}

/// Values are from the point of view of the player who moved into the node.
#[derive(Clone, Copy)]
pub struct Node {
    pub wl: f64,
    pub d: f32,
    /// Expected remaining plies.
    pub m: f32,
    pub n: u32,
    /// Visits that were started but not backed up yet.
    pub n_in_flight: u32,
    edges: u32,
    num_edges: u8,
    pub state: State,
    /// Proven bounds on the value.
    pub lower: i8,
    pub upper: i8,
}

impl Node {
    const NEW: Node = Node {
        wl: 0.0,
        d: 0.0,
        m: 0.0,
        n: 0,
        n_in_flight: 0,
        edges: 0,
        num_edges: 0,
        state: State::Leaf,
        lower: -1,
        upper: 1,
    };
    pub fn is_terminal(&self) -> bool {
        matches!(self.state, State::Terminal | State::Tablebase | State::TwoFold)
    }
    /// The game-theoretic value if it is proven.
    pub fn proven(&self) -> Option<i8> {
        (self.lower == self.upper).then_some(self.lower)
    }
    pub fn q(&self, draw_score: f32) -> f32 {
        self.wl as f32 + draw_score * self.d
    }
    /// Exact mate distance in plies (`(sign, plies)`), excluding tablebase WDL proofs.
    pub fn exact_mate(&self) -> Option<(i8, i32)> {
        match (self.state, self.proven()) {
            (State::Terminal, Some(wl @ (1 | -1))) => Some((wl, self.m.round() as i32)),
            _ => None,
        }
    }
}

/// A started visit: the nodes from the root down to the leaf and the moves between them.
#[derive(Default)]
pub struct Visit {
    pub path: Vec<u32>,
    pub moves: Vec<Move>,
}

/// What `extend` found out about a leaf.
#[allow(clippy::large_enum_variant)]
pub enum Outcome {
    /// Value for the player who moved into the leaf.
    Terminal {
        wl: i8,
        state: State,
    },
    Cached(Arc<Eval>),
    NeedsEval {
        planes: Planes,
        moves: Vec<(Move, u16)>,
        key: u64,
    },
}

/// A colliding visit path with how many consecutive collisions were coalesced into it.
pub struct Collision {
    pub path: Vec<u32>,
    pub multivisit: u32,
}

pub struct Tree {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    pub root: u32,
    pub history: History,
    /// Root moves the search may play; empty means all.
    pub root_moves: Vec<Move>,
    /// Visits that ended at a node someone else is evaluating. They stay in flight until the
    /// batch is done, which steers the rest of the batch elsewhere.
    collisions: Vec<Collision>,
    pub depth_sum: u64,
    pub visits: u64,
    pub max_depth: usize,
}

impl Tree {
    pub fn new(history: History) -> Tree {
        Tree {
            nodes: vec![Node::NEW],
            edges: Vec::new(),
            root: 0,
            history,
            root_moves: Vec::new(),
            collisions: Vec::new(),
            depth_sum: 0,
            visits: 0,
            max_depth: 0,
        }
    }

    pub fn node(&self, i: u32) -> &Node {
        &self.nodes[i as usize]
    }
    pub fn root_node(&self) -> &Node {
        self.node(self.root)
    }
    pub fn edges(&self, i: u32) -> &[Edge] {
        let n = self.node(i);
        &self.edges[n.edges as usize..][..n.num_edges as usize]
    }
    pub fn child(&self, e: &Edge) -> Option<&Node> {
        (e.child != NONE).then(|| self.node(e.child))
    }
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn memory(&self) -> usize {
        self.nodes.capacity() * size_of::<Node>() + self.edges.capacity() * size_of::<Edge>()
    }
    /// Indices are 32-bit, and an expansion needs up to 218 edges.
    pub fn is_full(&self) -> bool {
        self.nodes.len().max(self.edges.len()) > u32::MAX as usize - (1 << 20)
    }

    /// Selects the best edge at node `i` and returns `(edge_index, visits_until_runner_up)` where
    /// the second element is how many consecutive in-flight visits the chosen edge can absorb
    /// before its PUCT score drops to or below the second-best edge.
    fn select(&self, i: u32, p: &Params, draw: f32) -> Option<(usize, u32)> {
        let node = self.node(i);
        let is_root = i == self.root;
        let edges = self.edges(i);
        let n = node.n as f32;
        let cpuct = p.cpuct + p.cpuct_factor * ((n + p.cpuct_base) / p.cpuct_base).ln();
        let u_scale = cpuct * (n - 1.0).max(1.0).sqrt();
        let parent_q = -node.q(-draw);
        // Prefer short wins and long losses, but only in clearly decided positions.
        let m_active = parent_q.abs() > p.moves_left_threshold && p.moves_left_max_effect > 0.0;

        let (mut best, mut best_score, mut second_score) = (None, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let (mut best_base, mut best_p, mut best_n_total) = (0.0f32, 0.0f32, 1u32);
        // Unvisited moves share one first-play value that depends on the visited policy mass, so
        // only the top two exploration terms matter.
        let (mut fresh, mut fresh_u, mut fresh_second_u) = (None, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let (mut fresh_p, mut fresh_n_total) = (0.0f32, 1u32);
        let mut visited_p = 0.0;
        for (j, e) in edges.iter().enumerate() {
            if is_root && !self.root_moves.is_empty() && !self.root_moves.contains(&e.mv) {
                continue;
            }
            let Some(c) = self.child(e) else {
                let u = u_scale * e.p;
                if u > fresh_u {
                    fresh_second_u = fresh_u;
                    (fresh, fresh_u, fresh_p, fresh_n_total) = (Some(j), u, e.p, 1);
                } else if u > fresh_second_u {
                    fresh_second_u = u;
                }
                // Moves are sorted by prior, so after recording the runner-up untouched move,
                // later untouched ones cannot do better.
                if !is_root && fresh_second_u > f32::NEG_INFINITY {
                    break;
                }
                continue;
            };
            let n_total = 1 + c.n + c.n_in_flight;
            let u = u_scale * e.p / n_total as f32;
            if c.n == 0 {
                if u > fresh_u {
                    fresh_second_u = fresh_u;
                    (fresh, fresh_u, fresh_p, fresh_n_total) = (Some(j), u, e.p, n_total);
                } else if u > fresh_second_u {
                    fresh_second_u = u;
                }
                continue;
            }
            visited_p += e.p;
            if c.upper == -1 {
                // Proven loss: never worth a visit unless nothing else is left.
                if best.is_none() {
                    best = Some(j);
                }
                continue;
            }
            let q = c.q(draw);
            let mut base = q;
            if m_active {
                let m = (p.moves_left_slope * (c.m - node.m)).clamp(-p.moves_left_max_effect, p.moves_left_max_effect);
                let a = ((q.abs() - p.moves_left_threshold) / (1.0 - p.moves_left_threshold)).max(0.0);
                base -= m * q.signum() * (p.moves_left_scaled * a + p.moves_left_quadratic * a * a);
            }
            let score = base + u;
            if score > best_score {
                second_score = best_score;
                (best, best_score, best_base, best_p, best_n_total) = (Some(j), score, base, e.p, n_total);
            } else if score > second_score {
                second_score = score;
            }
        }
        let visits_to_beat = |base: f32, prior: f32, n_total: u32, runner_up: f32| -> u32 {
            if !runner_up.is_finite() {
                return u32::MAX;
            }
            let gap = runner_up - base;
            if gap <= 0.0 {
                return u32::MAX;
            }
            let need = (u_scale * prior / gap).ceil();
            if !need.is_finite() || need >= u32::MAX as f32 {
                return u32::MAX;
            }
            (need as u32).saturating_sub(n_total).max(1)
        };
        if let Some(j) = fresh {
            let fpu = match p.fpu_root {
                Some(v) if is_root => v,
                _ => parent_q - p.fpu_reduction * visited_p.sqrt(),
            };
            let fresh_score = fpu + fresh_u;
            if best.is_none() || fresh_score > best_score {
                let runner_up = best_score.max(fpu + fresh_second_u);
                return Some((j, visits_to_beat(fpu, fresh_p, fresh_n_total, runner_up)));
            }
            second_score = second_score.max(fresh_score);
        }
        best.map(|j| (j, visits_to_beat(best_base, best_p, best_n_total, second_score)))
    }

    /// Starts up to `count` visits that need an evaluation. Visits to already decided nodes are
    /// completed on the spot.
    pub fn gather(&mut self, p: &Params, count: usize, out: &mut Vec<Visit>) {
        let mut collisions = std::mem::take(&mut self.collisions);
        let mut pool = Vec::new();
        self.gather_into(p, count, out, &mut collisions, &mut pool);
        self.collisions = collisions;
    }

    /// Like `gather`, but stores colliding visit paths in the caller's `collisions` buffer so
    /// concurrent workers do not starve each other when one batch hits the collision cap, and
    /// coalesces repeated collisions along the same path into one multivisit update.
    pub fn gather_into(
        &mut self,
        p: &Params,
        count: usize,
        out: &mut Vec<Visit>,
        collisions: &mut Vec<Collision>,
        pool: &mut Vec<Visit>,
    ) {
        let max_collisions = (self.root_node().n as usize / p.collision_divisor + 1).min(2 * count);
        let mut instant = 4 * count;
        let mut started = 0;
        let mut local_collisions = 0usize;
        while started < count && local_collisions < max_collisions && instant > 0 && !self.is_full() {
            let mut v = pool.pop().unwrap_or_default();
            v.path.clear();
            v.moves.clear();
            let mut i = self.root;
            let mut draw = p.draw_score;
            let mut multivisit = u32::MAX;
            loop {
                v.path.push(i);
                let node = &mut self.nodes[i as usize];
                let busy = node.n_in_flight > 0;
                node.n_in_flight += 1;
                // The root keeps being searched even when its value is proven.
                if node.is_terminal() && i != self.root {
                    self.backup_decided(&v.path);
                    pool.push(v);
                    instant -= 1;
                    break;
                }
                if node.num_edges == 0 {
                    if busy {
                        let rem = (max_collisions - local_collisions) as u32;
                        let w = multivisit.min(rem).max(1);
                        if w > 1 {
                            let extra = w - 1;
                            for &idx in &v.path {
                                self.nodes[idx as usize].n_in_flight += extra;
                            }
                        }
                        collisions.push(Collision { path: v.path, multivisit: w });
                        local_collisions += w as usize;
                    } else {
                        out.push(v);
                        started += 1;
                    }
                    break;
                }
                let Some((j, until_switch)) = self.select(i, p, draw) else {
                    // All root moves were filtered out; cannot happen with legal filters.
                    self.cancel(&v.path, 1);
                    pool.push(v);
                    return;
                };
                multivisit = multivisit.min(until_switch);
                let e = self.nodes[i as usize].edges as usize + j;
                v.moves.push(self.edges[e].mv);
                if self.edges[e].child == NONE {
                    self.edges[e].child = self.nodes.len() as u32;
                    self.nodes.push(Node::NEW);
                }
                i = self.edges[e].child;
                draw = -draw;
            }
        }
    }

    fn cancel(&mut self, path: &[u32], weight: u32) {
        for &i in path {
            self.nodes[i as usize].n_in_flight -= weight;
        }
    }

    /// Releases the colliding visits collected while filling a batch.
    pub fn release_collisions(&mut self) {
        let mut collisions = std::mem::take(&mut self.collisions);
        self.release_paths(&mut collisions);
    }

    /// Releases colliding visit paths owned by a worker batch.
    pub fn release_paths(&mut self, collisions: &mut Vec<Collision>) {
        for c in collisions.drain(..) {
            self.cancel(&c.path, c.multivisit);
        }
    }

    pub fn collision_count(&self) -> usize {
        self.collisions.iter().map(|c| c.multivisit as usize).sum()
    }

    /// Abandons a started visit, e.g. after a backend failure.
    pub fn abort(&mut self, v: &Visit) {
        self.cancel(&v.path, 1);
    }

    /// Completes a visit with a network evaluation.
    pub fn apply_eval(&mut self, v: &Visit, eval: &Eval) {
        let leaf = *v.path.last().unwrap() as usize;
        if self.nodes[leaf].num_edges == 0 {
            self.nodes[leaf].edges = self.edges.len() as u32;
            self.nodes[leaf].num_edges = eval.policy.len() as u8;
            self.nodes[leaf].state = State::Expanded;
            self.edges.extend(eval.policy.iter().map(|&(mv, p)| Edge { p, child: NONE, mv }));
        }
        self.backup(&v.path, -eval.q as f64, eval.d, eval.m);
    }

    /// Completes a visit whose leaf has a known result.
    pub fn apply_terminal(&mut self, v: &Visit, wl: i8, state: State) {
        let leaf = *v.path.last().unwrap();
        let parent_m = v.path.len().checked_sub(2).map_or(0.0, |i| self.node(v.path[i]).m);
        let node = &mut self.nodes[leaf as usize];
        node.state = state;
        if state != State::TwoFold {
            (node.lower, node.upper) = (wl, wl);
        }
        node.wl = wl as f64;
        node.d = if wl == 0 { 1.0 } else { 0.0 };
        // Tablebases do not know the distance to mate, so assume steady progress.
        node.m = if state == State::Tablebase { (parent_m - 1.0).max(1.0) } else { 0.0 };
        self.backup_decided(&v.path);
        if state != State::TwoFold {
            self.propagate_bounds(&v.path);
        }
    }

    fn backup_decided(&mut self, path: &[u32]) {
        let leaf = *self.node(*path.last().unwrap());
        self.backup(path, leaf.wl, leaf.d, leaf.m);
    }

    fn backup(&mut self, path: &[u32], mut wl: f64, mut d: f32, mut m: f32) {
        self.depth_sum += path.len() as u64 - 1;
        self.visits += 1;
        self.max_depth = self.max_depth.max(path.len() - 1);
        for &i in path.iter().rev() {
            let node = &mut self.nodes[i as usize];
            node.n += 1;
            node.n_in_flight -= 1;
            if node.is_terminal() {
                // Proven while this visit was under way: its exact value replaces the estimate.
                (wl, d, m) = (node.wl, node.d, node.m);
            }
            let n = node.n as f64;
            node.wl += (wl - node.wl) / n;
            node.d += (d - node.d) / n as f32;
            node.m += (m - node.m) / n as f32;
            wl = -wl;
            m += 1.0;
        }
    }

    /// After the leaf of `path` got proven bounds, tightens its ancestors. A node whose bounds
    /// meet becomes terminal, and its ancestors' averages are corrected accordingly.
    fn propagate_bounds(&mut self, path: &[u32]) {
        // Pending corrections to the sums of the next node up, in that node's perspective.
        let (mut fix_wl, mut fix_d, mut fix_m) = (0.0f64, 0.0f64, 0.0f64);
        let mut tighten = true;
        for &i in path.iter().rev().skip(1) {
            let node = *self.node(i);
            let n = node.n.max(1) as f64;
            let mut new = node;
            if !node.is_terminal() {
                new.wl += fix_wl / n;
                new.d += (fix_d / n) as f32;
                new.m += (fix_m / n) as f32;
            } else {
                // Already exact, so nothing above changes either.
                return;
            }
            if tighten {
                // Best guaranteed and best possible result for the side to move here.
                let (mut lower, mut upper) = (-1, -1);
                let (mut exact_win_m, mut any_win_m, mut other_m) = (f32::INFINITY, f32::INFINITY, 0.0f32);
                let mut all_losses_exact = true;
                let mut any_tb = false;
                for e in self.edges(i) {
                    let Some(c) = self.child(e) else {
                        upper = 1;
                        all_losses_exact = false;
                        continue;
                    };
                    lower = lower.max(c.lower);
                    upper = upper.max(c.upper);
                    if c.state == State::Tablebase {
                        any_tb = true;
                    }
                    if c.lower == 1 {
                        any_win_m = any_win_m.min(c.m);
                        if c.state == State::Terminal {
                            exact_win_m = exact_win_m.min(c.m);
                        }
                    } else {
                        other_m = other_m.max(c.m);
                        if c.upper == -1 && c.state != State::Terminal {
                            all_losses_exact = false;
                        }
                    }
                }
                tighten = (-upper, -lower) != (node.lower, node.upper);
                (new.lower, new.upper) = (-upper, -lower);
                if lower == upper && i != self.root {
                    let exact = match lower {
                        1 => exact_win_m.is_finite(),
                        -1 => all_losses_exact,
                        _ => !any_tb,
                    };
                    new.state = if exact { State::Terminal } else { State::Tablebase };
                    new.wl = -lower as f64;
                    new.d = if lower == 0 { 1.0 } else { 0.0 };
                    let win_m = if exact_win_m.is_finite() { exact_win_m } else { any_win_m };
                    new.m = if lower == 1 { win_m } else { other_m } + 1.0;
                }
            }
            (fix_wl, fix_d, fix_m) =
                (-(new.wl - node.wl) * n, (new.d - node.d) as f64 * n, (new.m - node.m) as f64 * n);
            self.nodes[i as usize] = new;
            if !tighten && fix_wl == 0.0 && fix_d == 0.0 && fix_m == 0.0 {
                return;
            }
        }
    }

    /// Mixes Dirichlet noise into the root priors.
    pub fn add_root_noise(&mut self, eps: f32, alpha: f32, rng: &mut Rng) {
        let n = *self.root_node();
        let edges = &mut self.edges[n.edges as usize..][..n.num_edges as usize];
        let noise: Vec<f64> = edges.iter().map(|_| rng.gamma(alpha as f64)).collect();
        let total: f64 = noise.iter().sum();
        if total > f64::MIN_POSITIVE {
            for (e, x) in edges.iter_mut().zip(noise) {
                e.p = e.p * (1.0 - eps) + eps * (x / total) as f32;
            }
        }
    }

    /// Root edges from best to worst: proven wins (fastest first), then by visits, then proven
    /// losses (slowest first).
    pub fn ranked(&self, i: u32, draw: f32) -> Vec<Edge> {
        let mut v: Vec<Edge> = self.edges(i).to_vec();
        if i == self.root && !self.root_moves.is_empty() {
            v.retain(|e| self.root_moves.contains(&e.mv));
        }
        let key = |e: &Edge| match self.child(e) {
            None => (1, 0.0, 0.0, e.p),
            Some(c) => match c.proven() {
                Some(1) => (2, -c.m as f64, 0.0, e.p),
                Some(-1) => (0, c.m as f64, 0.0, e.p),
                _ => (1, c.n as f64, c.q(draw), e.p),
            },
        };
        v.sort_by(|a, b| key(b).partial_cmp(&key(a)).unwrap_or(std::cmp::Ordering::Equal));
        v
    }

    /// Most promising continuation below an edge.
    pub fn line(&self, first: &Edge, max: usize) -> Vec<Move> {
        let mut pv = vec![first.mv];
        let mut i = first.child;
        while i != NONE && pv.len() < max {
            let Some(e) = self.ranked(i, 0.0).into_iter().next() else { break };
            if self.child(&e).is_none_or(|c| c.n == 0) {
                break;
            }
            pv.push(e.mv);
            i = e.child;
        }
        pv
    }

    /// Plays moves at the root, keeping the matching subtree. Nothing may be in flight.
    pub fn advance(&mut self, moves: &[Move]) {
        let mut child = self.root;
        for &m in moves {
            if child != NONE {
                child = self.edges(child).iter().find(|e| e.mv == m).map_or(NONE, |e| e.child);
            }
            self.history.play(m);
        }
        let mut next = Tree::new(self.history.clone());
        if child != NONE {
            next.nodes.clear();
            next.copy_from(self, child);
        }
        *self = next;
    }

    /// Copies a subtree iteratively using a heap DFS stack (avoiding deep recursion or spawning
    /// large-stack threads). Two-fold repetitions were draws only relative to the old root, so
    /// they become fresh leaves and their visits are taken out of every ancestor.
    fn copy_from(&mut self, old: &Tree, root_child: u32) {
        struct Frame {
            old_i: u32,
            at: u32,
            next_j: usize,
            wl: f64,
            d: f64,
            m: f64,
            visits: f64,
            orig_n: f64,
            src_terminal: bool,
        }

        let enter = |tree: &mut Tree, i: u32, is_root: bool| -> (u32, Option<Frame>) {
            let src = *old.node(i);
            let at = tree.nodes.len() as u32;
            let mut node = Node { n_in_flight: 0, edges: 0, num_edges: 0, ..src };
            if src.state == State::TwoFold || (is_root && src.is_terminal() && src.num_edges == 0) {
                tree.nodes.push(Node::NEW);
                return (at, None);
            }
            if is_root && matches!(src.state, State::Terminal | State::Tablebase) {
                // Proven from its children; the root has to stay searchable.
                node.state = State::Expanded;
            }
            if src.num_edges == 0 {
                tree.nodes.push(node);
                return (at, None);
            }
            node.edges = tree.edges.len() as u32;
            node.num_edges = src.num_edges;
            tree.edges.extend_from_slice(old.edges(i));
            tree.nodes.push(node);
            let n = src.n as f64;
            (
                at,
                Some(Frame {
                    old_i: i,
                    at,
                    next_j: 0,
                    wl: src.wl * n,
                    d: src.d as f64 * n,
                    m: src.m as f64 * n,
                    visits: n,
                    orig_n: n,
                    src_terminal: src.is_terminal(),
                }),
            )
        };

        let apply_delta = |parent: &mut Frame, after: &Node, before: &Node| {
            if after.n != before.n {
                let (a, b) = (after.n as f64, before.n as f64);
                parent.wl -= after.wl * a - before.wl * b;
                parent.d += after.d as f64 * a - before.d as f64 * b;
                parent.m += (after.m as f64 + 1.0) * a - (before.m as f64 + 1.0) * b;
                parent.visits += a - b;
            }
        };

        let (_, root_frame) = enter(self, root_child, true);
        let mut stack: Vec<Frame> = root_frame.into_iter().collect();
        while let Some(top) = stack.last_mut() {
            let old_edges = old.edges(top.old_i);
            let mut pushed = None;
            while top.next_j < old_edges.len() {
                let j = top.next_j;
                top.next_j += 1;
                let e = old_edges[j];
                if e.child == NONE {
                    continue;
                }
                let before = *old.node(e.child);
                let edge_idx = self.node(top.at).edges as usize + j;
                if before.state == State::TwoFold || before.n == 0 {
                    // Nothing left of it: forget the node to keep the unvisited moves at the back.
                    self.edges[edge_idx].child = NONE;
                    apply_delta(top, &Node::NEW, &before);
                    continue;
                }
                let (c, child_frame) = enter(self, e.child, false);
                self.edges[edge_idx].child = c;
                if let Some(cf) = child_frame {
                    pushed = Some(cf);
                    break;
                }
            }
            if let Some(cf) = pushed {
                stack.push(cf);
                continue;
            }
            let frame = stack.pop().unwrap();
            let mut node = *self.node(frame.at);
            if frame.visits != frame.orig_n && !frame.src_terminal {
                let visits = frame.visits.max(1.0);
                node.n = visits as u32;
                node.wl = (frame.wl / visits).clamp(-1.0, 1.0);
                node.d = (frame.d / visits).clamp(0.0, 1.0) as f32;
                node.m = (frame.m / visits).max(0.0) as f32;
            }
            // Children that were removed may leave gaps; selection expects visited moves first.
            let edges = &mut self.edges[node.edges as usize..][..node.num_edges as usize];
            edges.sort_by_key(|e| e.child == NONE);
            self.nodes[frame.at as usize] = node;
            if let Some(parent) = stack.last_mut() {
                apply_delta(parent, &node, old.node(frame.old_i));
            }
        }
    }
}

/// Resources for finding out what a leaf is.
pub struct Context<'a> {
    pub params: &'a Params,
    pub cache: &'a Cache,
    pub tablebases: Option<&'a Tablebases>,
    pub input_format: i32,
}

impl Context<'_> {
    /// Replays a visit on `h`, which must be at the root position and is restored afterwards.
    pub fn extend(&self, h: &mut History, moves: &[Move]) -> Outcome {
        let root_ply = h.ply();
        for &m in moves {
            h.play(m);
        }
        let out = self.classify(h, moves.len());
        h.truncate(root_ply);
        out
    }

    fn classify(&self, h: &History, depth: usize) -> Outcome {
        let e = h.last_entry();
        let b = &e.board;
        let draw = Outcome::Terminal { wl: 0, state: State::Terminal };
        if depth > 0 {
            if e.repetitions >= 2 || b.insufficient_material() {
                return draw;
            }
            if b.rule50 >= 100 {
                // Checkmate on the hundredth ply still counts.
                let mate = b.in_check() && b.legal_moves().is_empty();
                return if mate { Outcome::Terminal { wl: 1, state: State::Terminal } } else { draw };
            }
            if self.params.two_fold_draws && e.repetitions >= 1 && e.cycle as usize <= depth {
                return Outcome::Terminal { wl: 0, state: State::TwoFold };
            }
            if let Some(wdl) = self.tablebases.and_then(|t| t.probe_wdl(b)) {
                return Outcome::Terminal { wl: -wdl, state: State::Tablebase };
            }
        }
        let key = b.key ^ ((b.rule50 as u64) << 8 | e.repetitions as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        if let Some(eval) = self.cache.get(key) {
            return Outcome::Cached(eval);
        }
        let legal = b.legal_moves();
        if legal.is_empty() {
            return Outcome::Terminal { wl: b.in_check() as i8, state: State::Terminal };
        }
        let planes = encode(self.input_format, h.entries(), self.params.fill_history);
        let moves = legal.iter().map(|&m| (m, policy_index(b, m, planes.transform) as u16)).collect();
        Outcome::NeedsEval { planes, moves, key }
    }

    /// Turns raw network output into priors over legal moves and stores it in the cache.
    pub fn finish(&self, evals: &Evals, i: usize, moves: &[(Move, u16)], key: u64) -> Arc<Eval> {
        let logits = evals.policy(i);
        let t = 1.0 / self.params.policy_temperature;
        let mut policy: Vec<(Move, f32)> = moves.iter().map(|&(m, j)| (m, logits[j as usize] * t)).collect();
        let max = policy.iter().fold(f32::NEG_INFINITY, |a, x| a.max(x.1));
        let mut sum = 0.0;
        for x in &mut policy {
            x.1 = (x.1 - max).exp();
            sum += x.1;
        }
        policy.iter_mut().for_each(|x| x.1 /= sum);
        policy.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (q, d) = evals.value(i);
        let eval = Arc::new(Eval { q, d, m: evals.moves_left(i), policy: policy.into() });
        self.cache.put(key, eval.clone());
        eval
    }
}
