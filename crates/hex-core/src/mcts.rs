use crate::board::MAX_SIZE;
use crate::game::Game;
use crate::planes::{encode, view_action};
use crate::position::{swap_action, Position};
use crate::random::Random;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct MctsConfig {
    /// How strongly the network's policy and rarely tried moves pull the search.
    pub c_puct: f32,
    /// An untried move is assumed to be this much worse than its parent's average so far.
    pub untried_penalty: f32,
    /// The share of random noise in the root policy of the searches that ask for noise.
    pub noise_weight: f32,
    pub noise_alpha: f32,
}

impl Default for MctsConfig {
    fn default() -> Self {
        MctsConfig { c_puct: 1.25, untried_penalty: 0.0, noise_weight: 0.25, noise_alpha: 0.3 }
    }
}

/// Every cell and swap.
const MAX_ACTIONS: usize = MAX_SIZE as usize * MAX_SIZE as usize + 1;

/// What a move leads to is the index of a node, or one of these two.
const UNTRIED: u32 = u32::MAX;
/// The move wins the game. Nothing more needs to be known, so there is no node.
const WON: u32 = u32::MAX - 1;

#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    /// Not yet looked at by the network. Only a root can be new.
    New,
    /// Handed out by `step`; its result has not come back.
    Waiting,
    /// Has a policy, so the search can walk through it.
    Open,
}

/// One position in which the game goes on. How often it was visited, and with what result, is kept with the
/// move that leads to it. 80 bytes, of which 64 are the position.
#[derive(Clone, Copy, Debug)]
struct Node {
    position: Position,
    /// Its moves are `first..first + count` in `Moves`, in the order of `Position::actions`. Both nodes and
    /// moves are only ever added at the end, so a later node also has later moves.
    first: u32,
    count: u8,
    state: State,
    /// The network's own value for the side to move, once the node is open.
    value: f32,
    /// Only used by `keep`: the move that leads here, if this node stays.
    kept_by: u32,
}

/// The moves of all nodes. Choosing one reads only the first three lists, and there the moves of a node lie
/// side by side. Values are seen by the side that makes the move, from -1 to 1.
#[derive(Clone, Default, Debug)]
struct Moves {
    /// The network's policy. Noise is never written into it.
    priors: Vec<f32>,
    /// Simulations through this move. A float, because that saves a conversion in the busiest loop. It counts
    /// exactly up to 16 million.
    visits: Vec<f32>,
    /// Sum of the values those simulations returned.
    totals: Vec<f32>,
    children: Vec<u32>,
    actions: Vec<u8>,
}

/// A way down the tree: the moves from the root to `leaf`, as indices into `Moves`.
#[derive(Clone, Default, Debug)]
struct Line {
    leaf: u32,
    moves: Vec<u32>,
}

/// Ticket for a position that waits for the network. Give it back with the result.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Leaf(u32);

/// What one call to `Tree::step` did.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Step {
    /// This position needs the network.
    Evaluate(Leaf),
    /// The simulation reached the end of a game. It is complete; no network needed.
    Finished,
    /// The simulation ran into a position that is still waiting, so nothing was done.
    Blocked,
}

/// Counted since the last move was played.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Counts {
    /// Completed simulations, and those of them that ended in a finished game.
    pub simulations: u32,
    pub finished: u32,
    /// Sum over simulations of the number of actions from the root to the end of the walk.
    pub depth: u32,
}

/// Monte Carlo tree search for one game, as in AlphaZero.
///
/// It never calls a network. `step` picks a position, `encode` writes its input planes, and `deliver` takes the
/// result back, so the caller can batch many games.
///
/// Every action, swap included, passes the turn. So a value changes its sign at every step up the tree, and
/// whoever makes the last move of a finished game has won.
#[derive(Clone, Debug)]
pub struct Tree {
    game: Game,
    config: MctsConfig,
    random: Random,
    /// `nodes[0]` is the root. Empty once the game is over.
    nodes: Vec<Node>,
    moves: Moves,
    /// Visits and sum of values of the root, its own evaluation included, for the side to move there.
    visits: f32,
    total: f32,
    use_noise: bool,
    /// The root's policy with noise mixed in. Empty until a search on this root asks for it.
    noisy: Vec<f32>,
    /// `lines[..waiting]` wait for the network. The rest is memory for the next ones.
    lines: Vec<Line>,
    waiting: usize,
    counts: Counts,
}

impl Tree {
    pub fn new(game: Game, config: MctsConfig, seed: u64) -> Self {
        assert!(config.noise_alpha > 0.0, "noise alpha must be positive");
        let mut tree = Tree {
            game,
            config,
            random: Random::new(seed),
            nodes: Vec::new(),
            moves: Moves::default(),
            visits: 0.0,
            total: 0.0,
            use_noise: false,
            noisy: Vec::new(),
            lines: Vec::new(),
            waiting: 0,
            counts: Counts::default(),
        };
        tree.fresh_root();
        tree
    }

    /// Exactly like a new tree with the same configuration, but in the memory of the old one.
    pub fn restart(&mut self, game: Game, seed: u64) {
        self.game = game;
        self.random = Random::new(seed);
        self.use_noise = false;
        self.waiting = 0;
        self.fresh_root();
    }

    pub fn game(&self) -> &Game {
        &self.game
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// Whether the next simulations follow a noisy policy at the root. Off in a new tree. Every root gets noise of
    /// its own, drawn when its first noisy simulation starts.
    pub fn use_noise(&mut self, on: bool) {
        self.use_noise = on;
    }

    /// Start one simulation: walk down to a position without a policy and hand it out.
    /// The game must still be in progress.
    pub fn step(&mut self) -> Step {
        assert!(!self.nodes.is_empty(), "the game is over");
        if self.use_noise && self.noisy.is_empty() && self.nodes[0].state == State::Open {
            self.draw_noise();
        }
        if self.lines.len() == self.waiting {
            self.lines.push(Line::default());
        }
        let mut line = std::mem::take(&mut self.lines[self.waiting]);
        line.moves.clear();
        let step = self.walk(&mut line);
        self.lines[self.waiting] = line;
        if let Step::Evaluate(_) = step {
            self.waiting += 1;
        }
        step
    }

    fn walk(&mut self, line: &mut Line) -> Step {
        let (mut at, mut visits, mut total) = (0, self.visits, self.total);
        loop {
            match self.nodes[at as usize].state {
                State::Open => {}
                State::Waiting => return Step::Blocked,
                State::New => break,
            }
            let index = self.choose(at, line.moves.len(), visits, total);
            line.moves.push(index as u32);
            (visits, total) = (self.moves.visits[index], -self.moves.totals[index]);
            at = match self.moves.children[index] {
                UNTRIED => {
                    let mut position = self.nodes[at as usize].position;
                    if !position.apply(self.moves.actions[index]) {
                        at = self.add(position);
                        self.moves.children[index] = at;
                        break;
                    }
                    self.moves.children[index] = WON;
                    WON
                }
                child => child,
            };
            if at == WON {
                self.counts.finished += 1;
                self.back_up(&line.moves, -1.0); // whoever would move next has lost
                return Step::Finished;
            }
        }
        self.nodes[at as usize].state = State::Waiting;
        line.leaf = at;
        Step::Evaluate(Leaf(at))
    }

    /// The move to follow from an open node, as an index into `Moves`. `visits` and `total` are the node's own.
    fn choose(&self, at: u32, depth: usize, visits: f32, total: f32) -> usize {
        let node = &self.nodes[at as usize];
        let range = node.moves();
        let priors = if at == 0 && self.use_noise { &self.noisy } else { &self.moves.priors[range.clone()] };
        let (tried, totals) = (&self.moves.visits[range.clone()], &self.moves.totals[range.clone()]);
        let untried = total / visits - self.config.untried_penalty;
        if self.waiting == 0 {
            return range.start + best(priors, tried, totals, self.config.c_puct * visits.sqrt(), untried);
        }
        // A simulation still waiting counts as a loss for now ("virtual loss"), which sends the next one elsewhere.
        // This happens in a copy, so nothing has to be taken back later.
        let (mut tried_now, mut totals_now, mut visits) = ([0.0; MAX_ACTIONS], [0.0; MAX_ACTIONS], visits);
        let (tried_now, totals_now) = (&mut tried_now[..range.len()], &mut totals_now[..range.len()]);
        tried_now.copy_from_slice(tried);
        totals_now.copy_from_slice(totals);
        for other in &self.lines[..self.waiting] {
            // No other node has these moves, so whoever makes one of them came through here.
            if let Some(&index) = other.moves.get(depth).filter(|&&i| range.contains(&(i as usize))) {
                tried_now[index as usize - range.start] += 1.0;
                totals_now[index as usize - range.start] -= 1.0;
                visits += 1.0;
            }
        }
        range.start + best(priors, tried_now, totals_now, self.config.c_puct * visits.sqrt(), untried)
    }

    /// Write the network's input for a waiting position. See `planes.rs` for the layout.
    pub fn encode(&self, leaf: Leaf, out: &mut [f32]) {
        encode(&self.nodes[leaf.0 as usize].position, out);
    }

    /// Give back the network's result for a position from `step`: `policy` has one number per action, before
    /// softmax, in the mover's view (`view_action`), and `value` is the mover's chance to win, mapped from 0..1
    /// to -1..1. Illegal actions are ignored here.
    ///
    /// On an error nothing is changed.
    pub fn deliver(&mut self, leaf: Leaf, policy: &[f32], value: f32) -> Result<(), String> {
        let Some(number) = self.lines[..self.waiting].iter().position(|line| line.leaf == leaf.0) else {
            return Err("this position is not waiting for a result".into());
        };
        let node = &mut self.nodes[leaf.0 as usize];
        let (size, side) = (node.position.board.size(), node.position.side);
        if policy.len() != swap_action(size) as usize + 1 {
            return Err(format!("the policy needs {} numbers, got {}", swap_action(size) as usize + 1, policy.len()));
        }
        // Check first, so that a broken network can't leave a half-updated tree.
        if !policy.iter().fold(true, |good, x| good & x.is_finite()) || !(-1.0..=1.0).contains(&value) {
            return Err("the policy must be finite and the value from -1 to 1".into());
        }
        let priors = &mut self.moves.priors[node.moves()];
        for (prior, &action) in priors.iter_mut().zip(&self.moves.actions[node.moves()]) {
            *prior = policy[view_action(size, side, action) as usize];
        }
        softmax(priors);
        node.state = State::Open;
        node.value = value;
        self.waiting -= 1;
        self.lines.swap(number, self.waiting);
        let line = std::mem::take(&mut self.lines[self.waiting]);
        self.back_up(&line.moves, value);
        self.lines[self.waiting] = line;
        Ok(())
    }

    /// Add one finished simulation to every move of a line. `value` is for the side to move at its end.
    fn back_up(&mut self, line: &[u32], mut value: f32) {
        self.counts.simulations += 1;
        self.counts.depth += line.len() as u32;
        for &index in line.iter().rev() {
            value = -value;
            self.moves.visits[index as usize] += 1.0;
            self.moves.totals[index as usize] += value;
        }
        self.visits += 1.0;
        self.total += value;
    }

    /// Play an action in the game. What the search already knows about the resulting position is kept, visits
    /// included, and the rest is dropped.
    pub fn play(&mut self, action: u8) -> Result<(), String> {
        if self.waiting > 0 {
            return Err("some positions still wait for the network".into());
        }
        self.game.play(action)?;
        let index = self.root_actions().binary_search(&action).expect("a legal action");
        let (visits, total) = (self.moves.visits[index], self.moves.totals[index]);
        match self.moves.children[index] {
            UNTRIED | WON => self.fresh_root(),
            child => {
                self.keep(child);
                (self.visits, self.total) = (visits, -total);
            }
        }
        self.noisy.clear();
        self.counts = Counts::default();
        Ok(())
    }

    /// Root actions, rising. Empty once the game is over. The lists below are in the same order.
    pub fn root_actions(&self) -> &[u8] {
        &self.moves.actions[self.root_moves()]
    }

    /// Simulations through each root action. This is what a move is chosen from.
    pub fn root_visits(&self) -> impl Iterator<Item = u32> + '_ {
        self.moves.visits[self.root_moves()].iter().map(|&n| n as u32)
    }

    /// The network's policy, without noise. All 0 before the first simulation.
    pub fn root_priors(&self) -> &[f32] {
        &self.moves.priors[self.root_moves()]
    }

    /// Average value of each root action for the side to move, or NaN if it was never tried.
    pub fn root_values(&self) -> impl Iterator<Item = f32> + '_ {
        self.root_moves().map(|i| self.moves.totals[i] / self.moves.visits[i])
    }

    /// Average value of the root after search, for the side to move. `None` before any simulation.
    pub fn value(&self) -> Option<f32> {
        (self.visits > 0.0).then(|| self.total / self.visits)
    }

    /// The network's own value of the root, without search.
    pub fn network_value(&self) -> Option<f32> {
        self.nodes.first().filter(|n| n.state == State::Open).map(|n| n.value)
    }

    /// Bytes of memory held, used or not.
    pub fn memory(&self) -> usize {
        self.nodes.capacity() * size_of::<Node>() + self.moves.memory()
    }

    fn root_moves(&self) -> std::ops::Range<usize> {
        self.nodes.first().map_or(0..0, Node::moves)
    }

    fn add(&mut self, position: Position) -> u32 {
        let first = self.moves.actions.len();
        let count = self.moves.add(&position);
        self.nodes.push(Node { position, first: first as u32, count, state: State::New, value: 0.0, kept_by: UNTRIED });
        self.nodes.len() as u32 - 1
    }

    fn fresh_root(&mut self) {
        self.nodes.clear();
        self.moves.truncate(0);
        self.noisy.clear();
        self.counts = Counts::default();
        (self.visits, self.total) = (0.0, 0.0);
        if self.game.winner().is_none() {
            self.add(*self.game.position());
        }
    }

    /// Make `root` the new root: move it and everything below it to the front, in place and in the old order.
    fn keep(&mut self, root: u32) {
        let (mut nodes, mut moves) = (0, 0);
        self.nodes[root as usize].kept_by = 0; // any move will do; its child is overwritten below
        for old in root as usize..self.nodes.len() {
            let mut node = self.nodes[old];
            if node.kept_by == UNTRIED {
                continue;
            }
            if nodes > 0 {
                self.moves.children[node.kept_by as usize] = nodes as u32;
            }
            // Nodes and moves share one order, so this never overwrites what is still needed.
            self.moves.shift(node.moves(), moves);
            node.first = moves as u32;
            for index in node.moves() {
                let child = self.moves.children[index];
                if child < WON {
                    self.nodes[child as usize].kept_by = index as u32;
                }
            }
            node.kept_by = UNTRIED;
            self.nodes[nodes] = node;
            nodes += 1;
            moves += node.count as usize;
        }
        self.nodes.truncate(nodes);
        self.moves.truncate(moves);
    }

    /// Mix new noise into the clean policy of the root.
    fn draw_noise(&mut self) {
        let (range, weight) = (self.root_moves(), self.config.noise_weight);
        self.random.dirichlet(self.config.noise_alpha as f64, range.len(), &mut self.noisy);
        for (x, prior) in self.noisy.iter_mut().zip(&self.moves.priors[range]) {
            *x = (1.0 - weight) * prior + weight * *x;
        }
    }
}

impl Node {
    fn moves(&self) -> std::ops::Range<usize> {
        self.first as usize..self.first as usize + self.count as usize
    }
}

impl Moves {
    /// Add the legal actions of a position and return how many there are.
    fn add(&mut self, position: &Position) -> u8 {
        let first = self.actions.len();
        self.actions.extend(position.actions());
        let end = self.actions.len();
        self.priors.resize(end, 0.0);
        self.visits.resize(end, 0.0);
        self.totals.resize(end, 0.0);
        self.children.resize(end, UNTRIED);
        (end - first) as u8
    }

    fn shift(&mut self, from: std::ops::Range<usize>, to: usize) {
        self.priors.copy_within(from.clone(), to);
        self.visits.copy_within(from.clone(), to);
        self.totals.copy_within(from.clone(), to);
        self.children.copy_within(from.clone(), to);
        self.actions.copy_within(from, to);
    }

    fn truncate(&mut self, count: usize) {
        self.priors.truncate(count);
        self.visits.truncate(count);
        self.totals.truncate(count);
        self.children.truncate(count);
        self.actions.truncate(count);
    }

    fn memory(&self) -> usize {
        4 * (self.priors.capacity() + self.visits.capacity() + self.totals.capacity() + self.children.capacity())
            + self.actions.capacity()
    }
}

/// The move with the highest average value plus exploration bonus, `scale * prior / (1 + visits)`; the first of
/// them if several are equal. Untried moves have the value `untried`.
///
/// This runs once for every step of every walk. All scores first and then their maximum lets the compiler handle
/// several moves at once.
fn best(priors: &[f32], visits: &[f32], totals: &[f32], scale: f32, untried: f32) -> usize {
    const LANES: usize = 8;
    let count = priors.len();
    let mut scores = [f32::NEG_INFINITY; MAX_ACTIONS.next_multiple_of(LANES)];
    for (((score, prior), n), total) in scores.iter_mut().zip(priors).zip(visits).zip(totals) {
        let average = if *n > 0.0 { total / n } else { untried };
        *score = average + scale * prior / (1.0 + n);
    }
    let mut top = [f32::NEG_INFINITY; LANES];
    for chunk in scores[..count.next_multiple_of(LANES)].chunks_exact(LANES) {
        for (t, &s) in top.iter_mut().zip(chunk) {
            *t = if s > *t { s } else { *t };
        }
    }
    let top = top.into_iter().fold(f32::NEG_INFINITY, f32::max);
    scores[..count].iter().position(|&s| s == top).expect("scores are finite")
}

/// Turn raw network outputs into shares that add up to 1.
fn softmax(items: &mut [f32]) {
    let top = items.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
    let mut sum = 0.0;
    for x in items.iter_mut() {
        *x = (*x - top).exp(); // subtracting the largest first avoids overflow
        sum += *x;
    }
    items.iter_mut().for_each(|x| *x /= sum);
}

#[cfg(test)]
#[path = "mcts_tests.rs"]
mod tests;
