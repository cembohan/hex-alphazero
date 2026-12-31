//! The algorithm of a student team's agent (Group8 of the course tournament), rebuilt for speed. It is a measuring
//! tool, so it must play like the original, weaknesses included: don't improve it.
//!
//! Tree search (MCTS) with RAVE: a move also gets credit when it was played later in a playout. Only one thing
//! differs on purpose: a fixed number of playouts replaces the clock.
use crate::board::{cells, Board, Side, MAX_SIZE};
use crate::game::Game;
use crate::position::swap_action;
use crate::random::Random;

/// How slowly RAVE's influence fades as a move collects visits of its own.
const RAVE_K: f64 = 300.0;
/// Weight of the exploration term.
const EXPLORE: f64 = 0.8;
/// A playout move is the best of this many random cells...
const SAMPLE: usize = 5;
/// ... in this many out of 10 cases, and otherwise just a random cell.
const GREEDY_TENTHS: usize = 7;

const CELLS: usize = MAX_SIZE as usize * MAX_SIZE as usize;
/// Stands in for every neighbour beyond the edge, so that each cell has exactly 6.
const OUTSIDE: usize = CELLS;

const VACANT: u8 = 2;
const NO_CELL: u8 = 3;

/// What the search found.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub action: u8,
    /// Share of playouts won by the chosen move; `None` if a fixed rule (swap, win, block) decided.
    pub value: Option<f64>,
    /// Playouts through each cell. They add up to the work done, which is 0 if a fixed rule decided.
    pub visits: Vec<u32>,
}

/// A move in the tree, stored with its siblings.
#[derive(Clone, Copy, Debug, Default)]
struct Slot {
    visits: u32,
    /// Won by the player of this move.
    wins: u32,
    /// Playouts from here or below in which the same player used this cell later on.
    rave_visits: u32,
    rave_wins: u32,
    /// After 1 visit: where `firsts` holds its playout. After more: its `Node`. Or `FINISHED`.
    next: u32,
    cell: u8,
}

/// The move wins on the spot.
const FINISHED: u32 = u32::MAX;

/// A position in the tree that has been visited at least twice.
#[derive(Clone, Copy)]
struct Node {
    /// Its moves are `slots[first..first + moves]`, in random order.
    first: u32,
    moves: u8,
    /// How many of them have been tried. All must be before the search goes deeper.
    tried: u8,
}

/// The tables below depend only on the board size.
struct Geometry {
    size: u8,
    around: [[u8; 6]; CELLS],
    /// Which of its two edges a side touches from a cell, as bits 1 and 2.
    edges: [[u8; CELLS]; 2],
}

impl Geometry {
    fn new(size: u8) -> Self {
        let mut g = Geometry { size, around: [[OUTSIDE as u8; 6]; CELLS], edges: [[0; CELLS]; 2] };
        let board = Board::empty(size);
        for cell in 0..board.num_cells() {
            for (slot, next) in g.around[cell as usize].iter_mut().zip(cells(board.neighbours(cell))) {
                *slot = next;
            }
            for side in [Side::Red, Side::Blue] {
                let [from, to] = board.edges(side).map(|edge| (edge >> cell & 1) as u8);
                g.edges[side as usize][cell as usize] = from | to << 1;
            }
        }
        g
    }
}

/// A board made for playouts: groups are merged as stones arrive, and scores are kept up to date.
#[derive(Clone)]
struct Playout {
    /// The original's heuristic score of each cell, doubled to make it whole: Red's in the low byte and
    /// Blue's in the high byte.
    scores: [u16; CELLS + 1],
    colours: [u8; CELLS + 1],
    /// Leads from a stone towards the stone that represents its group.
    parents: [u8; CELLS],
    /// For that stone: which edges the group touches.
    touches: [u8; CELLS],
}

impl Playout {
    fn new(g: &Geometry, board: &Board) -> Self {
        let mut p = Playout {
            scores: [0; CELLS + 1],
            colours: [NO_CELL; CELLS + 1],
            parents: [0; CELLS],
            touches: [0; CELLS],
        };
        let n = g.size as i32;
        for cell in 0..board.num_cells() as usize {
            let (r, c) = (cell as i32 / n, cell as i32 % n);
            // Twice 1.5 * (n - distance to the centre), plus twice 2 on an edge the side must reach.
            let central = 3 * n - 3 * ((2 * r - n + 1).abs() + (2 * c - n + 1).abs()) / 2;
            let [red, blue] = [0, 1].map(|side| central as u16 + if g.edges[side][cell] != 0 { 4 } else { 0 });
            p.scores[cell] = red | blue << 8;
            p.colours[cell] = VACANT;
        }
        for side in [Side::Red, Side::Blue] {
            for cell in cells(board.stones[side as usize]) {
                p.place(g, cell as usize, side);
            }
        }
        p
    }

    fn score(&self, cell: usize, side: Side) -> u8 {
        (self.scores[cell] >> (8 * side as u8)) as u8
    }

    fn root(&mut self, mut stone: u8) -> u8 {
        while self.parents[stone as usize] != stone {
            let above = self.parents[self.parents[stone as usize] as usize];
            self.parents[stone as usize] = above; // shorten the way for next time
            stone = above;
        }
        stone
    }

    /// Place a stone. Returns true if it connects the side's edges.
    #[inline]
    fn place(&mut self, g: &Geometry, cell: usize, side: Side) -> bool {
        // Next to a cell, an own stone is worth 2 points and the opponent's 1 (doubled here).
        let worth = if side == Side::Red { 4 | 2 << 8 } else { 2 | 4 << 8 };
        self.colours[cell] = side as u8;
        self.parents[cell] = cell as u8;
        let mut touches = g.edges[side as usize][cell];
        for next in g.around[cell] {
            // Only the cell outside the board can overflow, and nobody reads that one.
            self.scores[next as usize] = self.scores[next as usize].wrapping_add(worth);
            if self.colours[next as usize] == side as u8 {
                let root = self.root(next);
                touches |= self.touches[root as usize];
                self.parents[root as usize] = cell as u8;
            }
        }
        self.touches[cell] = touches;
        touches == 3
    }
}

/// Split a whole number from 0 to `count - 1` off a random word. Several small ones fit in one word.
#[inline]
fn draw(word: &mut u64, count: usize) -> usize {
    let product = *word as u128 * count as u128;
    *word = product as u64;
    (product >> 64) as usize
}

/// The cells each side used in a playout.
struct Moves {
    cells: [[u8; CELLS]; 2],
    count: [usize; 2],
}

impl Moves {
    fn of(&self, side: Side) -> &[u8] {
        &self.cells[side as usize][..self.count[side as usize]]
    }
}

/// Play until somebody wins, noting the moves.
fn play_out(g: &Geometry, p: &mut Playout, vacant: u128, mut side: Side, rng: &mut Random, moves: &mut Moves) -> Side {
    let (mut free, mut left) = ([0u8; CELLS], 0);
    for cell in cells(vacant) {
        free[left] = cell;
        left += 1;
    }
    loop {
        let mut word = rng.next();
        let chosen = if draw(&mut word, 10) < GREEDY_TENTHS {
            let mut best = 0;
            for i in 0..SAMPLE.min(left) {
                free.swap(i, i + draw(&mut word, left - i));
                // The first of equals wins, and they come in random order. Comparing score and place as one
                // number avoids a branch the processor can't predict.
                best = best.max((p.score(free[i] as usize, side) as usize) << 8 | (SAMPLE - i));
            }
            SAMPLE - (best & 0xFF)
        } else {
            draw(&mut word, left)
        };
        let cell = free[chosen];
        left -= 1;
        free[chosen] = free[left];
        moves.cells[side as usize][moves.count[side as usize]] = cell;
        moves.count[side as usize] += 1;
        if p.place(g, cell as usize, side) {
            return side; // a full board always has a winner, so `left` can't run out first
        }
        side = side.other();
    }
}

/// The parts of the selection formula that depend only on a move's visits, worked out in advance.
#[derive(Clone, Copy)]
struct Weights {
    explore: f64,
    /// RAVE's part of the score.
    beta: f64,
    /// 1 / visits.
    share: f64,
}

impl Weights {
    fn new(visits: u32) -> Self {
        let n = visits as f64;
        Weights { explore: EXPLORE * (2.0 / n).sqrt(), beta: (RAVE_K / (3.0 * n + RAVE_K)).sqrt(), share: 1.0 / n }
    }
}

/// The move to follow from a position with `visits` playouts: the first with the highest score. Every move must
/// have been visited.
fn select(slots: &[Slot], visits: u32, weights: &[Weights]) -> usize {
    let growth = (visits as f64).ln().sqrt();
    let (mut best, mut chosen) = (-1.0, 0);
    for (i, s) in slots.iter().enumerate() {
        let w = &weights[s.visits as usize];
        let mut score = s.wins as f64 * w.share + w.explore * growth;
        if s.rave_visits > 0 {
            score = (1.0 - w.beta) * score + w.beta * (s.rave_wins as f64 / s.rave_visits as f64);
        }
        if score > best {
            (best, chosen) = (score, i);
        }
    }
    chosen
}

/// `select` on plain numbers, to compare it with the original: each move is (visits, wins, RAVE visits, RAVE wins).
pub fn select_from(moves: &[[u32; 4]], visits: u32) -> usize {
    let slots: Vec<Slot> = moves
        .iter()
        .map(|&[visits, wins, rave_visits, rave_wins]| Slot { visits, wins, rave_visits, rave_wins, ..Slot::default() })
        .collect();
    let weights: Vec<Weights> = (0..=visits).map(Weights::new).collect();
    select(&slots, visits, &weights)
}

/// The original's heuristic score of a cell for a side, also for comparing.
pub fn cell_score(board: &Board, side: Side, cell: u8) -> f64 {
    assert!(cell < board.num_cells());
    Playout::new(&Geometry::new(board.size()), board).score(cell as usize, side) as f64 / 2.0
}

/// Swap if the opponent's only stone is on the centre or next to it.
fn wants_swap(board: &Board) -> bool {
    let middle = (board.size() - 1) / 2;
    let centre = middle * board.size() + middle;
    (board.neighbours(centre) | 1 << centre) & board.occupied() != 0
}

/// The lowest cell that wins at once for `side`.
fn winning_cell(board: &Board, side: Side) -> Option<u8> {
    cells(board.vacant()).find(|&cell| {
        let mut after = *board;
        after.stones[side as usize] |= 1 << cell;
        after.connected_by(side, cell)
    })
}

/// The player. Its random numbers run on from move to move, so the same seed and the same positions in the same
/// order always give the same moves.
pub struct G8 {
    pub playouts: u32,
    rng: Random,
    /// By number of visits.
    weights: Vec<Weights>,
    // The tree, emptied for every move. It stays here only so that its memory is reused.
    nodes: Vec<Node>,
    slots: Vec<Slot>,
    /// For each node and cell: which of the node's moves it is.
    places: Vec<u8>,
    /// Moves with a single visit: the cells the next player used in that playout. Most moves never get a second
    /// visit, and this is far smaller than a node.
    firsts: Vec<u128>,
}

impl G8 {
    pub fn new(playouts: u32, seed: u64) -> Self {
        assert!(playouts >= 1, "needs at least 1 playout");
        let (nodes, slots, places, firsts) = Default::default();
        let weights = (0..=playouts).map(Weights::new).collect();
        G8 { playouts, rng: Random::new(seed), weights, nodes, slots, places, firsts }
    }

    /// Choose an action. The game must not be over.
    pub fn search(&mut self, game: &Game) -> Choice {
        assert!(game.winner().is_none(), "the game is over");
        let position = game.position();
        let (board, side) = (&position.board, position.side);
        let fixed = |action| Choice { action, value: None, visits: vec![0; board.num_cells() as usize] };
        if position.swap_legal() && wants_swap(board) {
            return fixed(swap_action(board.size()));
        }
        // With several threats to block it is lost anyway. The original then takes whichever its hash set lists first.
        if let Some(cell) = winning_cell(board, side).or_else(|| winning_cell(board, side.other())) {
            return fixed(cell);
        }
        self.grow(board, side);
        let mut choice = fixed(0);
        let mut most = 0;
        for s in &self.slots[..self.nodes[0].tried as usize] {
            choice.visits[s.cell as usize] = s.visits;
            if s.visits > most {
                most = s.visits;
                (choice.action, choice.value) = (s.cell, Some(s.wins as f64 / s.visits as f64));
            }
        }
        choice
    }

    /// Build the tree for one move.
    fn grow(&mut self, board: &Board, side: Side) {
        let g = Geometry::new(board.size());
        let start = Playout::new(&g, board);
        let num_cells = board.num_cells() as usize;
        self.nodes.clear();
        self.slots.clear();
        self.places.clear();
        self.firsts.clear();
        self.add_node(num_cells, board.vacant());
        let mut path: Vec<(u32, u32)> = Vec::new(); // nodes passed, and the slot chosen in each
        let mut moves = Moves { cells: [[0; CELLS]; 2], count: [0; 2] };

        for done in 0..self.playouts {
            let (mut p, mut vacant, mut mover) = (start.clone(), board.vacant(), side);
            let (mut at, mut visits) = (0, done);
            path.clear();
            moves.count = [0; 2];
            let winner = loop {
                let node = &mut self.nodes[at as usize];
                let is_new = node.tried < node.moves;
                let chosen = if is_new {
                    node.tried += 1; // the moves are in random order, so the next one is a random one
                    node.first + node.tried as u32 - 1
                } else {
                    let first = node.first as usize;
                    node.first + select(&self.slots[first..first + node.moves as usize], visits, &self.weights) as u32
                };
                path.push((at, chosen));
                let slot = self.slots[chosen as usize];
                if slot.next == FINISHED && !is_new {
                    break mover;
                }
                vacant &= !(1 << slot.cell);
                let won = p.place(&g, slot.cell as usize, mover);
                if is_new {
                    if won {
                        self.slots[chosen as usize].next = FINISHED;
                        break mover;
                    }
                    let next = mover.other();
                    let winner = play_out(&g, &mut p, vacant, next, &mut self.rng, &mut moves);
                    self.slots[chosen as usize].next = self.firsts.len() as u32;
                    self.firsts.push(moves.of(next).iter().fold(0, |bits, &cell| bits | 1 << cell));
                    break winner;
                }
                if slot.visits == 1 {
                    // The second visit: make it a node, starting with what its first playout showed.
                    let used = self.firsts[slot.next as usize];
                    let node = self.add_node(num_cells, vacant);
                    self.slots[chosen as usize].next = node;
                    self.credit(node, num_cells, cells(used), slot.wins == 0);
                }
                at = self.slots[chosen as usize].next;
                visits = slot.visits;
                mover = mover.other();
            };

            let mut mover = side;
            for &(node, chosen) in &path {
                let slot = &mut self.slots[chosen as usize];
                slot.visits += 1;
                slot.wins += (winner == mover) as u32;
                self.credit(node, num_cells, moves.of(mover).iter().copied(), winner == mover);
                mover = mover.other();
            }
        }
    }

    /// Count a playout for the moves the player to move at `node` made in it.
    #[inline]
    fn credit(&mut self, node: u32, num_cells: usize, used: impl Iterator<Item = u8>, won: bool) {
        let first = self.nodes[node as usize].first as usize;
        let places = &self.places[node as usize * num_cells..][..num_cells];
        let slots = &mut self.slots[first..];
        for cell in used {
            let slot = &mut slots[places[cell as usize] as usize];
            slot.rave_visits += 1;
            slot.rave_wins += won as u32;
        }
    }

    /// Add a position with these vacant cells, its moves shuffled.
    fn add_node(&mut self, num_cells: usize, vacant: u128) -> u32 {
        let first = self.slots.len();
        self.slots.extend(cells(vacant).map(|cell| Slot { cell, ..Slot::default() }));
        let slots = &mut self.slots[first..];
        let at = self.places.len();
        self.places.resize(at + num_cells, 0);
        for i in 0..slots.len() {
            slots.swap(i, i + self.rng.below(slots.len() - i));
            self.places[at + slots[i].cell as usize] = i as u8;
        }
        self.nodes.push(Node { first: first as u32, moves: slots.len() as u8, tried: 0 });
        self.nodes.len() as u32 - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(size: u8, swap: bool, actions: &[u8]) -> Game {
        let mut g = Game::new(size, swap);
        actions.iter().for_each(|&a| g.play(a).unwrap());
        g
    }

    #[test]
    fn a_seed_fixes_the_moves_and_every_playout_is_counted() {
        for size in [3, 7, 11] {
            let games = [game(size, false, &[]), game(size, false, &[0, 5])];
            let run = |seed| {
                let mut bot = G8::new(500, seed);
                games.each_ref().map(|g| bot.search(g))
            };
            let first = run(1);
            assert_eq!(first, run(1));
            assert!(size == 3 || first != run(2));
            for c in &first {
                assert_eq!(c.visits.iter().sum::<u32>(), 500);
                assert_eq!(c.visits.iter().max(), Some(&c.visits[c.action as usize]));
            }
        }
    }

    /// Groups, wins and scores kept up to date during playouts, against the same worked out from scratch.
    #[test]
    fn playouts_keep_the_board_right() {
        let mut rng = Random::new(1);
        for size in 3..=11 {
            let g = Geometry::new(size);
            for _ in 0..100 {
                let (mut board, mut side) = (Board::empty(size), Side::Red);
                let mut p = Playout::new(&g, &board);
                loop {
                    let free: Vec<u8> = cells(board.vacant()).collect();
                    let cell = free[rng.below(free.len())];
                    board.stones[side as usize] |= 1 << cell;
                    let won = p.place(&g, cell as usize, side);
                    assert_eq!(won, board.connected(side));
                    let fresh = Playout::new(&g, &board);
                    let n = board.num_cells() as usize;
                    assert_eq!((&p.scores[..n], &p.colours[..n]), (&fresh.scores[..n], &fresh.colours[..n]));
                    if won {
                        break;
                    }
                    side = side.other();
                }
            }
        }
    }

    #[test]
    fn draws_are_even() {
        let (mut rng, mut seen) = (Random::new(2), [[0; 7]; 3]);
        for _ in 0..70_000 {
            let mut word = rng.next();
            seen.iter_mut().for_each(|s| s[draw(&mut word, 7)] += 1);
        }
        assert!(seen.iter().flatten().all(|&n| (9_500..10_500).contains(&n)), "{seen:?}"); // 5 standard deviations
    }
}
