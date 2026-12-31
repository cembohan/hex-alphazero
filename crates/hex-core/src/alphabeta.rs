use crate::board::{cells, Board, Routes, Side};
use crate::game::Game;
use crate::position::{swap_action, Position};

/// Scores above this are certain wins and below its negative certain losses: `WIN` plus the actions of the
/// search depth that are left once the winning stone is down, so faster wins score higher.
pub const WIN: i32 = 1_000_000;

/// One stone of distance. More than the cells of any board, so that the tie-break never outweighs a stone.
const STONE: i32 = 128;

/// No score is this high.
const INFINITE: i32 = 2 * WIN;

/// The size of the table: 2 to this power.
const TABLE_BITS: u32 = 20;

/// Looks a fixed number of actions ahead (a swap is one too), assuming best play by both sides.
///
/// At the end of its view it counts how many stones each side still needs to connect: the opponent's number
/// minus the own one. Equal numbers are split by who has more cells to choose from on its shortest ways.
///
/// Of several best actions it takes the most central, so the choice depends on nothing but position and depth.
/// The table and the shortcuts below only save time; `tests` compares them with a plain search.
pub struct AlphaBeta {
    pub depth: u8,
    /// Positions looked at in the last search.
    pub nodes: u64,
    table: Vec<Entry>,
    /// All cells, the most central first; for the board size `order_size`.
    order: Vec<u8>,
    order_size: u8,
}

/// The result of a search.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Found {
    pub action: u8,
    /// For the player to move.
    pub score: i32,
}

/// A position searched before.
#[derive(Clone, Copy, Default)]
struct Entry {
    hash: u64,
    score: i32,
    /// Depth it was searched to; 0 marks an unused entry.
    depth: u8,
    bound: Bound,
    /// The best action, to be tried first next time.
    action: u8,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Bound {
    #[default]
    Exact,
    AtLeast,
    AtMost,
}

fn hash(p: &Position) -> u64 {
    // The first number must not be small, or it could be mistaken for a stone.
    let mut h = (1 + p.side as u64 + 2 * p.swap_open() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for bits in p.board.stones {
        for half in [bits as u64, (bits >> 64) as u64] {
            h = (h ^ half).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^= h >> 32;
        }
    }
    h
}

/// How far a side is from connecting. Low is good.
fn need(routes: Routes) -> i32 {
    STONE * routes.distance as i32 - routes.cells.count_ones() as i32
}

/// The value of a position nobody has won, for the side to move.
fn evaluate(board: &Board, side: Side) -> i32 {
    need(board.routes(side.other())) - need(board.routes(side))
}

impl AlphaBeta {
    pub fn new(depth: u8) -> Self {
        assert!(depth >= 1, "depth must be at least 1");
        AlphaBeta { depth, nodes: 0, table: Vec::new(), order: Vec::new(), order_size: 0 }
    }

    /// Find the best action. The game must not be over.
    pub fn search(&mut self, game: &Game) -> Found {
        assert!(game.winner().is_none(), "the game is over");
        let root = *game.position();
        let size = root.board.size();
        if self.order_size != size {
            let away = |line: u8| (2 * line as i32 + 1 - size as i32).abs(); // twice the distance to the middle
            self.order = (0..size * size).collect();
            self.order.sort_by_key(|&x| away(x / size) + away(x % size)); // stable, so equals stay in rising order
            self.order_size = size;
        }
        // Start empty, so that the work done doesn't depend on earlier searches either.
        self.table.clear();
        self.table.resize(1 << TABLE_BITS.min(4 * self.depth as u32), Entry::default());
        self.nodes = 0;

        // The shallower searches fill the table with good first moves, which saves more than they cost.
        let mut found = Found { action: 0, score: 0 };
        for depth in (2 - self.depth % 2..=self.depth).step_by(2) {
            found = self.search_root(&root, depth, found.action);
        }
        found
    }

    fn search_root(&mut self, root: &Position, depth: u8, first: u8) -> Found {
        self.nodes += 1;
        let mut actions: Vec<u8> = self.order.iter().copied().filter(|&x| root.is_legal(x)).collect();
        if root.swap_legal() {
            actions.push(swap_action(root.board.size()));
        }
        let mut ranked: Vec<(usize, u8)> = actions.into_iter().enumerate().collect();
        ranked.sort_by_key(|&(_, action)| action != first);
        let (mut best, mut best_rank) = (Found { action: 0, score: -INFINITE }, usize::MAX);
        for (rank, action) in ranked {
            // An equal score matters only if this action is the more central one.
            let enough = if rank < best_rank { best.score - 1 } else { best.score };
            let score = self.after(root, action, depth, enough, INFINITE);
            if score > enough {
                (best, best_rank) = (Found { action, score }, rank);
            }
        }
        best
    }

    /// Score an action for its player.
    fn after(&mut self, p: &Position, action: u8, depth: u8, alpha: i32, beta: i32) -> i32 {
        let mut next = *p;
        if next.apply(action) {
            return WIN + depth as i32 - 1;
        }
        -self.visit(&next, depth - 1, -beta, -alpha)
    }

    /// Score a position nobody has won for the side to move. Exact between `alpha` and `beta`; otherwise only
    /// a bound on that side.
    fn visit(&mut self, p: &Position, depth: u8, mut alpha: i32, beta: i32) -> i32 {
        self.nodes += 1;
        if depth == 0 {
            return evaluate(&p.board, p.side);
        }
        let (own, other) = (p.board.routes(p.side), p.board.routes(p.side.other()));
        if own.distance == 1 {
            return WIN + depth as i32 - 1;
        }
        if depth == 1 {
            return self.last_action(p, own, other, alpha, beta);
        }
        let mut vacant = p.board.vacant();
        if other.distance == 1 {
            // Every other move loses next turn, which is the worst there is.
            if other.cells.count_ones() > 1 {
                return -(WIN + depth as i32 - 2);
            }
            vacant = other.cells;
        }

        let hash = hash(p);
        let place = hash as usize & (self.table.len() - 1);
        let known = self.table[place];
        let mut first = u8::MAX;
        if known.hash == hash && known.depth > 0 {
            // Only the same depth counts: a deeper result would be better, but not that of a fixed depth.
            let usable = match known.bound {
                Bound::Exact => true,
                Bound::AtLeast => known.score >= beta,
                Bound::AtMost => known.score <= alpha,
            };
            if known.depth == depth && usable {
                return known.score;
            }
            first = known.action;
        }

        // Cells on both sides' shortest ways first, then on one side's, then the rest.
        let groups = [own.cells & other.cells, own.cells ^ other.cells, !(own.cells | other.cells)];
        let mut actions = [0u8; 128];
        let mut count = 0;
        let mut add = |action| {
            actions[count] = action;
            count += 1;
        };
        if first != u8::MAX {
            add(first);
        }
        for group in groups.map(|group| group & vacant).into_iter().filter(|&group| group != 0) {
            for &cell in &self.order {
                if group >> cell & 1 == 1 && cell != first {
                    add(cell);
                }
            }
        }
        let swap = swap_action(p.board.size());
        if p.swap_legal() && first != swap {
            add(swap);
        }

        let (start, mut best, mut chosen) = (alpha, -INFINITE, 0);
        for (i, &action) in actions[..count].iter().enumerate() {
            // The first action is probably the best, so ask of the others only whether they beat it.
            let mut score = self.after(p, action, depth, alpha, if i == 0 { beta } else { alpha + 1 });
            if i > 0 && score > alpha && score < beta {
                score = self.after(p, action, depth, alpha, beta);
            }
            if score > best {
                (best, chosen) = (score, action);
                alpha = alpha.max(score);
                if alpha >= beta {
                    break; // the opponent already has something better elsewhere
                }
            }
        }
        let bound = if best >= beta {
            Bound::AtLeast
        } else if best <= start {
            Bound::AtMost
        } else {
            Bound::Exact
        };
        self.table[place] = Entry { hash, score: best, depth, bound, action: chosen };
        best
    }

    /// `visit` with one action left, when that can't win. Knowing both sides' shortest ways beforehand settles
    /// most actions without trying them: a stone shortens the own way by 1, and only on `own.cells`; it
    /// lengthens the opponent's only on `other.cells`.
    fn last_action(&mut self, p: &Position, own: Routes, other: Routes, mut alpha: i32, beta: i32) -> i32 {
        let vacant = p.board.vacant();
        let mut best = -INFINITE;
        if p.swap_legal() {
            best = self.after(p, swap_action(p.board.size()), 1, alpha, beta);
            alpha = alpha.max(best);
        }
        let (mine, theirs) = (own.cells, other.cells);
        for group in [mine & theirs, theirs & !mine, mine & !theirs, vacant & !mine & !theirs] {
            // The least the side could need afterwards: a stone less at best, and all vacant cells to choose from.
            let closer = STONE * (group & mine != 0) as i32;
            let least = STONE * own.distance as i32 - closer - vacant.count_ones() as i32;
            for cell in cells(group) {
                if alpha >= beta {
                    return best;
                }
                let mut board = p.board;
                board.stones[p.side as usize] |= 1 << cell;
                let blocked = group & theirs != 0;
                let their_need = need(if blocked { board.routes(p.side.other()) } else { other });
                let mut score = their_need - least;
                if score > alpha {
                    self.nodes += 1;
                    score = their_need - need(board.routes(p.side));
                }
                best = best.max(score);
                alpha = alpha.max(score);
                if !blocked && their_need - least <= alpha {
                    break; // the limit is the same for all of this group
                }
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Random;

    /// Every line to the end, nothing skipped. Returns the score and the first best action in `order`.
    fn plain(p: &Position, depth: u8, order: &[u8]) -> (i32, u8) {
        if depth == 0 {
            return (evaluate(&p.board, p.side), 0);
        }
        let mut best = (-INFINITE, 0);
        for action in order.iter().copied().chain([swap_action(p.board.size())]).filter(|&a| p.is_legal(a)) {
            let mut next = *p;
            let won = next.apply(action);
            let score = if won { WIN + depth as i32 - 1 } else { -plain(&next, depth - 1, order).0 };
            if score > best.0 {
                best = (score, action);
            }
        }
        best
    }

    fn random_game(size: u8, stones: usize, rng: &mut Random) -> Game {
        loop {
            let mut g = Game::new(size, rng.below(2) == 0);
            while g.history().len() < stones && g.winner().is_none() {
                let actions = g.actions();
                g.play(actions[rng.below(actions.len())]).unwrap();
            }
            if g.winner().is_none() {
                return g;
            }
        }
    }

    #[test]
    fn agrees_with_a_plain_search() {
        let mut rng = Random::new(1);
        // Board size, depth, stones at least, positions. Plain search needs small boards or few empty cells.
        for (size, depth, stones, count) in
            [(3, 1, 0, 50), (3, 2, 0, 50), (3, 3, 0, 50), (3, 4, 0, 50), (3, 5, 0, 30), (3, 6, 0, 10), (3, 8, 2, 20),
             (4, 2, 0, 50), (4, 3, 0, 50), (4, 4, 0, 20), (4, 5, 6, 20), (4, 6, 7, 20), (4, 8, 8, 20),
             (5, 1, 0, 50), (5, 2, 0, 50), (5, 3, 0, 30), (5, 4, 10, 20), (5, 6, 15, 10),
             (7, 1, 0, 50), (7, 2, 0, 50), (7, 3, 20, 10), (7, 4, 30, 10),
             (8, 2, 0, 20), (9, 1, 0, 30), (9, 2, 0, 10), (11, 1, 0, 20)]
        {
            for i in 0..count {
                let most = if size == 3 { 3 } else { size as usize * size as usize * 3 / 4 - stones };
                let g = random_game(size, stones + i % most, &mut rng);
                let mut bot = AlphaBeta::new(depth);
                let found = bot.search(&g);
                assert_eq!((found.score, found.action), plain(g.position(), depth, &bot.order), "depth {depth} {g:?}");
                assert_eq!(bot.search(&g), found);
            }
        }
    }
}
