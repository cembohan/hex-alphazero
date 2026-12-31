use crate::board::{cells, Board, Side};

/// The action number of swap: one past the last cell.
pub fn swap_action(size: u8) -> u8 {
    size * size
}

/// Everything needed to know the legal actions.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Position {
    pub board: Board,
    /// The colour to move.
    pub side: Side,
    /// True from an empty board with the swap rule on until the second action has been played.
    swap_open: bool,
}

impl Position {
    /// The empty board, Red to move.
    pub fn new(size: u8, swap_rule: bool) -> Self {
        Position { board: Board::empty(size), side: Side::Red, swap_open: swap_rule }
    }

    /// Any stones, in any numbers, with swap off.
    pub fn from_stones(size: u8, red: u128, blue: u128, side: Side) -> Result<Self, String> {
        let mut board = Board::empty(size);
        if red & blue != 0 || (red | blue) & !board.mask() != 0 {
            return Err("overlapping or off-board stones".into());
        }
        board.stones = [red, blue];
        Ok(Position { board, side, swap_open: false })
    }

    pub fn swap_legal(&self) -> bool {
        self.swap_open && self.board.occupied() != 0
    }

    /// Will swap be legal now or after the next action?
    pub fn swap_open(&self) -> bool {
        self.swap_open
    }

    /// The legal actions, rising, assuming that nobody has won yet.
    pub fn actions(&self) -> impl Iterator<Item = u8> {
        cells(self.board.vacant()).chain(self.swap_legal().then_some(swap_action(self.board.size())))
    }

    pub fn is_legal(&self, action: u8) -> bool {
        if action < self.board.num_cells() {
            self.board.occupied() >> action & 1 == 0
        } else {
            action == swap_action(self.board.size()) && self.swap_legal()
        }
    }

    /// Apply a legal action and pass the turn to the other player. Returns true if it won the game for
    /// whoever played it. Legality is NOT checked here; `Game::play` checks it.
    pub fn apply(&mut self, action: u8) -> bool {
        debug_assert!(self.is_legal(action));
        if action == swap_action(self.board.size()) {
            // The players exchange colours and the stone stays. The other player now has Blue, whose
            // turn it still is, so only the right to swap changes.
            self.swap_open = false;
            return false;
        }
        self.swap_open &= self.board.occupied() == 0;
        let side = self.side;
        self.board.stones[side as usize] |= 1 << action;
        self.side = side.other();
        self.board.connected_by(side, action)
    }

    /// Mirrored along the main diagonal with the colours exchanged: the same game for the player to move.
    pub fn mirrored(&self) -> Self {
        Position { board: self.board.mirrored(), side: self.side.other(), ..*self }
    }

    /// Turned by 180 degrees: also the same game.
    pub fn rotated(&self) -> Self {
        Position { board: self.board.rotated(), ..*self }
    }

    /// The same for all positions that are equal after turning the board 180 degrees, or after mirroring
    /// it along the diagonal and exchanging the colours. Different for all others, sizes included.
    pub fn key(&self) -> [u128; 2] {
        // Seen by the side to move, both colours look alike, which leaves only the rotation.
        let seen = if self.side == Side::Red { self.board } else { self.board.mirrored() };
        let mut key = seen.stones.min(seen.rotated().stones);
        // The largest board uses 121 bits, so the rest fits above it.
        key[0] |= (self.board.size() as u128) << 121 | (self.swap_open as u128) << 125;
        key
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Random;
    use std::collections::HashSet;

    #[test]
    fn swap_is_legal_only_as_the_second_action() {
        for n in 3..=11 {
            let swap = swap_action(n);
            for rule in [true, false] {
                let mut p = Position::new(n, rule);
                assert!(!p.is_legal(swap) && p.actions().count() == swap as usize); // action 1
                p.apply(0);
                assert_eq!(p.is_legal(swap), rule); // action 2
                assert_eq!(p.actions().last() == Some(swap), rule);
                let mut placed = p;
                placed.apply(1);
                assert!(!placed.is_legal(swap)); // action 3 after a stone
                if rule {
                    p.apply(swap);
                    assert!(!p.is_legal(swap) && p.actions().count() == swap as usize - 1); // and after a swap
                }
            }
            assert!(!Position::from_stones(n, 1, 0, Side::Blue).unwrap().is_legal(swap));
            assert!(!Position::new(n, true).is_legal(swap + 1));
        }
    }

    #[test]
    fn swap_leaves_the_stone_and_blue_moves_next() {
        let mut p = Position::new(5, true);
        p.apply(7);
        let before = p;
        assert!(!p.apply(25));
        assert_eq!((p.board, p.side), (before.board, Side::Blue));
        assert_eq!(p, Position::from_stones(5, 1 << 7, 0, Side::Blue).unwrap());
    }

    #[test]
    fn keys_join_exactly_the_symmetric_positions() {
        // On 3 x 3, count classes of all positions by brute force and compare with the number of keys.
        let (mut keys, mut classes, mut total) = (HashSet::new(), HashSet::new(), 0);
        for red in 0..512u128 {
            for blue in (0..512).filter(|blue| red & blue == 0) {
                for side in [Side::Red, Side::Blue] {
                    let p = Position::from_stones(3, red, blue, side).unwrap();
                    let same = [p, p.rotated(), p.mirrored(), p.mirrored().rotated()];
                    assert!(same.iter().all(|q| q.key() == p.key()));
                    classes.insert(same.map(|q| (q.board.stones, q.side as u8)).into_iter().min());
                    keys.insert(p.key());
                    total += 1;
                }
            }
        }
        assert_eq!(total, 2 * 3usize.pow(9));
        assert_eq!(keys.len(), classes.len());
    }

    #[test]
    fn keys_tell_sizes_and_swap_apart() {
        let mut keys = HashSet::new();
        for n in 3..=11 {
            for rule in [true, false] {
                let mut p = Position::new(n, rule);
                keys.insert(p.key());
                p.apply(n * n - 1); // the highest bit must not run into the extra ones
                keys.insert(p.key());
            }
        }
        assert_eq!(keys.len(), 9 * 4);
    }

    #[test]
    fn apply_reports_the_win_at_once() {
        let mut rng = Random::new(3);
        for n in 3..=11 {
            for _ in 0..200 {
                let mut p = Position::new(n, true);
                loop {
                    let actions: Vec<u8> = p.actions().collect();
                    let won = p.apply(actions[rng.below(actions.len())]);
                    assert_eq!(won, p.board.connected(Side::Red) || p.board.connected(Side::Blue));
                    if won {
                        break;
                    }
                }
            }
        }
    }
}
