use crate::board::{cells, Board, Side};
use crate::position::Position;

/// The network's input: 5 planes of size x size, all seen by the side to move, which always connects the
/// top row to the bottom row. For Blue the board is mirrored along the main diagonal, (r, c) to (c, r).
/// This list is the ONLY place that defines the layout.
///
/// | Plane | Contents |
/// |---|---|
/// | 0, 1 | my stones, opponent's stones |
/// | 2 | my two edges: the top and bottom row |
/// | 3 | the opponent's two edges: the first and last column |
/// | 4 | 1 on the whole board if swap is legal now |
///
/// The policy output has `size * size + 1` numbers in the same view, the last one for swap:
/// see [`view_action`].
pub const NUM_PLANES: usize = 5;

/// Numbers per position: planes x rows x columns, in that order.
pub fn input_size(size: u8) -> usize {
    NUM_PLANES * size as usize * size as usize
}

/// Write the planes for one position into `out`, which must hold `input_size` numbers.
pub fn encode(position: &Position, out: &mut [f32]) {
    encode_parts(&position.board, position.side, position.swap_legal(), out);
}

/// The same for a position that was saved as its parts.
pub fn encode_parts(board: &Board, side: Side, swap_legal: bool, out: &mut [f32]) {
    let (size, area) = (board.size(), board.num_cells() as usize);
    assert_eq!(out.len(), input_size(size));
    out.fill(0.0);
    for (plane, owner) in [side, side.other()].into_iter().enumerate() {
        for cell in cells(board.stones[owner as usize]) {
            out[plane * area + view_action(size, side, cell) as usize] = 1.0;
        }
        // In this view I am always "Red", so the edges need no mirroring.
        let [from, to] = board.edges([Side::Red, Side::Blue][plane]);
        for cell in cells(from | to) {
            out[(2 + plane) * area + cell as usize] = 1.0;
        }
    }
    if swap_legal {
        out[4 * area..].fill(1.0);
    }
}

/// From the real board to the view of `side`, or back: it is its own inverse. Swap stays swap.
pub fn view_action(size: u8, side: Side, action: u8) -> u8 {
    if side == Side::Red || action >= size * size {
        action
    } else {
        action % size * size + action / size
    }
}

/// The same action after turning the board 180 degrees. Swap stays swap.
pub fn rotate_action(size: u8, action: u8) -> u8 {
    if action >= size * size {
        action
    } else {
        size * size - 1 - action
    }
}

/// Turn the planes of one position by 180 degrees.
pub fn rotate_planes(size: u8, planes: &mut [f32]) {
    assert_eq!(planes.len(), input_size(size));
    planes.chunks_exact_mut(size as usize * size as usize).for_each(|plane| plane.reverse());
}

/// Turn the policy of one position by 180 degrees.
pub fn rotate_policy(size: u8, policy: &mut [f32]) {
    let area = size as usize * size as usize;
    assert_eq!(policy.len(), area + 1);
    policy[..area].reverse();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Random;

    fn planes(p: &Position) -> Vec<f32> {
        let mut out = vec![9.0; input_size(p.board.size())];
        encode(p, &mut out);
        out
    }

    /// Positions from random games of every size, both colours to move, some with swap legal.
    fn each_position(mut check: impl FnMut(Position, &mut Random)) {
        let mut rng = Random::new(4);
        for n in 3..=11 {
            for _ in 0..30 {
                let mut p = Position::new(n, true);
                loop {
                    check(p, &mut rng);
                    let actions: Vec<u8> = p.actions().collect();
                    if p.apply(actions[rng.below(actions.len())]) {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn planes_by_hand() {
        // Red on (0, 1), Blue on (2, 0) and (1, 2).
        let stones = |side| Position::from_stones(3, 1 << 1, 1 << 6 | 1 << 5, side).unwrap();
        let (rows, columns) = ([1., 1., 1., 0., 0., 0., 1., 1., 1.], [1., 0., 1., 1., 0., 1., 1., 0., 1.]);
        let red = [[0., 1., 0., 0., 0., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 1., 1., 0., 0.], rows, columns, [0.; 9]];
        assert_eq!(planes(&stones(Side::Red)), red.concat());
        // Blue sees its stones on (0, 2) and (2, 1), and Red's on (1, 0).
        let blue = [[0., 0., 1., 0., 0., 0., 0., 1., 0.], [0., 0., 0., 1., 0., 0., 0., 0., 0.], rows, columns, [0.; 9]];
        assert_eq!(planes(&stones(Side::Blue)), blue.concat());
    }

    #[test]
    fn the_swap_plane_is_on_only_when_swap_is_legal() {
        each_position(|p, _| {
            let area = p.board.num_cells() as usize;
            let expected = if p.swap_legal() { 1.0 } else { 0.0 };
            assert!(planes(&p)[4 * area..].iter().all(|&x| x == expected));
        });
    }

    /// A position and its mirror with colours exchanged look the same, and so does every action.
    #[test]
    fn mirrored_positions_give_the_same_planes_and_actions() {
        each_position(|p, _| {
            let (q, n) = (p.mirrored(), p.board.size());
            assert_eq!(planes(&p), planes(&q));
            for a in p.actions() {
                // Actions that look the same must also do the same.
                let b = view_action(n, q.side, view_action(n, p.side, a));
                let (mut after_p, mut after_q) = (p, q);
                assert_eq!(after_p.apply(a), after_q.apply(b));
                assert_eq!(after_p.mirrored(), after_q);
            }
        });
    }

    #[test]
    fn rotating_planes_equals_rotating_the_board() {
        each_position(|p, rng| {
            let n = p.board.size();
            let turned = p.rotated();
            let mut x = planes(&p);
            rotate_planes(n, &mut x);
            assert_eq!(x, planes(&turned));

            let policy: Vec<f32> = (0..=n * n).map(|_| rng.uniform() as f32).collect();
            let mut y = policy.clone();
            rotate_policy(n, &mut y);
            for a in p.actions() {
                let b = rotate_action(n, a);
                assert!(turned.is_legal(b));
                // The policy is in the mover's view, so look both actions up there.
                let (a, b) = (view_action(n, p.side, a), view_action(n, p.side, b));
                assert_eq!(policy[a as usize], y[b as usize]);
            }
            assert_eq!(policy[(n * n) as usize], y[(n * n) as usize]);
        });
    }
}
