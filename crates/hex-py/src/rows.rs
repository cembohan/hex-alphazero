//! Training rows: from finished games to compact positions, and from those to network input.
use crate::{check_action, check_size, error};
use hex_core::{encode_parts, input_size, rotate_action, swap_action, view_action, Board, Game, Side, NUM_PLANES};
use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray1, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use numpy::{PyReadwriteArray2, PyReadwriteArray4, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// 64-bit numbers needed for the stones of one colour.
fn words(size: u8) -> usize {
    (size as usize * size as usize).div_ceil(64)
}

/// The positions of a finished game, one before every action, as
/// (stones, blue, swap): uint64 (n, 2, words) with red's stones first and the low word first, then two bool (n,):
/// whether blue is to move, and whether swap is legal. `words` is 1 up to 8x8, else 2.
///
/// Raises ValueError for an illegal action, or if the game is not over exactly after the last one.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn replay<'py>(py: Python<'py>, size: u8, swap_rule: bool, actions: Vec<i64>)
    -> PyResult<(Bound<'py, PyArray3<u64>>, Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<bool>>)> {
    check_size(size)?;
    let (words, mut game) = (words(size), Game::new(size, swap_rule));
    let mut stones = Array3::zeros((actions.len(), 2, words));
    let (mut blue, mut swap) = (Vec::new(), Vec::new());
    for (row, &action) in actions.iter().enumerate() {
        let p = *game.position();
        for (colour, bits) in p.board.stones.into_iter().enumerate() {
            for word in 0..words {
                stones[(row, colour, word)] = (bits >> (64 * word)) as u64;
            }
        }
        blue.push(p.side == Side::Blue);
        swap.push(p.swap_legal());
        if let Err(message) = game.play(check_action(size, action)?) {
            return error(&message);
        }
    }
    if game.winner().is_none() {
        return error("the game is not finished");
    }
    Ok((stones.into_pyarray(py), blue.into_pyarray(py), swap.into_pyarray(py)))
}

/// Write network input and policy targets for saved positions (see `replay`) to the first rows of `planes`,
/// float32 (n or more, INPUT_PLANES, size, size), and `target`, float32 (n or more, size * size + 1).
///
/// `visits`, uint16 (n, size * size + 1), counts actions on the real board. The target has their shares as the player
/// to move sees them, or 0 everywhere if nothing was visited. `turned`, bool (n,): turn this row by 180 degrees.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn fill_batch(
    stones: PyReadonlyArray3<u64>,
    blue: PyReadonlyArray1<bool>,
    swap: PyReadonlyArray1<bool>,
    visits: PyReadonlyArray2<u16>,
    turned: PyReadonlyArray1<bool>,
    mut planes: PyReadwriteArray4<f32>,
    mut target: PyReadwriteArray2<f32>,
) -> PyResult<()> {
    let (n, shape) = (blue.len(), planes.shape().to_vec());
    let size = u8::try_from(shape[2]).unwrap_or(0);
    check_size(size)?;
    let actions = swap_action(size) as usize + 1;
    let fits = shape[0] >= n && shape[1..] == [NUM_PLANES, shape[2], shape[2]] && target.shape()[0] >= n
        && target.shape()[1] == actions && stones.shape() == [n, 2, words(size)] && visits.shape() == [n, actions]
        && swap.len() == n && turned.len() == n;
    if !fits {
        return error("the arrays don't fit together");
    }
    let (stones, visits) = (stones.as_array(), visits.as_array());
    let (blue, swap, turned) = (blue.as_array(), swap.as_array(), turned.as_array());
    let planes = planes.as_slice_mut()?.chunks_exact_mut(input_size(size));
    let target = target.as_slice_mut()?.chunks_exact_mut(actions);
    for (row, (planes, target)) in planes.zip(target).take(n).enumerate() {
        let mut board = Board::empty(size);
        for (colour, bits) in board.stones.iter_mut().enumerate() {
            *bits = (0..words(size)).fold(0, |b, word| b | (stones[(row, colour, word)] as u128) << (64 * word));
        }
        let side = if blue[row] { Side::Blue } else { Side::Red };
        encode_parts(&board, side, swap[row], planes);
        if turned[row] {
            hex_core::rotate_planes(size, planes);
        }
        target.fill(0.0);
        let total: u32 = visits.row(row).iter().map(|&v| v as u32).sum();
        for (action, &count) in visits.row(row).iter().enumerate().filter(|(_, &count)| count > 0) {
            let seen = view_action(size, side, action as u8);
            let seen = if turned[row] { rotate_action(size, seen) } else { seen };
            target[seen as usize] = count as f32 / total as f32;
        }
    }
    Ok(())
}
