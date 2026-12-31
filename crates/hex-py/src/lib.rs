//! Python wrapper around `hex-core`. No rules live here.
use hex_core::{AlphaBeta as CoreAlphaBeta, Game as CoreGame, G8 as CoreG8};
use hex_core::{Position, Side, MAX_SIZE, MIN_SIZE, NUM_PLANES};
use numpy::ndarray::Array4;
use numpy::{IntoPyArray, PyArray4, PyReadwriteArray2, PyReadwriteArray4, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod pool;
mod rows;
mod search;

#[pyclass(skip_from_py_object)]
#[derive(Clone)]
struct Game(CoreGame);

#[pymethods]
impl Game {
    /// The empty board. Actions are `row * size + column`, and `size * size` is swap.
    #[new]
    #[pyo3(signature = (size = 7, swap = true))]
    fn new(size: u8, swap: bool) -> PyResult<Self> {
        check_size(size)?;
        Ok(Game(CoreGame::new(size, swap)))
    }

    /// Start from given stones (bit = row * size + column), without swap. Player 0 is the one to move.
    #[staticmethod]
    #[pyo3(signature = (size, red, blue, red_to_move = true))]
    fn from_bits(size: u8, red: u128, blue: u128, red_to_move: bool) -> PyResult<Self> {
        check_size(size)?;
        let side = if red_to_move { Side::Red } else { Side::Blue };
        let position = Position::from_stones(size, red, blue, side).map_err(PyValueError::new_err)?;
        Ok(Game(CoreGame::from_position(position).map_err(PyValueError::new_err)?))
    }

    /// Legal actions, rising. Empty once the game is over.
    fn actions(&self) -> Vec<u16> {
        self.0.actions().into_iter().map(u16::from).collect() // a list of u8 would become `bytes`
    }

    /// Raises ValueError if the action is illegal.
    fn play(&mut self, action: i64) -> PyResult<()> {
        let action = check_action(self.size(), action)?;
        self.0.play(action).map_err(PyValueError::new_err)
    }

    #[getter]
    fn status(&self) -> &'static str {
        match self.0.winner() {
            None => "playing",
            Some(0) => "player 0 wins",
            Some(_) => "player 1 wins",
        }
    }

    /// The PLAYER who has won, 0 (acted first) or 1, or None. Not a colour: swap exchanges those.
    #[getter]
    fn winner(&self) -> Option<u8> {
        self.0.winner()
    }

    /// The player whose turn it is.
    #[getter]
    fn to_act(&self) -> u8 {
        self.0.to_act()
    }

    /// The actions so far.
    #[getter]
    fn history(&self) -> Vec<u16> {
        self.0.history().iter().map(|&a| a.into()).collect()
    }

    /// (red, blue) bitboards.
    #[getter]
    fn bits(&self) -> (u128, u128) {
        self.0.position().board.stones.into()
    }

    #[getter]
    fn size(&self) -> u8 {
        self.0.position().board.size()
    }

    #[getter]
    fn red_to_move(&self) -> bool {
        self.0.position().side == Side::Red
    }

    #[getter]
    fn swap_legal(&self) -> bool {
        self.0.position().swap_legal()
    }

    /// Equal for positions that are the same after a 180-degree turn, or after a diagonal mirror with
    /// the colours exchanged.
    #[getter]
    fn key(&self) -> (u128, u128) {
        self.0.position().key().into()
    }

    /// An action as the network sees it now, or back: this is its own inverse.
    fn view(&self, action: i64) -> PyResult<u8> {
        let action = check_action(self.size(), action)?;
        Ok(hex_core::view_action(self.size(), self.0.position().side, action))
    }

    fn copy(&self) -> Self {
        self.clone()
    }
}

/// The student agent Group8 with a fixed number of playouts per move. The same seed and the same games in the
/// same order always give the same moves.
#[pyclass]
struct G8(CoreG8);

#[pymethods]
impl G8 {
    #[new]
    fn new(playouts: u32, seed: u64) -> PyResult<Self> {
        if playouts == 0 {
            return Err(PyValueError::new_err("playouts must be at least 1"));
        }
        Ok(G8(CoreG8::new(playouts, seed)))
    }

    /// Returns (action, value, visits): the share of playouts the action won, and the playouts through each
    /// cell. If a fixed rule decided (swap, win at once, block), value is None and all visits are 0.
    fn search(&mut self, py: Python<'_>, game: &Game) -> PyResult<(u16, Option<f64>, Vec<u32>)> {
        check_playing(game)?;
        let choice = py.detach(|| self.0.search(&game.0));
        Ok((choice.action.into(), choice.value, choice.visits))
    }

    #[getter]
    fn playouts(&self) -> u32 {
        self.0.playouts
    }
}

/// Looks `depth` actions ahead and then counts the stones each side still needs. Always gives the same answer.
#[pyclass]
struct AlphaBeta(CoreAlphaBeta);

#[pymethods]
impl AlphaBeta {
    #[new]
    fn new(depth: u8) -> PyResult<Self> {
        if depth == 0 {
            return Err(PyValueError::new_err("depth must be at least 1"));
        }
        Ok(AlphaBeta(CoreAlphaBeta::new(depth)))
    }

    /// Returns (action, score, positions looked at). The score is for the player to move: 128 for each stone
    /// the opponent needs more, or at least `WIN` for a certain win and at most `-WIN` for a certain loss.
    fn search(&mut self, py: Python<'_>, game: &Game) -> PyResult<(u16, i32, u64)> {
        check_playing(game)?;
        let found = py.detach(|| self.0.search(&game.0));
        Ok((found.action.into(), found.score, self.0.nodes))
    }

    #[getter]
    fn depth(&self) -> u8 {
        self.0.depth
    }
}

/// Only to compare with the original agent: its heuristic score of a cell for the side to move.
#[pyfunction]
fn g8_cell_score(game: &Game, cell: i64) -> PyResult<f64> {
    let cell = check_action(game.size(), cell)?;
    if cell == hex_core::swap_action(game.size()) {
        return Err(PyValueError::new_err("swap is not a cell"));
    }
    Ok(hex_core::g8::cell_score(&game.0.position().board, game.0.position().side, cell))
}

/// Only to compare with the original agent: which of the moves its formula follows. Each move is
/// (visits, wins, RAVE visits, RAVE wins), and `visits` belongs to the position they are played from.
#[pyfunction]
fn g8_select(moves: Vec<[u32; 4]>, visits: u32) -> PyResult<usize> {
    if moves.iter().any(|m| m[0] == 0 || m[0] > visits) {
        return Err(PyValueError::new_err("each move needs 1 visit or more, but not more than the position"));
    }
    Ok(hex_core::g8::select_from(&moves, visits))
}

fn error<T>(message: &str) -> PyResult<T> {
    Err(PyValueError::new_err(message.to_string()))
}

fn check_playing(game: &Game) -> PyResult<()> {
    match game.0.winner() {
        None => Ok(()),
        Some(_) => Err(PyValueError::new_err("the game is over")),
    }
}

fn check_size(size: u8) -> PyResult<()> {
    if (MIN_SIZE..=MAX_SIZE).contains(&size) {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!("size must be {MIN_SIZE} to {MAX_SIZE}")))
    }
}

fn check_action(size: u8, action: i64) -> PyResult<u8> {
    match u8::try_from(action) {
        Ok(a) if a <= hex_core::swap_action(size) => Ok(a),
        _ => Err(PyValueError::new_err(format!("no action {action} on this board"))),
    }
}

/// Network input for games of one size: float32 (games, INPUT_PLANES, size, size).
#[pyfunction]
fn encode<'py>(py: Python<'py>, games: Vec<PyRef<'py, Game>>) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let size = games.first().map(|g| g.size()).ok_or_else(|| PyValueError::new_err("no games"))?;
    if games.iter().any(|g| g.size() != size) {
        return Err(PyValueError::new_err("the games have different sizes"));
    }
    let numbers = hex_core::input_size(size);
    let mut planes = vec![0.0; games.len() * numbers];
    for (game, out) in games.iter().zip(planes.chunks_exact_mut(numbers)) {
        hex_core::encode(game.0.position(), out);
    }
    let shape = (games.len(), NUM_PLANES, size as usize, size as usize);
    Ok(Array4::from_shape_vec(shape, planes).expect("one block per game").into_pyarray(py))
}

/// The same action after turning the board 180 degrees.
#[pyfunction]
fn rotate_action(size: u8, action: i64) -> PyResult<u8> {
    check_size(size)?;
    Ok(hex_core::rotate_action(size, check_action(size, action)?))
}

/// Turn a batch by 180 degrees in place: planes (n, INPUT_PLANES, size, size) and policies
/// (n, size * size + 1).
#[pyfunction]
fn rotate(mut planes: PyReadwriteArray4<f32>, mut policies: PyReadwriteArray2<f32>) -> PyResult<()> {
    let (&[n, depth, rows, columns], &[m, actions]) = (planes.shape(), policies.shape()) else {
        unreachable!("the types fix the number of dimensions")
    };
    let size = u8::try_from(rows).unwrap_or(0);
    check_size(size)?;
    if n != m || depth != NUM_PLANES || columns != rows || actions != rows * rows + 1 {
        return Err(PyValueError::new_err("planes and policies don't fit together"));
    }
    let error = |_| PyValueError::new_err("arrays must be contiguous");
    let (planes, policies) = (planes.as_slice_mut().map_err(error)?, policies.as_slice_mut().map_err(error)?);
    planes.chunks_exact_mut(hex_core::input_size(size)).for_each(|x| hex_core::rotate_planes(size, x));
    policies.chunks_exact_mut(actions).for_each(|x| hex_core::rotate_policy(size, x));
    Ok(())
}

#[pymodule]
fn hexgame(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Game>()?;
    m.add_class::<G8>()?;
    m.add_class::<AlphaBeta>()?;
    m.add_class::<search::PyPool>()?;
    m.add_class::<search::Search>()?;
    m.add_class::<search::Results>()?;
    m.add("WIN", hex_core::WIN)?;
    m.add_function(wrap_pyfunction!(g8_cell_score, m)?)?;
    m.add_function(wrap_pyfunction!(g8_select, m)?)?;
    m.add("INPUT_PLANES", NUM_PLANES)?;
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(rotate, m)?)?;
    m.add_function(wrap_pyfunction!(rows::replay, m)?)?;
    m.add_function(wrap_pyfunction!(rows::fill_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rotate_action, m)?)
}
