//! Many tree searches at once, sharing one batch of network calls.
use crate::pool::Pool;
use crate::{check_action, error, Game};
use hex_core::{input_size, swap_action, Leaf, MctsConfig, Step, Tree, NUM_PLANES};
use numpy::ndarray::Array2;
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLikeDyn, PyReadonlyArray1};
use numpy::{PyReadonlyArray2, PyReadwriteArray4, PyUntypedArrayMethods};
use pyo3::prelude::*;
use std::ops::Range;
use std::sync::Arc;

/// Numbers from Python: a list or a NumPy array.
type Numbers<'py> = PyArrayLike1<'py, i64, AllowTypeChange>;
/// The same, or a single one that counts for all.
type OneOrMany<'py, T> = PyArrayLikeDyn<'py, T, AllowTypeChange>;

/// The threads that do the search. Several `Search` objects can share one; they then take turns.
#[pyclass(name = "Pool", frozen)]
pub struct PyPool(Arc<Pool>);

#[pymethods]
impl PyPool {
    /// `threads` includes the one that calls. They are created here, once.
    #[new]
    #[pyo3(signature = (threads = 8))]
    fn new(threads: usize) -> PyResult<Self> {
        if !(1..=256).contains(&threads) {
            return error("needs 1 to 256 threads");
        }
        Ok(PyPool(Arc::new(Pool::new(threads))))
    }

    #[getter]
    fn threads(&self) -> usize {
        self.0.threads()
    }
}

/// One game and the simulations it may still start before it needs a move.
struct Slot {
    tree: Tree,
    left: u32,
    /// The positions it asks about in the current batch, and the rows they got.
    leaves: Vec<Leaf>,
    rows: Range<usize>,
}

impl Slot {
    fn new(tree: Tree) -> Self {
        Slot { tree, left: 0, leaves: Vec::new(), rows: 0..0 }
    }

    /// Run simulations until `most` positions wait for the network, or none are left to start.
    fn walk(&mut self, most: usize) {
        self.leaves.clear();
        while self.left > 0 && self.leaves.len() < most {
            match self.tree.step() {
                Step::Evaluate(leaf) => self.leaves.push(leaf),
                Step::Finished => {}
                Step::Blocked => break,
            }
            self.left -= 1;
        }
    }

    fn ready(&self) -> bool {
        self.left == 0 && self.rows.is_empty()
    }
}

/// What `Search.results` found, one row per game asked for. All values are for the player to move, from -1
/// (lost) to 1 (won). Lists per action have `size * size + 1` columns; illegal actions have 0, or NaN in
/// `action_values`.
#[pyclass(frozen, get_all)]
pub struct Results {
    /// uint32 (games, actions): simulations through each action, kept ones included. Choose the move from these.
    visits: Py<PyArray2<u32>>,
    /// float32 (games, actions): the network's own policy, never with noise.
    priors: Py<PyArray2<f32>>,
    /// float32 (games, actions): average value after each action. NaN if it was never tried.
    action_values: Py<PyArray2<f32>>,
    /// float32 (games,): average value of the position after the search.
    value: Py<PyArray1<f32>>,
    /// float32 (games,): the network's own value of the position.
    network_value: Py<PyArray1<f32>>,
    /// uint32 (games,): simulations since the last move, those of them that ended in a finished game, and their
    /// mean depth in actions (float32).
    simulations: Py<PyArray1<u32>>,
    finished: Py<PyArray1<u32>>,
    depth: Py<PyArray1<f32>>,
}

/// Tree search for many games of one board size. The network stays in Python:
///
///     search = hexgame.Search(games, seeds)
///     search.start(search.ready(), 300, noise=True)
///     while True:
///         if n := search.collect(planes):            # fills planes[:n]
///             policy, values = network(planes[:n])   # policy before softmax; values from -1 to 1
///             search.deliver(policy, values)
///         slots = search.ready()                     # these have finished their simulations:
///         visits = search.results(slots).visits      # choose a move for each,
///         over = search.play(slots, actions)         # play it, replace the games that are over,
///         search.start(...)                          # and go on
///
/// A batch can be empty although games have just become ready, if their last simulations all ended in finished
/// games. All is done only when `collect` gives 0 rows and `ready()` right after it is empty too.
///
/// Every game has a tree and a random generator of its own, so its search depends on nothing but its position,
/// seed and network: not on the other games, and not on the number of threads.
#[pyclass]
pub struct Search {
    slots: Vec<Slot>,
    size: u8,
    leaves: usize,
    /// Who asked for each row of the batch: row `i` belongs to `pending[i]`. A game that needs no evaluation
    /// adds no entry, so results can't slip to another game.
    pending: Vec<(usize, Leaf)>,
    pool: Arc<Pool>,
}

#[pymethods]
impl Search {
    /// `pool`: the threads to use; without it, 8 of its own.
    /// `leaves`: how many positions one game may have in a batch. More than 1 helps when there are few games,
    /// but changes how they are played a little.
    #[new]
    #[pyo3(signature = (games, seeds, *, pool = None, leaves = 1, c_puct = 1.25, untried_penalty = 0.0,
                        noise_alpha = 0.3, noise_weight = 0.25))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        games: Vec<PyRef<Game>>,
        seeds: Vec<u64>,
        pool: Option<&PyPool>,
        leaves: usize,
        c_puct: f32,
        untried_penalty: f32,
        noise_alpha: f32,
        noise_weight: f32,
    ) -> PyResult<Self> {
        if !(noise_alpha > 0.0 && (0.0..=1.0).contains(&noise_weight) && c_puct > 0.0 && c_puct.is_finite()) {
            return error("needs noise_alpha > 0, noise_weight from 0 to 1 and c_puct > 0");
        }
        if leaves == 0 || !untried_penalty.is_finite() {
            return error("needs leaves > 0 and a finite untried_penalty");
        }
        let Some(size) = games.first().map(|g| g.size()) else { return error("no games") };
        check_games(size, games.len(), &games, &seeds)?;
        let config = MctsConfig { c_puct, untried_penalty, noise_weight, noise_alpha };
        let slots = games.iter().zip(seeds).map(|(g, seed)| Slot::new(Tree::new(g.0.clone(), config, seed))).collect();
        let pool = pool.map_or_else(|| Arc::new(Pool::new(8)), |p| p.0.clone());
        Ok(Search { slots, size, leaves, pending: Vec::new(), pool })
    }

    fn __len__(&self) -> usize {
        self.slots.len()
    }

    /// The most rows a batch can have. `planes` in `collect` needs room for them.
    #[getter]
    fn max_batch(&self) -> usize {
        self.slots.len() * self.leaves
    }

    /// Let these games run this many NEW simulations each: visits kept from the previous move come on top. Ones that
    /// end in a finished game count too. `simulations` and `noise` are one for all, or one per game.
    ///
    /// `noise` has no default on purpose: True to explore in self-play, False for evaluation. It is mixed into the
    /// root's policy, and new after every move.
    #[pyo3(signature = (slots, simulations, *, noise))]
    fn start(&mut self, slots: Numbers, simulations: OneOrMany<i64>, noise: OneOrMany<bool>) -> PyResult<()> {
        let slots = self.idle(slots)?;
        let (simulations, noise) = (spread(&simulations, slots.len())?, spread(&noise, slots.len())?);
        if simulations.iter().any(|n| !(1..=10_000_000).contains(n)) {
            return error("needs 1 to 10 million simulations");
        }
        if slots.iter().any(|&i| self.slots[i].tree.game().winner().is_some()) {
            return error("the game is over");
        }
        for ((i, simulations), noise) in slots.into_iter().zip(simulations).zip(noise) {
            self.slots[i].left = simulations as u32;
            self.slots[i].tree.use_noise(noise);
        }
        Ok(())
    }

    /// Unfinished games that have run all their simulations, rising. Finished games just wait to be replaced.
    fn ready<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let ready = |s: &Slot| s.ready() && s.tree.game().winner().is_none();
        let slots: Vec<i64> = (0..self.slots.len()).filter(|&i| ready(&self.slots[i])).map(|i| i as i64).collect();
        slots.into_pyarray(py)
    }

    /// Pick the next positions to evaluate and write them to the first rows of `planes`, a float32 array of shape
    /// (max_batch or more, INPUT_PLANES, size, size). It can be the memory of a pinned PyTorch tensor.
    /// Returns the number of rows. After 0, no game has simulations left.
    fn collect(&mut self, py: Python<'_>, mut planes: PyReadwriteArray4<f32>) -> PyResult<usize> {
        if !self.pending.is_empty() {
            return error("the previous batch has not been delivered");
        }
        let size = self.size as usize;
        if planes.shape()[0] < self.max_batch() || planes.shape()[1..] != [NUM_PLANES, size, size] {
            return error("planes needs the shape (max_batch, INPUT_PLANES, size, size)");
        }
        if !planes.is_c_contiguous() {
            return error("planes must be one solid block in C order");
        }
        let out = planes.as_slice_mut()?;
        // `detach` lets other Python threads run while Rust works.
        py.detach(|| {
            let most = self.leaves;
            self.pool.for_each(&mut self.slots, |_, slot| slot.walk(most));
            // Rows are only numbered now that it is known who needs one.
            for (i, slot) in self.slots.iter_mut().enumerate() {
                let first = self.pending.len();
                self.pending.extend(slot.leaves.iter().map(|&leaf| (i, leaf)));
                slot.rows = first..self.pending.len();
            }
            let mut rows: Vec<&mut [f32]> = out.chunks_exact_mut(input_size(self.size)).take(self.pending.len()).collect();
            let (slots, pending) = (&self.slots, &self.pending);
            self.pool.for_each(&mut rows, |row, out| {
                let (i, leaf) = pending[row];
                slots[i].tree.encode(leaf, out);
            });
        });
        Ok(self.pending.len())
    }

    /// Hand back the network's results for the rows of the last `collect`, in the same order: `policy` float32
    /// (n, size * size + 1), before softmax, and `values` float32 (n,), the chance to win of the player to move
    /// mapped to -1..1. For a network whose output is a logit that is `tanh(logit / 2)`.
    ///
    /// On an error nothing is delivered.
    fn deliver(&mut self, py: Python<'_>, policy: PyReadonlyArray2<f32>, values: PyReadonlyArray1<f32>) -> PyResult<()> {
        let (rows, actions) = (self.pending.len(), swap_action(self.size) as usize + 1);
        if policy.shape() != [rows, actions] || values.shape() != [rows] {
            return error(&format!("expected policy ({rows}, {actions}) and values ({rows},)"));
        }
        if !policy.is_c_contiguous() || !values.is_c_contiguous() {
            return error("policy and values must be solid blocks in C order");
        }
        let (policy, values) = (policy.as_slice()?, values.as_slice()?);
        py.detach(|| {
            // Checked for the whole batch first, so that an error can't leave it half delivered.
            if !policy.iter().fold(true, |good, x| good & x.is_finite()) || !values.iter().all(|v| (-1.0..=1.0).contains(v)) {
                return error("the policy must be finite and values from -1 to 1");
            }
            let pending = &self.pending;
            self.pool.for_each(&mut self.slots, |_, slot| {
                for row in std::mem::take(&mut slot.rows) {
                    let policy = &policy[row * actions..][..actions];
                    slot.tree.deliver(pending[row].1, policy, values[row]).expect("checked above");
                }
            });
            self.pending.clear();
            Ok(())
        })
    }

    /// Play one action in each of these games, keeping what the search knows about the new position.
    /// Returns which games are over now: whoever just played has won them. On an error nothing is played.
    fn play<'py>(&mut self, py: Python<'py>, slots: Numbers, actions: Numbers) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let slots = self.idle(slots)?;
        let actions = actions.as_array();
        if actions.len() != slots.len() {
            return error("needs one action per game");
        }
        let mut chosen = vec![None; self.slots.len()];
        for (&i, &action) in slots.iter().zip(actions) {
            let (game, action) = (self.slots[i].tree.game(), check_action(self.size, action)?);
            if game.winner().is_some() || !game.position().is_legal(action) {
                return error(&format!("illegal action {action} in game {i}"));
            }
            chosen[i] = Some(action);
        }
        py.detach(|| {
            let mut moving: Vec<(&mut Slot, u8)> =
                self.slots.iter_mut().zip(chosen).filter_map(|(slot, action)| Some((slot, action?))).collect();
            self.pool.for_each(&mut moving, |_, (slot, action)| slot.tree.play(*action).expect("checked above"));
        });
        let over: Vec<bool> = slots.iter().map(|&i| self.slots[i].tree.game().winner().is_some()).collect();
        Ok(over.into_pyarray(py))
    }

    /// Catch up with games that have gone on elsewhere, for example by the opponent's move, keeping what the search
    /// knows. Each must start with the moves this search has seen so far.
    fn follow(&mut self, slots: Numbers, games: Vec<PyRef<Game>>) -> PyResult<()> {
        let slots = self.idle(slots)?;
        if games.len() != slots.len() {
            return error("needs one game per slot");
        }
        let mut news = Vec::new();
        for (&i, game) in slots.iter().zip(&games) {
            let mut own = self.slots[i].tree.game().clone();
            let Some(new) = game.0.history().strip_prefix(own.history()) else {
                return error(&format!("game {i} is not a continuation; use replace"));
            };
            // The starting positions could still differ.
            if new.iter().any(|&a| own.play(a).is_err()) || own.position() != game.0.position() {
                return error(&format!("game {i} is not a continuation; use replace"));
            }
            news.push(new);
        }
        for (i, new) in slots.into_iter().zip(news) {
            new.iter().for_each(|&a| self.slots[i].tree.play(a).expect("tried above"));
        }
        Ok(())
    }

    /// Put new games in these places. The other games don't notice.
    fn replace(&mut self, slots: Numbers, games: Vec<PyRef<Game>>, seeds: Vec<u64>) -> PyResult<()> {
        let slots = self.idle(slots)?;
        check_games(self.size, slots.len(), &games, &seeds)?;
        for ((i, game), seed) in slots.into_iter().zip(games).zip(seeds) {
            self.slots[i].tree.restart(game.0.clone(), seed);
        }
        Ok(())
    }

    /// A copy of game `slot`.
    fn game(&self, slot: usize) -> PyResult<Game> {
        match self.slots.get(slot) {
            Some(s) => Ok(Game(s.tree.game().clone())),
            None => error("no such game"),
        }
    }

    /// What the search says about the current position of these games. See `Results`.
    fn results(&self, py: Python<'_>, slots: Numbers) -> PyResult<Results> {
        let slots = self.idle(slots)?;
        let trees = || slots.iter().map(|&i| &self.slots[i].tree);
        let shape = (slots.len(), swap_action(self.size) as usize + 1);
        let (mut visits, mut priors) = (Array2::zeros(shape), Array2::zeros(shape));
        let mut action_values = Array2::from_elem(shape, f32::NAN);
        for (row, tree) in trees().enumerate() {
            let numbers = tree.root_visits().zip(tree.root_priors()).zip(tree.root_values());
            for (&action, ((n, &prior), value)) in tree.root_actions().iter().zip(numbers) {
                let at = (row, action as usize);
                (visits[at], priors[at], action_values[at]) = (n, prior, value);
            }
        }
        fn list<T: numpy::Element>(py: Python<'_>, items: impl Iterator<Item = T>) -> Py<PyArray1<T>> {
            items.collect::<Vec<_>>().into_pyarray(py).unbind()
        }
        Ok(Results {
            visits: visits.into_pyarray(py).unbind(),
            priors: priors.into_pyarray(py).unbind(),
            action_values: action_values.into_pyarray(py).unbind(),
            value: list(py, trees().map(|t| t.value().unwrap_or(f32::NAN))),
            network_value: list(py, trees().map(|t| t.network_value().unwrap_or(f32::NAN))),
            simulations: list(py, trees().map(|t| t.counts().simulations)),
            finished: list(py, trees().map(|t| t.counts().finished)),
            depth: list(py, trees().map(|t| t.counts().depth as f32 / t.counts().simulations as f32)),
        })
    }

    /// Bytes held by all trees.
    #[getter]
    fn memory(&self) -> usize {
        self.slots.iter().map(|s| s.tree.memory()).sum()
    }
}

// Helpers for Rust only; Python can't see these.
impl Search {
    /// Check that these games exist, are named once, and are not in the middle of a search.
    fn idle(&self, slots: Numbers) -> PyResult<Vec<usize>> {
        let mut named = vec![false; self.slots.len()];
        slots.as_array().iter().map(|&i| {
            let Some(slot) = usize::try_from(i).ok().and_then(|i| self.slots.get(i)) else {
                return error(&format!("no game {i}"));
            };
            if !slot.ready() {
                return error(&format!("game {i} is still searching"));
            }
            if std::mem::replace(&mut named[i as usize], true) {
                return error(&format!("game {i} is named twice"));
            }
            Ok(i as usize)
        }).collect()
    }
}

fn check_games(size: u8, count: usize, games: &[PyRef<Game>], seeds: &[u64]) -> PyResult<()> {
    if games.len() != count || seeds.len() != count {
        return error("needs one game and one seed per slot");
    }
    if games.iter().any(|g| g.size() != size) {
        return error("the games have different sizes");
    }
    Ok(())
}

/// One value per game from what Python gave: either exactly that, or one for all.
fn spread<T: numpy::Element + Copy>(given: &OneOrMany<T>, count: usize) -> PyResult<Vec<T>> {
    let given = given.as_array();
    match given.ndim() {
        0 => Ok(vec![*given.first().expect("a single value"); count]),
        1 if given.len() == count => Ok(given.iter().copied().collect()),
        _ => error("needs one value, or one per game"),
    }
}
