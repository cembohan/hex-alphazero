use super::*;
use crate::{input_size, AlphaBeta, Side, WIN};
use std::collections::HashMap;

const CONFIG: MctsConfig = MctsConfig { c_puct: 1.25, untried_penalty: 0.0, noise_weight: 0.25, noise_alpha: 0.3 };

/// A stand-in for the network: arbitrary numbers that depend only on the input planes. The values are multiples
/// of 1/1024, so that sums of them are exact.
fn fake(planes: &[f32]) -> (Vec<f32>, f32) {
    let mut seed = 0u64;
    for x in planes {
        seed = (seed ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01B3).rotate_left(5);
    }
    let mut r = Random::new(seed);
    let policy = (0..=planes.len() / 5).map(|_| 3.0 * r.uniform() as f32).collect();
    (policy, r.below(2049) as f32 / 1024.0 - 1.0)
}

fn answer(tree: &mut Tree, leaf: Leaf) {
    let mut planes = vec![0.0; input_size(tree.game.position().board.size())];
    tree.encode(leaf, &mut planes);
    let (policy, value) = fake(&planes);
    tree.deliver(leaf, &policy, value).unwrap();
}

/// Run simulations one at a time with any function from a position to (policy, value).
fn search_with(tree: &mut Tree, simulations: u32, mut network: impl FnMut(&Position) -> (Vec<f32>, f32)) {
    for _ in 0..simulations {
        match tree.step() {
            Step::Evaluate(leaf) => {
                let (policy, value) = network(&tree.nodes[leaf.0 as usize].position);
                tree.deliver(leaf, &policy, value).unwrap();
            }
            Step::Finished => {}
            Step::Blocked => panic!("nothing is waiting"),
        }
    }
}

fn search(tree: &mut Tree, simulations: u32) {
    search_with(tree, simulations, |p| {
        let mut planes = vec![0.0; input_size(p.board.size())];
        encode(p, &mut planes);
        fake(&planes)
    });
}

fn blank(p: &Position) -> Vec<f32> {
    vec![0.0; swap_action(p.board.size()) as usize + 1]
}

/// A network that knows nothing: equal priors, value 0.
fn search_blind(tree: &mut Tree, simulations: u32) {
    search_with(tree, simulations, |p| (blank(p), 0.0));
}

fn visits(tree: &Tree) -> Vec<(u8, u32)> {
    tree.root_actions().iter().copied().zip(tree.root_visits()).collect()
}

fn most_visited(tree: &Tree) -> u8 {
    visits(tree).into_iter().max_by_key(|v| v.1).unwrap().0
}

fn after(size: u8, swap: bool, actions: &[u8]) -> Game {
    let mut game = Game::new(size, swap);
    actions.iter().for_each(|&a| game.play(a).unwrap());
    game
}

/// A game after a few random actions, still in progress.
fn random_game(size: u8, swap: bool, turns: usize, rng: &mut Random) -> Game {
    loop {
        let mut game = Game::new(size, swap);
        for _ in 0..turns {
            let actions = game.actions();
            if !actions.is_empty() {
                game.play(actions[rng.below(actions.len())]).unwrap();
            }
        }
        if game.winner().is_none() {
            return game;
        }
    }
}

// ---- The same algorithm, written as simply as possible ----

struct Slow {
    game: Game,
    actions: Vec<u8>,
    priors: Vec<f64>,
    children: Vec<Option<Slow>>,
    visits: f64,
    /// Sum of results for PLAYER 0, so no sign ever has to change on the way up.
    player0: f64,
}

impl Slow {
    fn new(game: Game) -> Self {
        let actions = game.actions();
        Slow { children: actions.iter().map(|_| None).collect(), actions, game, priors: vec![], visits: 0.0, player0: 0.0 }
    }

    /// One simulation. Returns the result for player 0.
    fn simulate(&mut self, config: &MctsConfig, noise: Option<&[f32]>) -> f64 {
        let to_act = self.game.to_act();
        let result = if let Some(winner) = self.game.winner() {
            if winner == 0 { 1.0 } else { -1.0 }
        } else if self.priors.is_empty() {
            let p = self.game.position();
            let n = p.board.size();
            let mut planes = vec![0.0; input_size(n)];
            encode(p, &mut planes);
            let (policy, value) = fake(&planes);
            let seen = |a: u8| match (p.side, a) {
                (Side::Blue, a) if a < n * n => (a % n) * n + a / n,
                _ => a,
            };
            let powers: Vec<f64> = self.actions.iter().map(|&a| (policy[seen(a) as usize] as f64).exp()).collect();
            let sum: f64 = powers.iter().sum();
            self.priors = powers.iter().map(|x| x / sum).collect();
            if to_act == 0 { value as f64 } else { -value as f64 }
        } else {
            let mine = |sum0: f64| if to_act == 0 { sum0 } else { -sum0 };
            let mut chosen = (0, f64::NEG_INFINITY);
            for i in 0..self.actions.len() {
                let mut prior = self.priors[i];
                if let Some(noise) = noise {
                    let weight = config.noise_weight as f64;
                    prior = (1.0 - weight) * prior + weight * noise[i] as f64;
                }
                let (n, q) = match &self.children[i] {
                    Some(child) => (child.visits, mine(child.player0) / child.visits),
                    None => (0.0, mine(self.player0) / self.visits - config.untried_penalty as f64),
                };
                let score = q + config.c_puct as f64 * prior * self.visits.sqrt() / (1.0 + n);
                if score > chosen.1 {
                    chosen = (i, score);
                }
            }
            let action = self.actions[chosen.0];
            let child = self.children[chosen.0].get_or_insert_with(|| {
                let mut game = self.game.clone();
                game.play(action).unwrap();
                Slow::new(game)
            });
            child.simulate(config, None)
        };
        self.visits += 1.0;
        self.player0 += result;
        result
    }

    fn child_visits(&self) -> Vec<(u8, u32)> {
        let count = |c: &Option<Slow>| c.as_ref().map_or(0, |c| c.visits as u32);
        self.actions.iter().copied().zip(self.children.iter().map(count)).collect()
    }
}

/// Whole games, move by move with the tree kept, noisy and quiet searches mixed.
#[test]
fn agrees_with_the_slow_version() {
    let mut rng = Random::new(1);
    let (mut searches, mut kept, mut noisy) = (0, 0, 0);
    for round in 0..60 {
        let size = [3, 4, 5, 7, 7, 11][round % 6];
        let config = MctsConfig { untried_penalty: [0.0, 0.2][round % 2], c_puct: [1.25, 2.5][round / 2 % 2], ..CONFIG };
        let seed = round as u64;
        let mut game = Game::new(size, round % 3 > 0);
        let mut tree = Tree::new(game.clone(), config, seed);
        let mut slow = Slow::new(game.clone());
        let mut slow_random = Random::new(seed);
        while game.winner().is_none() {
            let (simulations, use_noise) = (1 + rng.below(150), rng.below(2) == 0);
            tree.use_noise(use_noise);
            search(&mut tree, simulations as u32);
            let mut noise = Vec::new();
            // The first simulation of a new root only asks the network, so it needs no noise.
            if use_noise && slow.visits + simulations as f64 > 1.0 {
                slow_random.dirichlet(config.noise_alpha as f64, slow.actions.len(), &mut noise);
                noisy += 1;
            }
            for _ in 0..simulations {
                slow.simulate(&config, (!noise.is_empty()).then_some(&noise));
            }
            assert_eq!(visits(&tree), slow.child_visits(), "round {round}, turn {}", game.history().len());
            let sign = if game.to_act() == 0 { 1.0 } else { -1.0 };
            assert!((tree.value().unwrap() as f64 - sign * slow.player0 / slow.visits).abs() < 1e-4);
            searches += 1;
            // Mostly a good move; sometimes any, so that untried ones come up too.
            let actions = game.actions();
            let a = if rng.below(4) == 0 { actions[rng.below(actions.len())] } else { most_visited(&tree) };
            tree.play(a).unwrap();
            game.play(a).unwrap();
            let index = slow.actions.iter().position(|&x| x == a).unwrap();
            slow = slow.children.swap_remove(index).unwrap_or_else(|| Slow::new(game.clone()));
            kept += (slow.visits > 0.0 && game.winner().is_none()) as u32;
        }
        assert_eq!((tree.nodes.len(), tree.root_actions().len()), (0, 0));
    }
    assert!(searches > 900 && kept > 600 && noisy > 300, "{searches} {kept} {noisy}");
}

// ---- Consistency of the whole tree ----

/// Replay every node with the real `Game` and recompute its numbers from its children. Returns the nodes seen.
fn check(tree: &Tree, at: u32, game: &Game, visits: f32, total: f32) -> usize {
    let node = &tree.nodes[at as usize];
    assert_eq!((node.position, node.state, node.kept_by), (*game.position(), State::Open, UNTRIED));
    assert_eq!(tree.moves.actions[node.moves()], game.actions());
    assert!((tree.moves.priors[node.moves()].iter().sum::<f32>() - 1.0).abs() < 1e-4);
    let (mut nodes, mut own_visits, mut own_total) = (1, 1.0, node.value);
    for i in node.moves() {
        let (n, sum) = (tree.moves.visits[i], tree.moves.totals[i]);
        own_visits += n;
        own_total += sum;
        let mut next = game.clone();
        next.play(tree.moves.actions[i]).unwrap();
        match tree.moves.children[i] {
            UNTRIED => assert_eq!((n, sum), (0.0, 0.0)),
            WON => {
                assert_eq!(next.winner(), Some(game.to_act()));
                assert_eq!(sum, n, "a won game is worth exactly 1 to whoever won it");
            }
            child => {
                assert!(child > at && next.winner().is_none());
                nodes += check(tree, child, &next, n, -sum);
            }
        }
    }
    assert_eq!((own_visits, own_total), (visits, total), "the values are exact, so the sums must be too");
    nodes
}

fn check_all(tree: &Tree) {
    assert_eq!(check(tree, 0, &tree.game, tree.visits, tree.total), tree.nodes.len(), "a node nobody leads to");
    assert_eq!(tree.nodes.iter().map(|n| n.count as usize).sum::<usize>(), tree.moves.actions.len());
    assert_eq!(tree.root_visits().sum::<u32>() + 1, tree.visits as u32);
}

#[test]
fn every_tree_is_consistent_through_whole_games_on_every_size() {
    let mut rng = Random::new(5);
    for size in 3..=11 {
        for swap in [true, false] {
            let mut tree = Tree::new(Game::new(size, swap), CONFIG, 7);
            tree.use_noise(true);
            while tree.game.winner().is_none() {
                let before = tree.visits as u32;
                search(&mut tree, 60);
                check_all(&tree);
                assert_eq!((tree.visits as u32, tree.counts.simulations), (before + 60, 60), "60 NEW simulations");
                let a = if rng.below(5) == 0 { tree.game.actions()[0] } else { most_visited(&tree) };
                let expected = visits(&tree).iter().find(|v| v.0 == a).unwrap().1;
                tree.play(a).unwrap();
                if tree.game.winner().is_none() {
                    assert_eq!(tree.visits as u32, expected, "the visits of the played move are kept");
                }
            }
        }
    }
}

#[test]
fn nodes_are_small() {
    assert_eq!(size_of::<Node>(), 80);
}

#[test]
fn memory_is_reused_over_many_games() {
    let mut tree = Tree::new(Game::new(7, true), CONFIG, 1);
    let mut held = Vec::new();
    for seed in 0..60 {
        while tree.game.winner().is_none() {
            search(&mut tree, 100);
            let a = most_visited(&tree);
            tree.play(a).unwrap();
        }
        held.push(tree.memory());
        tree.restart(Game::new(7, true), seed);
    }
    assert!(held[59] <= 2 * held[9], "{held:?}");
    assert!(held[59] < 2_000_000, "{held:?}");
    // And nothing of the old games is left in the results.
    let mut new = Tree::new(Game::new(7, true), CONFIG, 59);
    for t in [&mut tree, &mut new] {
        t.use_noise(true);
        search(t, 200);
    }
    assert_eq!(visits(&tree), visits(&new));
    assert_eq!(tree.value(), new.value());
}

#[test]
fn depth_and_finished_games_are_counted() {
    // Red wins at once with 7, and the network wants nothing else.
    let mut tree = Tree::new(after(3, false, &[1, 0, 4, 3]), CONFIG, 1);
    let sure = |p: &Position| {
        let mut policy = blank(p);
        policy[7] = 50.0;
        (policy, 0.0)
    };
    search_with(&mut tree, 11, sure);
    assert_eq!(tree.counts(), Counts { simulations: 11, finished: 10, depth: 10 });
    assert_eq!(tree.value(), Some(10.0 / 11.0));
    assert_eq!(tree.network_value(), Some(0.0));
    let value = tree.root_values().zip(tree.root_actions()).find(|v| *v.1 == 7).unwrap().0;
    assert_eq!(value, 1.0);
}

// ---- Signs ----

/// Values handed out along one line, and what the root makes of them.
#[test]
fn every_action_changes_the_sign_even_swap() {
    // Red opens, Blue swaps, Blue moves, Red moves: the view changes at each step, though not always the colour.
    let line = [3u8, 25, 9, 11];
    let mut tree = Tree::new(Game::new(5, true), CONFIG, 1);
    let given = [0.5, 0.25, 0.125, 0.0625, 0.03125];
    let mut turn = 0;
    search_with(&mut tree, 5, |p| {
        let mut policy = blank(p);
        if turn < line.len() {
            policy[view_action(5, p.side, line[turn]) as usize] = 60.0;
        }
        turn += 1;
        (policy, given[turn - 1])
    });
    let sides: Vec<Side> = tree.nodes.iter().map(|n| n.position.side).collect();
    assert_eq!(sides, [Side::Red, Side::Blue, Side::Blue, Side::Red, Side::Blue]);
    assert_eq!(tree.total, 0.5 - 0.25 + 0.125 - 0.0625 + 0.03125);
    check_all(&tree);
}

/// Does the side to move win with perfect play? Feasible on 3 x 3.
fn wins(p: Position, known: &mut HashMap<Position, bool>) -> bool {
    if let Some(&w) = known.get(&p) {
        return w;
    }
    let actions: Vec<u8> = p.actions().collect();
    let won = actions.into_iter().any(|a| {
        let mut next = p;
        next.apply(a) || !wins(next, known)
    });
    known.insert(p, won);
    won
}

/// The network knows who wins, but has no idea which move does it.
#[test]
fn swaps_good_first_stones_and_only_those() {
    let mut known = HashMap::new();
    let mut good = 0;
    for stone in 0..9 {
        let mut opened = Position::new(3, false);
        opened.apply(stone);
        let stone_is_good = !wins(opened, &mut known);
        good += stone_is_good as u32;
        let mut tree = Tree::new(after(3, true, &[stone]), CONFIG, 1);
        search_with(&mut tree, 60, |p| (blank(p), if wins(*p, &mut known) { 0.9 } else { -0.9 }));
        assert_eq!(most_visited(&tree) == 9, stone_is_good, "stone {stone}: {:?}", visits(&tree));
        assert!(tree.value().unwrap() > 0.2, "whoever may swap always wins");
        // From the first player's chair the same position is lost.
        let mut before = Tree::new(Game::new(3, true), CONFIG, 1);
        search_with(&mut before, 60, |p| (blank(p), if wins(*p, &mut known) { 0.9 } else { -0.9 }));
        assert!(before.value().unwrap() < -0.2);
    }
    assert!((1..9).contains(&good), "both kinds of stone must occur, but {good} are good");
}

/// Later in the game: in a won position, most visits go to a move that keeps the win, for both colours.
#[test]
fn follows_the_winning_moves_for_both_colours() {
    let (mut known, mut rng, mut seen) = (HashMap::new(), Random::new(3), [0; 2]);
    for turns in (1..6).cycle().take(400) {
        let game = random_game(3, false, turns, &mut rng);
        let p = *game.position();
        let good: Vec<u8> = p.actions().filter(|&a| {
            let mut next = p;
            next.apply(a) || !wins(next, &mut known)
        }).collect();
        if good.is_empty() || good.len() == p.actions().count() {
            continue; // nothing to get wrong
        }
        let mut tree = Tree::new(game, CONFIG, 1);
        search_with(&mut tree, 40, |p| (blank(p), if wins(*p, &mut known) { 0.9 } else { -0.9 }));
        assert!(good.contains(&most_visited(&tree)) && tree.value().unwrap() > 0.0);
        seen[p.side as usize] += 1;
    }
    assert!(seen.iter().all(|&n| n > 50), "{seen:?}");
}

/// With a network that knows nothing, the search alone must win in one move, block, and find longer wins.
#[test]
fn finds_forced_wins_and_blocks_without_a_network() {
    let mut rng = Random::new(21);
    let (mut now, mut blocks, mut deep) = ([0; 2], [0; 2], 0);
    for round in 0..3000 {
        let size = 4 + (round % 2) as u8;
        let game = random_game(size, false, 6 + rng.below(5), &mut rng);
        let p = *game.position();
        let winning = |p: Position| p.board.routes(p.side).distance == 1;
        let kept: Vec<u8> = p.actions().filter(|&a| {
            let mut next = p;
            next.apply(a) || !winning(next)
        }).collect();
        let score = AlphaBeta::new(3).search(&game).score;
        let (counter, simulations) = if winning(p) {
            (&mut now[p.side as usize], 300)
        } else if kept.len() == 1 && score > -WIN / 2 {
            (&mut blocks[p.side as usize], 600)
        } else if score >= WIN / 2 && deep < 40 {
            (&mut deep, 4000)
        } else {
            continue;
        };
        if *counter == 40 {
            continue;
        }
        *counter += 1;
        let mut tree = Tree::new(game, CONFIG, 0);
        search_blind(&mut tree, simulations);
        let a = most_visited(&tree);
        tree.play(a).unwrap();
        if winning(p) {
            assert_eq!(tree.game.winner(), Some(1 - tree.game.to_act()), "missed a win in one move: {p:?}");
        } else if score >= WIN / 2 {
            assert!(tree.game.winner().is_some() || AlphaBeta::new(4).search(&tree.game).score <= -WIN / 2, "{p:?}");
        } else {
            assert_eq!(a, kept[0], "didn't block: {p:?}");
        }
    }
    assert!(now.iter().chain(&blocks).chain([&deep]).all(|&n| n >= 10), "{now:?} {blocks:?} {deep}");
}

// ---- The network's view ----

#[test]
fn a_policy_for_one_cell_leads_there_for_both_colours() {
    for size in 3..=11 {
        // The mover always connects top to bottom in its view. It likes (0, 2) there, which for Blue is (2, 0).
        let like = |p: &Position| {
            let mut policy = blank(p);
            policy[2] = 6.0;
            (policy, 0.0)
        };
        for (opening, expected) in [(&[][..], 2), (&[4][..], 2 * size)] {
            let mut tree = Tree::new(after(size, false, opening), CONFIG, 1);
            search_with(&mut tree, 30, like);
            assert_eq!(most_visited(&tree), expected, "size {size}");
        }
        // Swap has the last number for both.
        let mut tree = Tree::new(after(size, true, &[4]), CONFIG, 1);
        search_with(&mut tree, 30, |p| {
            let mut policy = blank(p);
            *policy.last_mut().unwrap() = 6.0;
            (policy, 0.0)
        });
        assert_eq!(most_visited(&tree), size * size);
    }
}

#[test]
fn a_position_and_its_colour_mirror_give_mirrored_visits() {
    let mut rng = Random::new(12);
    for round in 0..200 {
        let size = 3 + (round % 9) as u8;
        let p = *random_game(size, false, 1 + rng.below(6), &mut rng).position();
        let [mut a, mut b] = [p, p.mirrored()].map(|p| {
            let mut tree = Tree::new(Game::from_position(p).unwrap(), CONFIG, 1);
            search(&mut tree, 100);
            visits(&tree)
        });
        b.iter_mut().for_each(|v| v.0 = v.0 % size * size + v.0 / size);
        a.sort();
        b.sort();
        assert_eq!(a, b, "{p:?}");
    }
}

// ---- Noise ----

#[test]
fn noise_is_new_after_every_move_and_always_mixed_into_clean_priors() {
    let mut tree = Tree::new(Game::new(7, true), CONFIG, 3);
    tree.use_noise(true);
    let (mut last, mut kept) = (Vec::new(), 0);
    for _ in 0..15 {
        kept += (tree.visits > 0.0) as u32;
        search(&mut tree, 50);
        // The priors are still exactly what the network says about this position.
        let mut fresh = Tree::new(tree.game.clone(), CONFIG, 9);
        search(&mut fresh, 1);
        assert_eq!(tree.root_priors(), fresh.root_priors());
        // What is left after taking a clean prior out must be shares: none negative, adding up to 1.
        assert_eq!(tree.noisy.len(), tree.root_priors().len(), "a search without noise");
        let noise: Vec<f32> = tree.noisy.iter().zip(fresh.root_priors()).map(|(x, p)| (x - 0.75 * p) / 0.25).collect();
        assert!((noise.iter().sum::<f32>() - 1.0).abs() < 1e-4 && noise.iter().all(|&x| x > -1e-5));
        // Compare by action: a stone played since then only takes one out.
        let by_action: HashMap<u8, f32> = tree.root_actions().iter().copied().zip(noise).collect();
        let same = |old: &HashMap<u8, f32>| by_action.iter().filter(|(a, x)| old.get(a).is_some_and(|y| (*x - y).abs() < 1e-6 && **x > 1e-3)).count();
        assert!(last.last().is_none_or(|old| same(old) < 5), "the noise was not renewed");
        last.push(by_action);
        // More simulations on the same root keep its noise.
        let noisy = tree.noisy.clone();
        search(&mut tree, 5);
        assert_eq!(tree.noisy, noisy);
        let a = most_visited(&tree);
        tree.play(a).unwrap();
    }
    assert!(kept > 10);
}

#[test]
fn noise_changes_only_the_searches_that_ask_for_it() {
    let run = |seed, asked: [bool; 2]| {
        let mut tree = Tree::new(Game::new(7, true), CONFIG, seed);
        let mut found = Vec::new();
        for (on, action) in asked.into_iter().zip([24, 25]) {
            tree.use_noise(on);
            search(&mut tree, 200);
            found.push(visits(&tree));
            tree.play(action).unwrap();
        }
        found
    };
    let quiet = run(1, [false, false]);
    assert_eq!(quiet, run(2, [false, false]), "evaluation doesn't depend on the seed");
    assert_eq!(run(1, [true, true]), run(1, [true, true]));
    let (a, b) = (run(1, [true, true]), run(2, [true, true]));
    assert!(a[0] != b[0] && a[1] != b[1]);
    let late = run(1, [false, true]);
    assert!(late[0] == quiet[0] && late[1] != quiet[1]);
}

// ---- Several positions at once ----

#[test]
fn several_leaves_at_once_leave_no_trace() {
    let mut rng = Random::new(9);
    let mut blocked = 0;
    for size in [3, 5, 7] {
        let mut tree = Tree::new(Game::new(size, true), CONFIG, 1);
        while tree.game.winner().is_none() {
            for _ in 0..40 {
                let mut leaves = Vec::new();
                while leaves.len() < 8 {
                    match tree.step() {
                        Step::Evaluate(leaf) => {
                            assert!(!leaves.contains(&leaf));
                            leaves.push(leaf);
                        }
                        Step::Blocked => {
                            blocked += 1;
                            break;
                        }
                        Step::Finished => {}
                    }
                    if tree.counts.simulations > 2000 {
                        break; // nearly every line is finished
                    }
                }
                if !leaves.is_empty() {
                    assert!(tree.play(tree.game.actions()[0]).is_err(), "can't move while results are due");
                }
                // Results may come back in any order.
                while !leaves.is_empty() {
                    let leaf = leaves.swap_remove(rng.below(leaves.len()));
                    answer(&mut tree, leaf);
                }
            }
            check_all(&tree); // compares sums exactly
            let a = most_visited(&tree);
            tree.play(a).unwrap();
        }
        assert!(tree.lines.len() <= 9, "lines are reused");
    }
    assert!(blocked > 0);
}

/// By hand: with equal priors and values, waiting positions must push the next simulations to other moves.
#[test]
fn waiting_simulations_count_as_losses() {
    let mut tree = Tree::new(Game::new(3, false), CONFIG, 1);
    search_blind(&mut tree, 1);
    for expected in 0..9 {
        let Step::Evaluate(leaf) = tree.step() else { panic!() };
        assert_eq!(tree.lines[tree.waiting - 1].moves, [expected]);
        assert_eq!(leaf, Leaf(expected + 1));
    }
    assert_eq!(tree.step(), Step::Blocked);
    assert_eq!(tree.visits, 1.0);
}

#[test]
fn bad_results_are_refused_and_change_nothing() {
    let mut tree = Tree::new(Game::new(7, true), CONFIG, 1);
    let Step::Evaluate(leaf) = tree.step() else { panic!() };
    assert!(tree.deliver(leaf, &[f32::NAN; 50], 0.0).is_err());
    assert!(tree.deliver(leaf, &[0.0; 50], f32::NAN).is_err());
    assert!(tree.deliver(leaf, &[0.0; 50], 1.5).is_err());
    assert!(tree.deliver(leaf, &[0.0; 49], 0.0).is_err());
    assert_eq!(tree.visits, 0.0);
    assert!(tree.deliver(leaf, &[0.0; 50], 0.0).is_ok());
    assert!(tree.deliver(leaf, &[0.0; 50], 0.0).is_err(), "the same result twice");
    assert!(tree.play(49).is_err() && tree.play(200).is_err(), "swap is not legal yet");
    assert_eq!(tree.visits, 1.0);
}
