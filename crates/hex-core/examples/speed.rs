//! Speed of the ladder players on one thread:  cargo run --release --example speed
use hex_core::{AlphaBeta, Game, Random, G8};
use std::time::Instant;

/// A random position with this many stones in which nobody can win at once, so that g8 has to search.
fn position(stones: usize, rng: &mut Random) -> Game {
    loop {
        let mut g = Game::new(7, false);
        while g.history().len() < stones && g.winner().is_none() {
            let actions = g.actions();
            g.play(actions[rng.below(actions.len())]).unwrap();
        }
        if g.winner().is_none() && G8::new(1, 0).search(&g).value.is_some() {
            return g;
        }
    }
}

fn main() {
    println!("g8, 7x7: playouts/s over 20 positions");
    for playouts in [1_000, 10_000, 100_000] {
        print!("{playouts:7} per move:");
        for stones in [2, 8, 14, 20] {
            let mut rng = Random::new(stones as u64);
            let games: Vec<Game> = (0..20).map(|_| position(stones, &mut rng)).collect();
            let mut bot = G8::new(playouts, 1);
            let start = Instant::now();
            let work: u32 = games.iter().map(|g| bot.search(g).visits.iter().sum::<u32>()).sum();
            print!("  {stones:2} stones {:9.0}", work as f64 / start.elapsed().as_secs_f64());
        }
        println!();
    }

    println!("alpha-beta, 7x7: seconds per move from 2 to 4 stones");
    let mut rng = Random::new(5);
    let games: Vec<Game> = (0..30).map(|i| position(2 + i % 3, &mut rng)).collect();
    for depth in [1, 2, 4, 6, 8] {
        let mut bot = AlphaBeta::new(depth);
        let (mut total, mut worst, mut nodes) = (0.0, 0f64, 0);
        for g in &games {
            let start = Instant::now();
            bot.search(g);
            let seconds = start.elapsed().as_secs_f64();
            (total, worst, nodes) = (total + seconds, worst.max(seconds), nodes + bot.nodes);
        }
        let count = games.len() as f64;
        println!("depth {depth}: average {:.6}, worst {worst:.6}, {:.0} positions", total / count, nodes as f64 / count);
    }
}
