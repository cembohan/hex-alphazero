//! Speed of random games on one thread:  cargo run --release --example playouts [size]
use hex_core::{cells, Position, Random, Side};
use std::time::Instant;

fn main() {
    let size = std::env::args().nth(1).map_or(7, |s| s.parse().expect("a board size"));
    measure("win check after every move", size, by_move);
    measure("fill the board, check once", size, by_filling);
}

fn measure(name: &str, size: u8, playout: fn(Position, &mut Random) -> Side) {
    const GAMES: u32 = 3_000_000;
    let (start, mut rng) = (Position::new(size, false), Random::new(1));
    let clock = Instant::now();
    let red = (0..GAMES).filter(|_| playout(start, &mut rng) == Side::Red).count();
    let rate = GAMES as f64 / clock.elapsed().as_secs_f64();
    println!("{size}x{size}, {name}: {:.2} million/s, Red wins {:.2}%", rate / 1e6, red as f64 * 100.0 / GAMES as f64);
}

fn free_cells(position: &Position, out: &mut [u8; 121]) -> usize {
    let mut count = 0;
    for cell in cells(position.board.vacant()) {
        out[count] = cell;
        count += 1;
    }
    count
}

fn by_move(mut p: Position, rng: &mut Random) -> Side {
    let mut free = [0; 121];
    let mut left = free_cells(&p, &mut free);
    loop {
        let i = rng.below(left);
        left -= 1;
        let cell = free[i];
        free[i] = free[left];
        if p.apply(cell) {
            return p.side.other();
        }
    }
}

/// Stones added after a win can't undo it, and a full board has exactly one winner, so this gives the
/// same results.
fn by_filling(mut p: Position, rng: &mut Random) -> Side {
    let mut free = [0; 121];
    let mut left = free_cells(&p, &mut free);
    let (mut now, mut next) = (p.side as usize, p.side.other() as usize);
    while left > 0 {
        let i = rng.below(left);
        left -= 1;
        p.board.stones[now] |= 1 << free[i];
        free[i] = free[left];
        std::mem::swap(&mut now, &mut next);
    }
    if p.board.connected(Side::Red) {
        Side::Red
    } else {
        Side::Blue
    }
}
