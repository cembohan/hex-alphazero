pub const MIN_SIZE: u8 = 3;
pub const MAX_SIZE: u8 = 11;

/// Red connects the top row to the bottom row, Blue the left column to the right column.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Side {
    Red = 0,
    Blue = 1,
}

impl Side {
    pub fn other(self) -> Side {
        match self {
            Side::Red => Side::Blue,
            Side::Blue => Side::Red,
        }
    }
}

/// Masks that depend only on the board size.
struct Geometry {
    full: u128,
    /// The two edges each side must connect: top and bottom row for Red, first and last column for Blue.
    edges: [[u128; 2]; 2],
}

/// Indexed by board size; sizes below `MIN_SIZE` are never used.
static GEOMETRY: [Geometry; MAX_SIZE as usize + 1] = {
    const UNUSED: Geometry = Geometry { full: 0, edges: [[0; 2]; 2] };
    let mut table = [UNUSED; MAX_SIZE as usize + 1];
    let mut n = MIN_SIZE as usize;
    while n <= MAX_SIZE as usize {
        let row = (1u128 << n) - 1;
        let mut column = 0;
        let mut r = 0;
        while r < n {
            column |= 1 << (r * n);
            r += 1;
        }
        let edges = [[row, row << (n * (n - 1))], [column, column << (n - 1)]];
        table[n] = Geometry { full: (1 << (n * n)) - 1, edges };
        n += 1;
    }
    table
};

/// Stones as bitboards: bit `row * size + column` is set if a stone is there.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Board {
    /// The stones of Red and of Blue.
    pub stones: [u128; 2],
    size: u8,
}

/// Visit the index of every set bit, lowest first.
pub fn cells(mut bits: u128) -> impl Iterator<Item = u8> {
    std::iter::from_fn(move || {
        if bits == 0 {
            return None;
        }
        let cell = bits.trailing_zeros() as u8;
        bits &= bits - 1; // clear the lowest set bit
        Some(cell)
    })
}

/// `group` plus all its neighbours. The neighbours of (r, c) are (r-1, c), (r-1, c+1), (r, c+1),
/// (r+1, c), (r+1, c-1) and (r, c-1). Bits below the last row are left for the caller to mask off.
macro_rules! grow {
    ($group:expr, $n:expr, $first:expr, $last:expr) => {{
        let (g, n) = ($group, $n);
        // A step to the right can't land in the first column, nor one to the left in the last.
        let right = (g << 1 | g >> (n - 1)) & !$first;
        let left = (g >> 1 | g << (n - 1)) & !$last;
        g | g << n | g >> n | right | left
    }};
}

/// All `stones` connected to `start`, which must be some of them.
macro_rules! flood {
    ($start:expr, $stones:expr, $n:expr, $first:expr, $last:expr) => {{
        let mut group = $start;
        loop {
            let next = grow!(group, $n, $first, $last) & $stones;
            if next == group {
                break group;
            }
            group = next;
        }
    }};
}

/// The cheapest ways for a side to connect its edges.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Routes {
    /// How many more stones it needs, if the opponent never answers. 0 if it is connected.
    pub distance: u8,
    /// Every vacant cell on some way that needs only that many.
    pub cells: u128,
}

/// `Routes` by spreading out from both edges, one new stone at a time. The number type is a parameter
/// because 64 bits are enough up to 8 x 8, and faster.
macro_rules! routes {
    ($int:ty, $edges:expr, $own:expr, $vacant:expr, $n:expr, $first:expr, $last:expr) => {{
        let (own, vacant, n, first, last) = ($own as $int, $vacant as $int, $n, $first as $int, $last as $int);
        let [from, to] = $edges.map(|edge| edge as $int);
        // Everything reached with one more stone than `reached`. A new stone also brings the group it touches.
        let further = |reached: $int, edge: $int| {
            let new = (grow!(reached, n, first, last) | edge) & vacant & !reached;
            let touched = reached | new | (grow!(new, n, first, last) & own);
            flood!(touched, touched | own, n, first, last)
        };
        // layers[k]: reached from the first edge with k stones.
        let mut layers = [0 as $int; <$int>::BITS as usize];
        layers[0] = flood!(own & from, own, n, first, last);
        let mut distance = 0;
        while layers[distance] & to == 0 {
            layers[distance + 1] = further(layers[distance], from);
            distance += 1;
        }
        // A cell is on a shortest way if the stones up to it from both sides, itself in both, add up.
        let (mut cells, mut back) = (0, flood!(own & to, own, n, first, last));
        for k in (1..=distance).rev() {
            back = further(back, to);
            cells |= back & layers[k] & vacant;
        }
        Routes { distance: distance as u8, cells: cells as u128 }
    }};
}

impl Board {
    pub fn empty(size: u8) -> Self {
        assert!((MIN_SIZE..=MAX_SIZE).contains(&size), "size must be {MIN_SIZE} to {MAX_SIZE}, got {size}");
        Board { stones: [0, 0], size }
    }

    pub fn size(&self) -> u8 {
        self.size
    }

    pub fn num_cells(&self) -> u8 {
        self.size * self.size
    }

    fn geometry(&self) -> &'static Geometry {
        &GEOMETRY[self.size as usize]
    }

    /// Every cell that exists on this board.
    pub fn mask(&self) -> u128 {
        self.geometry().full
    }

    pub fn occupied(&self) -> u128 {
        self.stones[0] | self.stones[1]
    }

    pub fn vacant(&self) -> u128 {
        self.mask() & !self.occupied()
    }

    /// The two edges this side must connect.
    pub fn edges(&self, side: Side) -> [u128; 2] {
        self.geometry().edges[side as usize]
    }

    /// The cells next to `cell`: at most 6.
    pub fn neighbours(&self, cell: u8) -> u128 {
        let [first, last] = self.edges(Side::Blue);
        let bit = 1u128 << cell;
        grow!(bit, self.size, first, last) & self.mask() & !bit
    }

    /// This side's stones that are connected to `start`, which must be some of them.
    fn group(&self, side: Side, start: u128) -> u128 {
        let stones = self.stones[side as usize];
        let [first, last] = self.edges(Side::Blue);
        // Up to 8 x 8 everything fits in 64 bits, which is a good deal faster.
        if self.size <= 8 {
            flood!(start as u64, stones as u64, self.size, first as u64, last as u64) as u128
        } else {
            flood!(start, stones, self.size, first, last)
        }
    }

    /// Has this side connected its two edges?
    pub fn connected(&self, side: Side) -> bool {
        let [from, to] = self.edges(side);
        self.group(side, self.stones[side as usize] & from) & to != 0
    }

    /// The same, if it was not connected before its stone on `cell`. Usually much faster, because the
    /// connection must run through that stone and most groups are small.
    pub fn connected_by(&self, side: Side, cell: u8) -> bool {
        let stones = self.stones[side as usize];
        let [from, to] = self.edges(side);
        if stones & from == 0 || stones & to == 0 {
            return false;
        }
        let group = self.group(side, 1 << cell);
        group & from != 0 && group & to != 0
    }

    /// This side's shortest ways to connect. The opponent must not have connected, or there are none.
    pub fn routes(&self, side: Side) -> Routes {
        let (edges, own, vacant) = (self.edges(side), self.stones[side as usize], self.vacant());
        let [first, last] = self.edges(Side::Blue);
        if self.size <= 8 {
            routes!(u64, edges, own, vacant, self.size, first, last)
        } else {
            routes!(u128, edges, own, vacant, self.size, first, last)
        }
    }

    /// Mirrored along the main diagonal, (r, c) to (c, r), with the colours exchanged. Every rule stays
    /// the same, because each side's edges move along with its stones.
    pub fn mirrored(&self) -> Self {
        let n = self.size;
        let flip = |bits| cells(bits).fold(0, |out, cell| out | 1u128 << (cell % n * n + cell / n));
        Board { stones: [flip(self.stones[1]), flip(self.stones[0])], size: n }
    }

    /// Turned by 180 degrees. Both sides keep their edges.
    pub fn rotated(&self) -> Self {
        let turn = |bits: u128| bits.reverse_bits() >> (128 - self.num_cells() as u32);
        Board { stones: self.stones.map(turn), size: self.size }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Random;

    /// Slow and obvious versions to compare with.
    fn neighbour_list(n: i32, cell: i32) -> Vec<i32> {
        let (r, c) = (cell / n, cell % n);
        [(r - 1, c), (r - 1, c + 1), (r, c + 1), (r + 1, c), (r + 1, c - 1), (r, c - 1)]
            .into_iter()
            .filter(|&(r, c)| r >= 0 && r < n && c >= 0 && c < n)
            .map(|(r, c)| r * n + c)
            .collect()
    }

    fn slow_connected(b: &Board, side: Side) -> bool {
        let n = b.size as i32;
        let along = |cell: i32| if side == Side::Red { cell / n } else { cell % n };
        let mine = |cell: i32| b.stones[side as usize] >> cell & 1 == 1;
        let mut todo: Vec<i32> = (0..n * n).filter(|&x| along(x) == 0 && mine(x)).collect();
        let mut seen = todo.clone();
        while let Some(cell) = todo.pop() {
            if along(cell) == n - 1 {
                return true;
            }
            for next in neighbour_list(n, cell) {
                if mine(next) && !seen.contains(&next) {
                    seen.push(next);
                    todo.push(next);
                }
            }
        }
        false
    }

    #[test]
    fn neighbours_match_the_list_and_are_symmetric() {
        for n in MIN_SIZE..=MAX_SIZE {
            let b = Board::empty(n);
            for cell in 0..b.num_cells() {
                let expected = neighbour_list(n as i32, cell as i32).iter().fold(0, |bits, &x| bits | 1u128 << x);
                assert_eq!(b.neighbours(cell), expected, "size {n}, cell {cell}");
                assert!(cells(b.neighbours(cell)).all(|x| b.neighbours(x) >> cell & 1 == 1));
            }
        }
    }

    /// Fill boards stone by stone and compare every win check on the way.
    #[test]
    fn win_checks_agree_and_full_boards_have_one_winner() {
        let mut rng = Random::new(1);
        for n in MIN_SIZE..=MAX_SIZE {
            for _ in 0..300 {
                let mut b = Board::empty(n);
                let mut won = [false; 2];
                while b.vacant() != 0 {
                    let free: Vec<u8> = cells(b.vacant()).collect();
                    let cell = free[rng.below(free.len())];
                    let side = if rng.below(2) == 0 { Side::Red } else { Side::Blue };
                    b.stones[side as usize] |= 1 << cell;
                    let now = b.connected(side);
                    assert_eq!(now, slow_connected(&b, side), "{b:?}");
                    if !won[side as usize] {
                        assert_eq!(b.connected_by(side, cell), now, "{b:?}");
                    }
                    won[side as usize] = now;
                }
                assert!(won[0] != won[1], "{b:?}");
                assert_eq!([Side::Red, Side::Blue].map(|s| b.connected(s)), won);
            }
        }
    }

    /// Distances between cells by relaxing until nothing changes, then the definition of `Routes` itself.
    fn slow_routes(b: &Board, side: Side) -> Routes {
        const FAR: u32 = 1000;
        let (n, [from, to]) = (b.size as i32, b.edges(side));
        let cost = |x: i32| match (b.stones[side as usize] >> x & 1, b.vacant() >> x & 1) {
            (1, _) => 0,
            (_, 1) => 1,
            _ => FAR,
        };
        let reach = |edge: u128| {
            let mut d: Vec<u32> = (0..n * n).map(|x| if edge >> x & 1 == 1 { cost(x) } else { FAR }).collect();
            loop {
                let before = d.clone();
                for x in 0..n * n {
                    let near = neighbour_list(n, x).into_iter().map(|y| d[y as usize]).min().unwrap();
                    d[x as usize] = d[x as usize].min(near + cost(x));
                }
                if d == before {
                    return d;
                }
            }
        };
        let (a, z) = (reach(from), reach(to));
        let distance = (0..n * n).filter(|x| to >> x & 1 == 1).map(|x| a[x as usize]).min().unwrap();
        let on = |x: &i32| cost(*x) == 1 && a[*x as usize] + z[*x as usize] == distance + 1;
        Routes { distance: distance as u8, cells: (0..n * n).filter(on).fold(0, |bits, x| bits | 1 << x) }
    }

    #[test]
    fn routes_match_the_slow_version() {
        let mut rng = Random::new(4);
        for n in MIN_SIZE..=MAX_SIZE {
            for _ in 0..60 {
                let mut b = Board::empty(n);
                let red_share = 1 + rng.below(9);
                loop {
                    for side in [Side::Red, Side::Blue] {
                        assert_eq!(b.routes(side), slow_routes(&b, side), "{side:?} {b:?}");
                    }
                    let free: Vec<u8> = cells(b.vacant()).collect();
                    for _ in 0..1 + rng.below(n as usize) {
                        let side = if rng.below(10) < red_share { Side::Red } else { Side::Blue };
                        b.stones[side as usize] |= 1 << free[rng.below(free.len())] & !b.occupied();
                    }
                    if b.connected(Side::Red) || b.connected(Side::Blue) {
                        break;
                    }
                }
            }
        }
    }

    #[test]
    fn the_longest_winding_path_is_followed() {
        // Red snakes through all of 11 x 11: full rows 0, 2, 4, ..., joined at alternating ends.
        let mut b = Board::empty(11);
        for r in (0..11).step_by(2) {
            b.stones[0] |= ((1 << 11) - 1) << (r * 11);
        }
        for r in (1..11).step_by(2) {
            assert!(!b.connected(Side::Red));
            b.stones[0] |= 1 << (r * 11 + if r % 4 == 1 { 10 } else { 0 });
        }
        assert!(b.connected(Side::Red) && !b.connected(Side::Blue));
    }

    #[test]
    fn mirror_and_rotation_keep_the_result() {
        let mut rng = Random::new(2);
        for n in MIN_SIZE..=MAX_SIZE {
            for _ in 0..200 {
                let mut b = Board::empty(n);
                for cell in 0..b.num_cells() {
                    b.stones[rng.below(2)] |= 1 << cell;
                }
                let red = b.connected(Side::Red);
                assert_eq!(b.rotated().connected(Side::Red), red);
                assert_eq!(b.mirrored().connected(Side::Blue), red);
                assert_eq!(b.rotated().rotated(), b);
                assert_eq!(b.mirrored().mirrored(), b);
            }
        }
    }
}
