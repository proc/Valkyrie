//! lc0's 1858-entry policy indexing.
use crate::chess::{Board, Color, Move, Piece};
use std::sync::LazyLock;

pub const POLICY_SIZE: usize = 1858;
const FIRST_PROMOTION: usize = 1792;

/// Squares are flipped/mirrored/transposed for canonical input formats; see `encoder`.
pub const FLIP: u8 = 1;
pub const MIRROR: u8 = 2;
pub const TRANSPOSE: u8 = 4;

struct Index {
    /// `[from][to]` for every queen or knight move on the board, in from-then-to order.
    base: Box<[[u16; 64]; 64]>,
    /// `[from file][to file][q, r, b]`; knight promotions use the base move.
    promotion: [[[u16; 3]; 8]; 8],
}

static INDEX: LazyLock<Index> = LazyLock::new(|| {
    let mut base = Box::new([[u16::MAX; 64]; 64]);
    let mut n = 0;
    for from in 0..64i32 {
        for to in 0..64i32 {
            let (dx, dy) = ((from % 8 - to % 8).abs(), (from / 8 - to / 8).abs());
            if from != to && (dx == 0 || dy == 0 || dx == dy || dx * dy == 2) {
                base[from as usize][to as usize] = n;
                n += 1;
            }
        }
    }
    debug_assert_eq!(n as usize, FIRST_PROMOTION);
    let mut promotion = [[[u16::MAX; 3]; 8]; 8];
    for (from, row) in promotion.iter_mut().enumerate() {
        for (to, cell) in row.iter_mut().enumerate().filter(|(to, _)| to.abs_diff(from) <= 1) {
            let _ = to;
            for p in cell {
                *p = n;
                n += 1;
            }
        }
    }
    debug_assert_eq!(n as usize, POLICY_SIZE);
    Index { base, promotion }
});

#[inline]
pub fn transform_square(mut sq: u8, transform: u8) -> u8 {
    if transform & FLIP != 0 {
        sq ^= 7;
    }
    if transform & MIRROR != 0 {
        sq ^= 56;
    }
    if transform & TRANSPOSE != 0 {
        sq = (7 - (sq & 7)) * 8 + (7 - (sq >> 3));
    }
    sq
}

/// Index of a legal move in the policy vector, from the side to move's point of view.
#[inline]
pub fn policy_index(board: &Board, m: Move, transform: u8) -> usize {
    let (mut from, mut to) = (m.from(), m.to());
    if board.stm == Color::Black {
        from ^= 56;
        to ^= 56;
    }
    if transform != 0 {
        from = transform_square(from, transform);
        to = transform_square(to, transform);
    }
    let slot = match m.promotion() {
        None | Some(Piece::Knight) => return INDEX.base[from as usize][to as usize] as usize,
        Some(Piece::Queen) => 0,
        Some(Piece::Rook) => 1,
        _ => 2,
    };
    INDEX.promotion[from as usize & 7][to as usize & 7][slot] as usize
}

/// For the convolutional head: where each policy entry sits in the `[square][plane]` output.
pub fn conv_policy_map(planes: usize) -> Vec<u32> {
    let mut map = vec![u32::MAX; POLICY_SIZE];
    const DIRS: [(i32, i32); 8] = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)];
    const KNIGHT: [(i32, i32); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
    let slides = DIRS.iter().flat_map(|&(x, y)| (1..8).map(move |n| (x * n, y * n)));
    for (plane, (dx, dy)) in slides.chain(KNIGHT).enumerate() {
        for from in 0..64i32 {
            let (f, r) = (from % 8 + dx, from / 8 + dy);
            if (0..8).contains(&f) && (0..8).contains(&r) {
                let idx = INDEX.base[from as usize][(r * 8 + f) as usize];
                map[idx as usize] = (from as usize * planes + plane) as u32;
            }
        }
    }
    for (d, df) in [-1i32, 0, 1].into_iter().enumerate() {
        // The promotion planes are ordered rook, bishop, queen.
        for (p, slot) in [1, 2, 0].into_iter().enumerate() {
            for file in 0..8i32 {
                if (0..8).contains(&(file + df)) {
                    let idx = INDEX.promotion[file as usize][(file + df) as usize][slot];
                    map[idx as usize] = ((48 + file as usize) * planes + 64 + d * 3 + p) as u32;
                }
            }
        }
    }
    map
}

/// For the attention head: positions in the 64x64 from-to matrix followed by the 8x8x3 promotions.
pub fn attention_policy_map() -> Vec<u32> {
    let mut map = vec![u32::MAX; POLICY_SIZE];
    for from in 0..64 {
        for to in 0..64 {
            if let Some(m) = map.get_mut(INDEX.base[from][to] as usize) {
                *m = (from * 64 + to) as u32;
            }
        }
    }
    for from in 0..8 {
        for to in 0..8 {
            for p in 0..3 {
                if let Some(m) = map.get_mut(INDEX.promotion[from][to][p] as usize) {
                    *m = (4096 + from * 24 + to * 3 + p) as u32;
                }
            }
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_indices() {
        let at = |s: &str| s.parse::<shakmaty::Square>().unwrap() as usize;
        // Spot values from lc0's move table.
        for (from, to, i) in [("a1", "b1", 0), ("a1", "h8", 22), ("b1", "a1", 23), ("h1", "a1", 171), ("a2", "a1", 194)]
        {
            assert_eq!(INDEX.base[at(from)][at(to)], i, "{from}{to}");
        }
        assert_eq!(INDEX.base[at("h8")][at("g8")], 1791);
        assert_eq!(INDEX.promotion[7][7], [1855, 1856, 1857]);
        let b = Board::from_fen("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1").unwrap();
        let m = b.parse_uci("e8g8").unwrap();
        assert_eq!(policy_index(&b, m, 0), INDEX.base[at("e1")][at("h1")] as usize);
    }

    #[test]
    fn maps_are_injective() {
        for mut map in [conv_policy_map(80), attention_policy_map()] {
            assert!(!map.contains(&u32::MAX));
            map.sort();
            map.dedup();
            assert_eq!(map.len(), POLICY_SIZE);
        }
    }
}
