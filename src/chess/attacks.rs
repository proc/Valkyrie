//! Attack tables. Sliders use magic bitboards whose magics are found at start-up.
use std::sync::LazyLock;

pub struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

pub struct Tables {
    pub knight: [u64; 64],
    pub king: [u64; 64],
    pub pawn: [[u64; 64]; 2],
    pub between: Box<[[u64; 64]; 64]>,
    pub line: Box<[[u64; 64]; 64]>,
    rook: Vec<Magic>,
    bishop: Vec<Magic>,
    slides: Vec<u64>,
}

static TABLES: LazyLock<Tables> = LazyLock::new(Tables::build);

const ROOK_DIRS: [(i32, i32); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, -1), (-1, 1)];

fn step(sq: i32, (df, dr): (i32, i32)) -> Option<i32> {
    let (f, r) = ((sq & 7) + df, (sq >> 3) + dr);
    ((0..8).contains(&f) && (0..8).contains(&r)).then_some(r * 8 + f)
}

fn slow_slide(sq: i32, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let mut out = 0;
    for &d in dirs {
        let mut s = sq;
        while let Some(n) = step(s, d) {
            out |= 1u64 << n;
            if occ >> n & 1 != 0 {
                break;
            }
            s = n;
        }
    }
    out
}

fn leaper(sq: i32, deltas: &[(i32, i32)]) -> u64 {
    deltas.iter().filter_map(|&d| step(sq, d)).fold(0, |a, s| a | 1 << s)
}

impl Tables {
    fn build() -> Tables {
        let kn = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
        let kg = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)];
        let mut t = Tables {
            knight: std::array::from_fn(|s| leaper(s as i32, &kn)),
            king: std::array::from_fn(|s| leaper(s as i32, &kg)),
            pawn: [
                std::array::from_fn(|s| leaper(s as i32, &[(-1, 1), (1, 1)])),
                std::array::from_fn(|s| leaper(s as i32, &[(-1, -1), (1, -1)])),
            ],
            between: Box::new([[0; 64]; 64]),
            line: Box::new([[0; 64]; 64]),
            rook: vec![],
            bishop: vec![],
            slides: vec![],
        };
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for dirs in [&ROOK_DIRS, &BISHOP_DIRS] {
            let magics = (0..64).map(|s| find_magic(s, dirs, &mut t.slides, &mut rng)).collect();
            if std::ptr::eq(dirs, &ROOK_DIRS) { t.rook = magics } else { t.bishop = magics }
        }
        for a in 0..64i32 {
            for dirs in [&ROOK_DIRS, &BISHOP_DIRS] {
                let from_a = slow_slide(a, 0, dirs);
                for b in 0..64i32 {
                    if from_a >> b & 1 != 0 {
                        let (ba, bb) = (1u64 << a, 1u64 << b);
                        t.line[a as usize][b as usize] = (from_a & slow_slide(b, 0, dirs)) | ba | bb;
                        t.between[a as usize][b as usize] = slow_slide(a, bb, dirs) & slow_slide(b, ba, dirs);
                    }
                }
            }
        }
        t
    }
}

fn find_magic(sq: i32, dirs: &[(i32, i32); 4], slides: &mut Vec<u64>, rng: &mut u64) -> Magic {
    const FILE_A: u64 = 0x0101_0101_0101_0101;
    let edges = ((0xFF | 0xFF << 56) & !(0xFFu64 << (sq & 56))) | ((FILE_A | FILE_A << 7) & !(FILE_A << (sq & 7)));
    let mask = slow_slide(sq, 0, dirs) & !edges;
    let bits = mask.count_ones();
    let shift = 64 - bits;
    let mut subsets = Vec::with_capacity(1 << bits);
    let mut occ = 0u64;
    loop {
        subsets.push((occ, slow_slide(sq, occ, dirs)));
        occ = occ.wrapping_sub(mask) & mask;
        if occ == 0 {
            break;
        }
    }
    let mut next = || {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        *rng
    };
    let mut table = vec![0u64; 1 << bits];
    'search: loop {
        let magic = next() & next() & next();
        if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
            continue;
        }
        table.fill(0); // Attack sets are never empty, so 0 marks a free slot.
        for &(occ, att) in &subsets {
            let i = (occ.wrapping_mul(magic) >> shift) as usize;
            if table[i] == 0 {
                table[i] = att;
            } else if table[i] != att {
                continue 'search;
            }
        }
        let offset = slides.len();
        slides.extend_from_slice(&table);
        return Magic { mask, magic, shift, offset };
    }
}

#[inline]
pub fn tables() -> &'static Tables {
    &TABLES
}

impl Tables {
    #[inline]
    pub fn rook(&self, sq: u8, occ: u64) -> u64 {
        self.slide(&self.rook[sq as usize], occ)
    }
    #[inline]
    pub fn bishop(&self, sq: u8, occ: u64) -> u64 {
        self.slide(&self.bishop[sq as usize], occ)
    }
    #[inline]
    fn slide(&self, m: &Magic, occ: u64) -> u64 {
        self.slides[m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize]
    }
}

/// Iterates over the set squares of a bitboard.
#[derive(Clone, Copy)]
pub struct Bits(pub u64);

impl Iterator for Bits {
    type Item = u8;
    #[inline]
    fn next(&mut self) -> Option<u8> {
        if self.0 == 0 {
            return None;
        }
        let s = self.0.trailing_zeros() as u8;
        self.0 &= self.0 - 1;
        Some(s)
    }
}
