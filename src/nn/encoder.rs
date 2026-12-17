//! Encodes a position and its history into lc0's 112 input planes.
use super::policy::{FLIP, MIRROR, TRANSPOSE};
use super::proto::fmt;
use crate::chess::history::Entry;
use crate::chess::{Board, Color, Piece};

pub const PLANES: usize = 112;
const AUX: usize = 104;

/// The 112 planes as bitboards (a1 = bit 0, seen from the side to move). Every plane holds
/// 0 or 1, except plane 109, which is `rule50` everywhere.
#[derive(Clone, Copy)]
pub struct Planes {
    pub masks: [u64; PLANES],
    pub rule50: f32,
    /// Symmetry applied for canonical formats; needed to read the policy back.
    pub transform: u8,
}

/// What to put in the history planes before the first known position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FillHistory {
    No,
    /// Repeat the oldest position, unless it is the standard starting position.
    FenOnly,
    Always,
}

pub fn is_canonical(format: i32) -> bool {
    format >= fmt::INPUT_CANONICAL
}
fn is_armageddon(format: i32) -> bool {
    format == fmt::INPUT_CANONICAL_HECTOPLIES_ARMAGEDDON || format == fmt::INPUT_CANONICAL_V2_ARMAGEDDON
}

fn flip_files(mut v: u64) -> u64 {
    v = (v >> 1) & 0x5555_5555_5555_5555 | (v & 0x5555_5555_5555_5555) << 1;
    v = (v >> 2) & 0x3333_3333_3333_3333 | (v & 0x3333_3333_3333_3333) << 2;
    (v >> 4) & 0x0F0F_0F0F_0F0F_0F0F | (v & 0x0F0F_0F0F_0F0F_0F0F) << 4
}

/// Reflects along the a1-h8-perpendicular diagonal (a1 and h8 swap).
fn transpose(mut v: u64) -> u64 {
    v = (v & 0xAA00_AA00_AA00_AA00) >> 9 | (v & 0x0055_0055_0055_0055) << 9 | v & 0x55AA_55AA_55AA_55AA;
    v = (v & 0xCCCC_0000_CCCC_0000) >> 18 | (v & 0x0000_3333_0000_3333) << 18 | v & 0x3333_CCCC_3333_CCCC;
    (v & 0xF0F0_F0F0_0000_0000) >> 36 | (v & 0x0000_0000_0F0F_0F0F) << 36 | v & 0x0F0F_0F0F_F0F0_F0F0
}

fn transform_mask(mut v: u64, t: u8) -> u64 {
    if t & FLIP != 0 {
        v = flip_files(v);
    }
    if t & MIRROR != 0 {
        v = v.swap_bytes();
    }
    if t & TRANSPOSE != 0 {
        v = transpose(v);
    }
    v
}

/// Picks the symmetry that puts our king in a canonical region of the board.
pub fn choose_transform(b: &Board) -> u8 {
    if b.has_castling() {
        return 0;
    }
    let view = |v: u64| if b.stm == Color::White { v } else { v.swap_bytes() };
    let mut king = view(b.of(b.stm, Piece::King));
    let mut t = 0;
    if king & 0x0F0F_0F0F_0F0F_0F0F != 0 {
        t |= FLIP;
        king = flip_files(king);
    }
    if b.pieces[0] != 0 {
        return t;
    }
    if king & 0xFFFF_FFFF_0000_0000 != 0 {
        t |= MIRROR;
        king = king.swap_bytes();
    }
    if king & 0xE0C0_8000 != 0 {
        t |= TRANSPOSE;
    } else if king & 0x1020_4080 != 0 {
        // On the diagonal: use the first piece set that is not symmetric.
        let [_, n, bi, r, q, k] = b.pieces;
        for set in [b.occupied(), b.colors[b.stm as usize], k, q, r, n, bi] {
            let v = transform_mask(view(set), t);
            match v.cmp(&transpose(v)) {
                std::cmp::Ordering::Less => break,
                std::cmp::Ordering::Greater => return t | TRANSPOSE,
                std::cmp::Ordering::Equal => {}
            }
        }
    }
    t
}

/// Encodes the last position of `history` (oldest first).
pub fn encode(format: i32, history: &[Entry], fill: FillHistory) -> Planes {
    let last = history.last().expect("history is never empty");
    let b = &last.board;
    let us = b.stm;
    let view = |v: u64| if us == Color::White { v } else { v.swap_bytes() };
    let canonical = is_canonical(format);
    let mut p = Planes { masks: [0; PLANES], rule50: b.rule50 as f32, transform: 0 };

    let rights = [b.castling_rook(us, 1), b.castling_rook(us, 0), b.castling_rook(!us, 1), b.castling_rook(!us, 0)];
    if format == fmt::INPUT_CLASSICAL {
        for (i, r) in rights.iter().enumerate() {
            p.masks[AUX + i] = if r.is_some() { !0 } else { 0 };
        }
    } else {
        for (i, r) in rights.iter().enumerate() {
            p.masks[AUX + i % 2] |= r.map_or(0, |sq| view(1 << sq));
        }
    }
    if canonical {
        p.transform = choose_transform(b);
        p.masks[AUX + 4] = b.ep_square().map_or(0, |sq| 1 << (56 + (sq & 7)));
    } else if us == Color::Black {
        p.masks[AUX + 4] = !0;
    }
    if format >= fmt::INPUT_CANONICAL_HECTOPLIES {
        p.rule50 /= 100.0;
    }
    if is_armageddon(format) && us == Color::Black {
        p.masks[AUX + 6] = !0;
    }
    p.masks[AUX + 5] = !0;
    p.masks[AUX + 7] = !0;

    let only_repeats = format == fmt::INPUT_CANONICAL_V2 || format == fmt::INPUT_CANONICAL_V2_ARMAGEDDON;
    let mut idx = history.len() as isize - 1;
    let mut slot = 0;
    while slot < 8 {
        let e = &history[idx.max(0) as usize];
        let h = &e.board;
        if canonical && h.castling_rights() != b.castling_rights() {
            break;
        }
        if canonical && idx != history.len() as isize - 1 && h.ep_square().is_some() {
            break;
        }
        if idx < 0 {
            // With an en passant square the previous position is known even without history.
            let known = idx == -1 && h.ep_square().is_some();
            if fill == FillHistory::No && !known || fill == FillHistory::FenOnly && *h == Board::startpos() {
                break;
            }
        }
        if only_repeats && e.repetitions == 0 && slot > 0 {
            if h.rule50 == 0 || idx < 0 {
                break;
            }
            idx -= 1;
            continue;
        }
        let planes = &mut p.masks[slot * 13..(slot + 1) * 13];
        for (c, base) in [(us, 0), (!us, 6)] {
            for (i, piece) in Piece::ALL.into_iter().enumerate() {
                planes[base + i] = view(h.of(c, piece));
            }
        }
        if e.repetitions > 0 {
            planes[12] = !0;
        }
        if let (true, Some(ep)) = (idx < 0, h.ep_square()) {
            // Undo the double pawn push that created the en passant square.
            let pushed = (1u64 << (ep ^ 8)) | if ep < 32 { 1 << (ep - 8) } else { 1 << (ep + 8) };
            planes[if h.stm == us { 6 } else { 0 }] ^= view(pushed);
        }
        if canonical && h.rule50 == 0 {
            break;
        }
        idx -= 1;
        slot += 1;
    }
    if p.transform != 0 {
        for m in &mut p.masks[..=AUX + 4] {
            *m = transform_mask(*m, p.transform);
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::History;
    use crate::nn::policy::transform_square;

    fn history(fen: &str, moves: &[&str]) -> History {
        let mut h = History::new(Board::from_fen(fen).unwrap());
        for m in moves {
            let m = h.last().parse_uci(m).unwrap();
            h.play(m);
        }
        h
    }

    #[test]
    fn startpos_matches_lc0() {
        let p = encode(1, history(crate::chess::STARTPOS, &[]).entries(), FillHistory::FenOnly);
        assert_eq!(p.masks[0], 0xFF00);
        assert_eq!(p.masks[1], 1 << 1 | 1 << 6);
        assert_eq!(p.masks[4], 1 << 3);
        assert_eq!(p.masks[5], 1 << 4);
        assert_eq!(p.masks[11], 1 << 60);
        assert!(p.masks[13..104].iter().all(|&m| m == 0));
        assert_eq!(p.masks[104..], [!0, !0, !0, !0, 0, !0, 0, !0]);
        assert_eq!(p.rule50, 0.0);
    }

    #[test]
    fn black_sees_a_mirrored_board() {
        let p = encode(1, history(crate::chess::STARTPOS, &["e2e4"]).entries(), FillHistory::FenOnly);
        assert_eq!(p.masks[0], 0xFF00);
        assert_eq!(p.masks[6], 0x00EF_0010_0000_0000); // White pawn on e4 shows up on e5.
        assert_eq!(p.masks[13 + 6], 0x00FF_0000_0000_0000);
        assert_eq!(p.masks[108], !0);
    }

    #[test]
    fn en_passant_reveals_previous_position() {
        let fen = "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3";
        let p = encode(1, history(fen, &[]).entries(), FillHistory::No);
        assert_eq!(p.masks[6] ^ p.masks[13 + 6], 1 << (36) | 1 << (52)); // e4 and e2, mirrored.
        assert_eq!(p.masks[26], 0);
    }

    #[test]
    fn transforms_agree_between_planes_and_moves() {
        for t in 0..8 {
            for sq in 0..64 {
                assert_eq!(transform_mask(1 << sq, t), 1 << transform_square(sq, t));
            }
        }
        // Our king always ends up on the e-h files and, without pawns, in the h1-e1-e4 triangle.
        for sq in 0..64u8 {
            let king = crate::chess::moves::square_name(sq);
            let mut b = [['1'; 8]; 8];
            b[7 - (sq >> 3) as usize][(sq & 7) as usize] = 'K';
            let far = if sq >> 3 > 3 { 7 } else { 0 };
            b[far][if sq & 7 > 3 { 0 } else { 7 }] = 'k';
            let rows: Vec<String> = b.iter().map(|r| r.iter().collect()).collect();
            let h = History::new(Board::from_fen(&format!("{} w - - 0 1", rows.join("/"))).unwrap());
            let p = encode(3, h.entries(), FillHistory::No);
            assert_eq!(p.masks[5] & !0x1030_70F0, 0, "king on {king}");
        }
    }
}
