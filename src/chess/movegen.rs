use super::attacks::{Bits, tables};
use super::board::{Board, Color, Piece};
use super::moves::{Move, MoveList};

/// Generates all legal moves directly, using check and pin masks.
pub fn legal_moves(b: &Board) -> MoveList {
    let t = tables();
    let mut out = MoveList::default();
    let (us, them) = (b.stm, !b.stm);
    let ours = b.colors[us as usize];
    let theirs = b.colors[them as usize];
    let occ = ours | theirs;
    let king = b.king(us);
    let checkers = b.checkers();

    let no_king = occ & !(1 << king);
    for to in Bits(t.king[king as usize] & !ours) {
        if b.attackers(to, no_king) & theirs & !(1 << to) == 0 {
            out.push(Move::new(king, to));
        }
    }
    if checkers.count_ones() > 1 {
        return out;
    }
    // Squares that resolve a check: capture the checker or block it.
    let target = match checkers {
        0 => !0,
        c => c | t.between[king as usize][c.trailing_zeros() as usize],
    };

    let [_, _, bishops, rooks, queens, _] = b.pieces;
    let snipers = ((t.bishop(king, theirs) & (bishops | queens)) | (t.rook(king, theirs) & (rooks | queens))) & theirs;
    let mut pinned = 0;
    for s in Bits(snipers) {
        let blockers = t.between[king as usize][s as usize] & ours;
        if blockers.count_ones() == 1 {
            pinned |= blockers;
        }
    }
    let allowed = |from: u8| if pinned >> from & 1 != 0 { t.line[king as usize][from as usize] } else { !0 };

    for piece in [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen] {
        for from in Bits(b.of(us, piece)) {
            let att = match piece {
                Piece::Knight => t.knight[from as usize],
                Piece::Bishop => t.bishop(from, occ),
                Piece::Rook => t.rook(from, occ),
                _ => t.bishop(from, occ) | t.rook(from, occ),
            };
            for to in Bits(att & !ours & target & allowed(from)) {
                out.push(Move::new(from, to));
            }
        }
    }

    let (up, start_rank, last_rank) = if us == Color::White { (8i8, 1, 7) } else { (-8, 6, 0) };
    for from in Bits(b.of(us, Piece::Pawn)) {
        let one = (from as i8 + up) as u8;
        let mut dests = t.pawn[us as usize][from as usize] & theirs;
        if occ >> one & 1 == 0 {
            dests |= 1 << one;
            let two = (one as i8 + up) as u8;
            if from >> 3 == start_rank && occ >> two & 1 == 0 {
                dests |= 1 << two;
            }
        }
        for to in Bits(dests & target & allowed(from)) {
            if to >> 3 == last_rank {
                for p in [Piece::Queen, Piece::Rook, Piece::Bishop, Piece::Knight] {
                    out.push(Move::promo(from, to, p));
                }
            } else {
                out.push(Move::new(from, to));
            }
        }
        if let Some(ep) = b.ep_square() {
            if t.pawn[us as usize][from as usize] >> ep & 1 != 0 && b.ep_is_legal(from) {
                out.push(Move::new(from, ep));
            }
        }
    }

    if checkers == 0 {
        for side in 0..2 {
            let Some(rook) = b.castling_rook(us, side) else { continue };
            let back = king & 56;
            let king_to = back + if side == 0 { 6 } else { 2 };
            let rook_to = back + if side == 0 { 5 } else { 3 };
            let king_path = t.between[king as usize][king_to as usize] | 1 << king_to;
            let rook_path = t.between[rook as usize][rook_to as usize] | 1 << rook_to;
            let others = occ & !(1 << king) & !(1 << rook);
            if (king_path | rook_path) & others != 0 {
                continue;
            }
            // With both pieces lifted, a rook shielding the king (Chess960) is accounted for too.
            if Bits(king_path & !(1 << king)).all(|s| b.attackers(s, others | 1 << rook_to) & theirs == 0) {
                out.push(Move::new(king, rook));
            }
        }
    }
    out
}

pub fn perft(b: &Board, depth: u32) -> u64 {
    let moves = b.legal_moves();
    match depth {
        0 => 1,
        1 => moves.len() as u64,
        _ => moves
            .iter()
            .map(|&m| {
                let mut n = *b;
                n.play(m);
                perft(&n, depth - 1)
            })
            .sum(),
    }
}
