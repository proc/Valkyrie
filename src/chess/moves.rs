use super::board::{Board, Piece};
use std::ops::Deref;

/// A move packed in 16 bits: from (6), to (6), promotion piece (3, `Piece` value or 0).
///
/// Castling is always stored as "king takes own rook", for standard chess too.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline]
    pub const fn new(from: u8, to: u8) -> Move {
        Move(from as u16 | (to as u16) << 6)
    }
    #[inline]
    pub const fn promo(from: u8, to: u8, piece: Piece) -> Move {
        Move(from as u16 | (to as u16) << 6 | (piece as u16) << 12)
    }
    #[inline]
    pub const fn from(self) -> u8 {
        (self.0 & 63) as u8
    }
    #[inline]
    pub const fn to(self) -> u8 {
        (self.0 >> 6 & 63) as u8
    }
    #[inline]
    pub fn promotion(self) -> Option<Piece> {
        match self.0 >> 12 {
            0 => None,
            p => Some(Piece::ALL[p as usize]),
        }
    }
    #[inline]
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    /// UCI text of the move as played on `board`. Castling is written king-takes-rook
    /// in Chess960 mode and as the king's two-square step otherwise.
    pub fn to_uci(self, board: &Board, chess960: bool) -> String {
        if self.is_none() {
            return "0000".into();
        }
        let mut to = self.to();
        if !chess960 && board.is_castling(self) {
            to = (self.from() & 56) + if to > self.from() { 6 } else { 2 };
        }
        let mut s = square_name(self.from()) + &square_name(to);
        if let Some(p) = self.promotion() {
            s.push(p.letter());
        }
        s
    }
}

pub fn square_name(sq: u8) -> String {
    format!("{}{}", (b'a' + (sq & 7)) as char, (sq >> 3) + 1)
}

pub fn parse_square(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    (b.len() == 2 && (b'a'..=b'h').contains(&b[0]) && (b'1'..=b'8').contains(&b[1]))
        .then(|| (b[0] - b'a') + (b[1] - b'1') * 8)
}

/// Fixed-capacity move list; 218 is the maximum number of legal moves in chess.
#[derive(Clone)]
pub struct MoveList {
    moves: [Move; 256],
    len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        MoveList { moves: [Move::NONE; 256], len: 0 }
    }
}

impl MoveList {
    #[inline]
    pub fn push(&mut self, m: Move) {
        self.moves[self.len] = m;
        self.len += 1;
    }
}

impl Deref for MoveList {
    type Target = [Move];
    #[inline]
    fn deref(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}
