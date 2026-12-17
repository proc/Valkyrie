use super::attacks::{Bits, tables};
use super::moves::{Move, MoveList, parse_square, square_name};
use anyhow::{Context, Result, bail, ensure};
use std::fmt;

pub const STARTPOS: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl std::ops::Not for Color {
    type Output = Color;
    #[inline]
    fn not(self) -> Color {
        if self == Color::White { Color::Black } else { Color::White }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Piece {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl Piece {
    pub const ALL: [Piece; 6] = [Piece::Pawn, Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen, Piece::King];
    pub fn letter(self) -> char {
        b"pnbrqk"[self as usize] as char
    }
    pub fn from_letter(c: char) -> Option<Piece> {
        "pnbrqk".find(c.to_ascii_lowercase()).map(|i| Piece::ALL[i])
    }
}

const NO_ROOK: u8 = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Board {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    pub stm: Color,
    /// Castling rook squares, `[color][0 = king side, 1 = queen side]`; 64 when the right is gone.
    castling: [[u8; 2]; 2],
    /// En passant target square, set only when a legal en passant capture exists; 64 otherwise.
    ep: u8,
    /// Plies since the last capture or pawn move.
    pub rule50: u16,
    pub fullmove: u16,
    /// Zobrist key of pieces, side to move, castling rights and en passant.
    pub key: u64,
}

/// SplitMix64-derived Zobrist keys, computed on demand at compile time.
const fn zobrist(i: u64) -> u64 {
    let mut z = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x1234_5678_9ABC_DEF1);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
static PIECE_KEYS: [u64; 768] = {
    let mut t = [0; 768];
    let mut i = 0;
    while i < 768 {
        t[i] = zobrist(i as u64);
        i += 1;
    }
    t
};
const STM_KEY: u64 = zobrist(1000);
#[inline]
fn castle_key(sq: u8, side: usize) -> u64 {
    zobrist(2000 + sq as u64 + 64 * side as u64)
}
#[inline]
fn ep_key(sq: u8) -> u64 {
    zobrist(3000 + sq as u64)
}

impl Board {
    pub fn startpos() -> Board {
        Board::from_fen(STARTPOS).unwrap()
    }

    #[inline]
    pub fn occupied(&self) -> u64 {
        self.colors[0] | self.colors[1]
    }
    #[inline]
    pub fn of(&self, c: Color, p: Piece) -> u64 {
        self.colors[c as usize] & self.pieces[p as usize]
    }
    #[inline]
    pub fn king(&self, c: Color) -> u8 {
        self.of(c, Piece::King).trailing_zeros() as u8
    }
    #[inline]
    pub fn piece_at(&self, sq: u8) -> Option<Piece> {
        let b = 1u64 << sq;
        if self.occupied() & b == 0 {
            return None;
        }
        Piece::ALL.into_iter().find(|&p| self.pieces[p as usize] & b != 0)
    }
    #[inline]
    pub fn color_at(&self, sq: u8) -> Option<Color> {
        match (self.colors[0] >> sq & 1, self.colors[1] >> sq & 1) {
            (1, _) => Some(Color::White),
            (_, 1) => Some(Color::Black),
            _ => None,
        }
    }
    /// Rook square that still has castling rights; `side` is 0 for king side, 1 for queen side.
    #[inline]
    pub fn castling_rook(&self, c: Color, side: usize) -> Option<u8> {
        let r = self.castling[c as usize][side];
        (r != NO_ROOK).then_some(r)
    }
    #[inline]
    pub fn castling_rights(&self) -> [[u8; 2]; 2] {
        self.castling
    }
    #[inline]
    pub fn has_castling(&self) -> bool {
        self.castling != [[NO_ROOK; 2]; 2]
    }
    #[inline]
    pub fn ep_square(&self) -> Option<u8> {
        (self.ep != 64).then_some(self.ep)
    }
    /// True if `m` (a legal move here) is castling, i.e. king takes own rook.
    #[inline]
    pub fn is_castling(&self, m: Move) -> bool {
        let us = self.stm;
        self.of(us, Piece::King) >> m.from() & 1 != 0 && self.of(us, Piece::Rook) >> m.to() & 1 != 0
    }
    pub fn is_capture(&self, m: Move) -> bool {
        self.colors[!self.stm as usize] >> m.to() & 1 != 0 || (self.ep == m.to() && self.pieces[0] >> m.from() & 1 != 0)
    }

    /// Pieces of either color attacking `sq` given occupancy `occ`.
    #[inline]
    pub fn attackers(&self, sq: u8, occ: u64) -> u64 {
        let t = tables();
        let s = sq as usize;
        let [p, n, b, r, q, k] = self.pieces;
        (t.pawn[1][s] & p & self.colors[0])
            | (t.pawn[0][s] & p & self.colors[1])
            | (t.knight[s] & n)
            | (t.king[s] & k)
            | (t.bishop(sq, occ) & (b | q))
            | (t.rook(sq, occ) & (r | q))
    }
    #[inline]
    pub fn checkers(&self) -> u64 {
        self.attackers(self.king(self.stm), self.occupied()) & self.colors[!self.stm as usize]
    }
    #[inline]
    pub fn in_check(&self) -> bool {
        self.checkers() != 0
    }

    #[inline]
    fn toggle(&mut self, c: Color, p: Piece, sq: u8) {
        let b = 1u64 << sq;
        self.pieces[p as usize] ^= b;
        self.colors[c as usize] ^= b;
        self.key ^= PIECE_KEYS[(c as usize * 6 + p as usize) * 64 + sq as usize];
    }

    fn set_castling(&mut self, c: Color, side: usize, rook: u8) {
        let old = self.castling[c as usize][side];
        if old != NO_ROOK {
            self.key ^= castle_key(old, side);
        }
        if rook != NO_ROOK {
            self.key ^= castle_key(rook, side);
        }
        self.castling[c as usize][side] = rook;
    }

    fn set_ep(&mut self, sq: u8) {
        if self.ep != 64 {
            self.key ^= ep_key(self.ep);
        }
        if sq != 64 {
            self.key ^= ep_key(sq);
        }
        self.ep = sq;
    }

    /// Keeps the en passant square only if some en passant capture is fully legal, so that
    /// repetition detection and the network input treat equal positions as equal.
    fn set_ep_if_legal(&mut self, sq: u8) {
        self.set_ep(sq);
        let us = self.stm;
        let pawns = tables().pawn[!us as usize][sq as usize] & self.of(us, Piece::Pawn);
        if !Bits(pawns).any(|from| self.ep_is_legal(from)) {
            self.set_ep(64);
        }
    }

    /// Whether the pawn on `from` may capture en passant without exposing its king.
    pub(super) fn ep_is_legal(&self, from: u8) -> bool {
        let (us, them) = (self.stm, !self.stm);
        let victim = self.ep ^ 8;
        let occ = self.occupied() & !(1 << from) & !(1 << victim) | 1 << self.ep;
        self.attackers(self.king(us), occ) & self.colors[them as usize] & !(1 << victim) == 0
    }

    /// Plays a legal move.
    pub fn play(&mut self, m: Move) {
        let (us, them) = (self.stm, !self.stm);
        let (from, to) = (m.from(), m.to());
        let piece = self.piece_at(from).expect("no piece on the from square");
        self.rule50 += 1;
        let old_ep = self.ep;
        self.set_ep(64);
        let mut new_ep = 64;
        if self.is_castling(m) {
            let king_side = to > from;
            let back = from & 56;
            self.toggle(us, Piece::King, from);
            self.toggle(us, Piece::Rook, to);
            self.toggle(us, Piece::King, back + if king_side { 6 } else { 2 });
            self.toggle(us, Piece::Rook, back + if king_side { 5 } else { 3 });
        } else {
            if self.colors[them as usize] >> to & 1 != 0 {
                let victim = self.piece_at(to).unwrap();
                self.toggle(them, victim, to);
                self.rule50 = 0;
                for side in 0..2 {
                    if self.castling[them as usize][side] == to {
                        self.set_castling(them, side, NO_ROOK);
                    }
                }
            }
            self.toggle(us, piece, from);
            self.toggle(us, m.promotion().unwrap_or(piece), to);
            if piece == Piece::Pawn {
                self.rule50 = 0;
                if to == old_ep {
                    self.toggle(them, Piece::Pawn, to ^ 8);
                } else if from ^ to == 16 {
                    new_ep = (from + to) / 2;
                }
            }
        }
        if piece == Piece::King {
            self.set_castling(us, 0, NO_ROOK);
            self.set_castling(us, 1, NO_ROOK);
        } else if piece == Piece::Rook {
            for side in 0..2 {
                if self.castling[us as usize][side] == from {
                    self.set_castling(us, side, NO_ROOK);
                }
            }
        }
        if us == Color::Black {
            self.fullmove = self.fullmove.saturating_add(1);
        }
        self.stm = them;
        self.key ^= STM_KEY;
        if new_ep != 64 {
            self.set_ep_if_legal(new_ep);
        }
    }

    /// True when neither side can possibly mate (K vs K, a lone minor, or same-colored bishops).
    pub fn insufficient_material(&self) -> bool {
        let [p, n, b, r, q, _] = self.pieces;
        if p | r | q != 0 {
            return false;
        }
        const LIGHT: u64 = 0x55AA_55AA_55AA_55AA;
        (n | b).count_ones() <= 1 || (n == 0 && (b & LIGHT == 0 || b & !LIGHT == 0))
    }

    pub fn legal_moves(&self) -> MoveList {
        super::movegen::legal_moves(self)
    }

    /// Parses a UCI move, accepting both castling notations.
    pub fn parse_uci(&self, s: &str) -> Result<Move> {
        let s = s.trim();
        let moves = self.legal_moves();
        let find = |mode| moves.iter().copied().find(|m| m.to_uci(self, mode).eq_ignore_ascii_case(s));
        find(false).or_else(|| find(true)).with_context(|| format!("illegal move '{s}' in {}", self.fen()))
    }

    /// Standard algebraic notation of a legal move.
    pub fn san(&self, m: Move) -> String {
        let mut s = String::new();
        let piece = self.piece_at(m.from()).unwrap();
        if self.is_castling(m) {
            s += if m.to() > m.from() { "O-O" } else { "O-O-O" };
        } else {
            let from = square_name(m.from());
            if piece == Piece::Pawn {
                if self.is_capture(m) {
                    s += &from[..1];
                }
            } else {
                s.push(piece.letter().to_ascii_uppercase());
                let rivals: Vec<u8> = self
                    .legal_moves()
                    .iter()
                    .filter(|o| o.to() == m.to() && o.from() != m.from() && !self.is_castling(**o))
                    .map(|o| o.from())
                    .filter(|&f| self.piece_at(f) == Some(piece))
                    .collect();
                if !rivals.is_empty() {
                    if rivals.iter().all(|f| f & 7 != m.from() & 7) {
                        s += &from[..1];
                    } else if rivals.iter().all(|f| f >> 3 != m.from() >> 3) {
                        s += &from[1..];
                    } else {
                        s += &from;
                    }
                }
            }
            if self.is_capture(m) {
                s.push('x');
            }
            s += &square_name(m.to());
            if let Some(p) = m.promotion() {
                s.push('=');
                s.push(p.letter().to_ascii_uppercase());
            }
        }
        let mut next = *self;
        next.play(m);
        if next.in_check() {
            s.push(if next.legal_moves().is_empty() { '#' } else { '+' });
        }
        s
    }

    /// Parses a FEN. Castling fields may be KQkq (X-FEN) or rook files (Shredder-FEN).
    pub fn from_fen(fen: &str) -> Result<Board> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        ensure!(parts.len() >= 2, "FEN needs at least board and side to move: '{fen}'");
        let mut b = Board {
            pieces: [0; 6],
            colors: [0; 2],
            stm: Color::White,
            castling: [[NO_ROOK; 2]; 2],
            ep: 64,
            rule50: 0,
            fullmove: 1,
            key: 0,
        };
        let ranks: Vec<&str> = parts[0].split('/').collect();
        ensure!(ranks.len() == 8, "FEN board must have 8 ranks");
        for (i, rank) in ranks.iter().enumerate() {
            let mut file = 0u8;
            for c in rank.chars() {
                if let Some(d) = c.to_digit(10) {
                    file += d as u8;
                } else {
                    let p = Piece::from_letter(c).with_context(|| format!("bad piece '{c}' in FEN"))?;
                    ensure!(file < 8, "FEN rank too long: '{rank}'");
                    let color = if c.is_ascii_uppercase() { Color::White } else { Color::Black };
                    b.toggle(color, p, (7 - i as u8) * 8 + file);
                    file += 1;
                }
            }
            ensure!(file == 8, "FEN rank does not have 8 files: '{rank}'");
        }
        b.stm = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            s => bail!("bad side to move '{s}'"),
        };
        if b.stm == Color::Black {
            b.key ^= STM_KEY;
        }
        for c in [Color::White, Color::Black] {
            ensure!(b.of(c, Piece::King).count_ones() == 1, "each side needs exactly one king");
        }
        ensure!(b.pieces[0] & (0xFF | 0xFF << 56) == 0, "pawns on the first or last rank");
        let them = !b.stm;
        ensure!(
            b.attackers(b.king(them), b.occupied()) & b.colors[b.stm as usize] == 0,
            "the side not to move is in check"
        );
        for ch in parts.get(2).copied().unwrap_or("-").chars().filter(|&c| c != '-') {
            let c = if ch.is_ascii_uppercase() { Color::White } else { Color::Black };
            let back = if c == Color::White { 0 } else { 56 };
            let king = b.king(c);
            ensure!(king & 56 == back, "castling right without the king on its back rank");
            let rooks = b.of(c, Piece::Rook) & (0xFF << back);
            let rook = match ch.to_ascii_uppercase() {
                'K' => (rooks != 0).then(|| 63 - rooks.leading_zeros() as u8),
                'Q' => (rooks != 0).then(|| rooks.trailing_zeros() as u8),
                f @ 'A'..='H' => Some(back + (f as u8 - b'A')).filter(|s| rooks >> s & 1 != 0),
                _ => bail!("bad castling field '{ch}'"),
            };
            let rook = rook.with_context(|| format!("castling right '{ch}' without a rook"))?;
            b.set_castling(c, if rook > king { 0 } else { 1 }, rook);
        }
        if let Some(sq) = parts.get(3).and_then(|s| parse_square(s)) {
            let (rank, victim) = if b.stm == Color::White { (5, sq.wrapping_sub(8)) } else { (2, sq + 8) };
            if sq >> 3 == rank && b.of(them, Piece::Pawn) >> victim & 1 != 0 && b.occupied() >> sq & 1 == 0 {
                b.set_ep_if_legal(sq);
            }
        }
        b.rule50 = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        b.fullmove = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
        Ok(b)
    }

    pub fn fen(&self) -> String {
        let mut s = String::new();
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let sq = r * 8 + f;
                match self.piece_at(sq) {
                    None => empty += 1,
                    Some(p) => {
                        if empty > 0 {
                            s += &empty.to_string();
                            empty = 0;
                        }
                        let l = p.letter();
                        s.push(if self.color_at(sq) == Some(Color::White) { l.to_ascii_uppercase() } else { l });
                    }
                }
            }
            if empty > 0 {
                s += &empty.to_string();
            }
            if r > 0 {
                s.push('/');
            }
        }
        s += if self.stm == Color::White { " w " } else { " b " };
        let mut any = false;
        for c in [Color::White, Color::Black] {
            for side in 0..2 {
                let Some(rook) = self.castling_rook(c, side) else { continue };
                any = true;
                // KQ names the outermost rook; any other rook needs its file letter.
                let rooks = self.of(c, Piece::Rook) & (0xFF << (rook & 56));
                let outer = if side == 0 { 63 - rooks.leading_zeros() } else { rooks.trailing_zeros() };
                let l = if outer as u8 == rook { b"kq"[side] } else { b'a' + (rook & 7) } as char;
                s.push(if c == Color::White { l.to_ascii_uppercase() } else { l });
            }
        }
        if !any {
            s.push('-');
        }
        s.push(' ');
        s += &self.ep_square().map_or("-".into(), square_name);
        s + &format!(" {} {}", self.rule50, self.fullmove)
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for r in (0..8).rev() {
            write!(f, "{} ", r + 1)?;
            for file in 0..8 {
                let sq = r * 8 + file;
                let c = self.piece_at(sq).map_or('.', |p| {
                    let l = p.letter();
                    if self.color_at(sq) == Some(Color::White) { l.to_ascii_uppercase() } else { l }
                });
                write!(f, " {c}")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "   a b c d e f g h\nFen: {}\nKey: {:016X}", self.fen(), self.key)
    }
}
impl fmt::Debug for Board {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Board({})", self.fen())
    }
}
