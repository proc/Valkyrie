use super::board::Board;
use super::moves::Move;

#[derive(Clone, Copy)]
pub struct Entry {
    pub board: Board,
    /// How often this position occurred before in the game (0 = first time).
    pub repetitions: u8,
    /// Plies since the previous occurrence, 0 if none.
    pub cycle: u16,
}

/// The game so far: every position from the starting FEN to the current one.
#[derive(Clone)]
pub struct History {
    entries: Vec<Entry>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    /// The side to move is checkmated.
    Checkmate,
    Draw,
}

impl History {
    pub fn new(board: Board) -> History {
        History { entries: vec![Entry { board, repetitions: 0, cycle: 0 }] }
    }
    pub fn last(&self) -> &Board {
        &self.entries.last().unwrap().board
    }
    pub fn last_entry(&self) -> &Entry {
        self.entries.last().unwrap()
    }
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }
    /// Number of plies played since the initial position.
    pub fn ply(&self) -> usize {
        self.entries.len() - 1
    }
    pub fn play(&mut self, m: Move) {
        let mut board = *self.last();
        board.play(m);
        let len = self.entries.len();
        let (mut repetitions, mut cycle) = (0, 0);
        // Only positions since the last irreversible move with the same side to move can match.
        let mut back = 4;
        while back <= board.rule50 as usize && back <= len {
            let e = &self.entries[len - back];
            if e.board.key == board.key {
                repetitions = e.repetitions + 1;
                cycle = back as u16;
                break;
            }
            back += 2;
        }
        self.entries.push(Entry { board, repetitions, cycle });
    }
    pub fn truncate(&mut self, ply: usize) {
        self.entries.truncate(ply + 1);
    }
    /// Game result at the current position, or `None` if play continues.
    pub fn outcome(&self) -> Option<Outcome> {
        let e = self.last_entry();
        if e.board.legal_moves().is_empty() {
            return Some(if e.board.in_check() { Outcome::Checkmate } else { Outcome::Draw });
        }
        (e.board.rule50 >= 100 || e.repetitions >= 2 || e.board.insufficient_material()).then_some(Outcome::Draw)
    }
}
