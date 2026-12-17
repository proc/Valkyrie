//! Syzygy endgame tablebase probing.
use crate::chess::{Board, Move, MoveList};
use anyhow::{Context, Result, ensure};
use shakmaty::{CastlingMode, Chess, Position, fen::Fen};
use shakmaty_syzygy::{AmbiguousWdl, Tablebase, Wdl};

pub struct Tablebases {
    tables: Tablebase<Chess>,
    max_pieces: usize,
    pub files: usize,
}

/// Root moves that keep the best result, and that result for the side to move.
pub struct RootProbe {
    pub moves: Vec<Move>,
    /// 1 win, 0 draw (including wins and losses spoiled by the 50-move rule), -1 loss.
    pub wdl: i8,
}

fn convert(b: &Board) -> Option<Chess> {
    b.fen().parse::<Fen>().ok()?.into_position(CastlingMode::Standard).ok()
}

impl Tablebases {
    /// Opens all tables in `paths`, separated by `:` (`;` on Windows).
    pub fn open(paths: &str) -> Result<Tablebases> {
        let mut tables = Tablebase::new();
        let mut files = 0;
        for dir in std::env::split_paths(paths) {
            files += tables.add_directory(&dir).with_context(|| format!("cannot read {}", dir.display()))?;
        }
        ensure!(files > 0, "no Syzygy tables in {paths}");
        Ok(Tablebases { max_pieces: tables.max_pieces(), tables, files })
    }

    pub fn max_pieces(&self) -> usize {
        self.max_pieces
    }

    fn covers(&self, b: &Board) -> bool {
        b.occupied().count_ones() as usize <= self.max_pieces && !b.has_castling()
    }

    /// Result for the side to move. Exact only right after a capture or pawn move, so it answers
    /// only there.
    pub fn probe_wdl(&self, b: &Board) -> Option<i8> {
        if b.rule50 != 0 || !self.covers(b) {
            return None;
        }
        Some(match self.tables.probe_wdl_after_zeroing(&convert(b)?).ok()? {
            Wdl::Win => 1,
            Wdl::Loss => -1,
            _ => 0,
        })
    }

    /// Finds the moves that preserve the game result. Among winning moves only those that make
    /// progress are kept, so the engine cannot shuffle into the 50-move rule.
    pub fn probe_root(&self, b: &Board, legal: &MoveList) -> Option<RootProbe> {
        if !self.covers(b) {
            return None;
        }
        // Rank: result first, then distance to zeroing.
        let mut ranked = Vec::with_capacity(legal.len());
        for &m in legal.iter() {
            let mut next = *b;
            next.play(m);
            let (rank, dtz) = if next.legal_moves().is_empty() {
                (if next.in_check() { 1 } else { 0 }, 0)
            } else if next.insufficient_material() || next.rule50 >= 100 {
                (0, 0)
            } else {
                let pos = convert(&next)?;
                let rank = match self.tables.probe_wdl(&pos).ok()? {
                    AmbiguousWdl::Win | AmbiguousWdl::MaybeWin => -1,
                    AmbiguousWdl::Loss | AmbiguousWdl::MaybeLoss => 1,
                    _ => 0,
                };
                let dtz =
                    if next.rule50 == 0 { 0 } else { self.tables.probe_dtz(&pos).ok()?.ignore_rounding().0.abs() };
                (rank, dtz)
            };
            ranked.push((m, rank, dtz));
        }
        let wdl = ranked.iter().map(|r| r.1).max()?;
        ranked.retain(|r| r.1 == wdl);
        if wdl == 1 {
            // With plenty of room before the 50-move rule leave the choice to the search.
            let best = ranked.iter().map(|r| r.2).min()?;
            let slack = if b.rule50 as i32 + best < 60 { 10 } else { 0 };
            ranked.retain(|r| r.2 <= best + slack);
        }
        Some(RootProbe { moves: ranked.into_iter().map(|r| r.0).collect(), wdl })
    }

    /// WDL of any covered position, for adjudicating games.
    pub fn adjudicate(&self, b: &Board) -> Option<i8> {
        if b.rule50 == 0 {
            return self.probe_wdl(b);
        }
        if !self.covers(b) || convert(b)?.is_game_over() {
            return None;
        }
        match self.tables.probe_wdl(&convert(b)?).ok()? {
            AmbiguousWdl::Win => Some(1),
            AmbiguousWdl::Loss => Some(-1),
            AmbiguousWdl::Draw => Some(0),
            _ => None,
        }
    }
}
