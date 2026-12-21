//! lc0's V6 training data format: fixed-size records, one gzip file per game.
use crate::chess::{Board, Color};
use crate::nn::Planes;
use crate::nn::policy::POLICY_SIZE;
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

#[repr(C, packed)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Record {
    pub version: u32,
    pub input_format: u32,
    /// Visit distribution; illegal moves are -1.
    pub probabilities: [f32; POLICY_SIZE],
    /// History planes with the bits of every byte reversed.
    pub planes: [u64; 104],
    pub castling_us_ooo: u8,
    pub castling_us_oo: u8,
    pub castling_them_ooo: u8,
    pub castling_them_oo: u8,
    pub side_to_move_or_enpassant: u8,
    pub rule50: u8,
    pub invariance_info: u8,
    pub dummy: u8,
    pub root_q: f32,
    pub best_q: f32,
    pub root_d: f32,
    pub best_d: f32,
    pub root_m: f32,
    pub best_m: f32,
    pub plies_left: f32,
    pub result_q: f32,
    pub result_d: f32,
    pub played_q: f32,
    pub played_d: f32,
    pub played_m: f32,
    pub orig_q: f32,
    pub orig_d: f32,
    pub orig_m: f32,
    pub visits: u32,
    pub played_idx: u16,
    pub best_idx: u16,
    pub policy_kld: f32,
    pub q_st: f32,
}

pub const RECORD_SIZE: usize = 8356;
const _: () = assert!(size_of::<Record>() == RECORD_SIZE);

impl Record {
    /// Fills in the position. Only the classical input format is supported for writing.
    pub fn new(planes: &Planes, board: &Board) -> Record {
        let mut r = Record::zeroed();
        r.version = 6;
        r.input_format = 1;
        r.probabilities = [-1.0; POLICY_SIZE];
        let mut p = [0u64; 104];
        for (out, m) in p.iter_mut().zip(&planes.masks) {
            *out = m.reverse_bits().swap_bytes();
        }
        r.planes = p;
        let right = |i: usize| (planes.masks[104 + i] != 0) as u8;
        (r.castling_us_ooo, r.castling_us_oo) = (right(0), right(1));
        (r.castling_them_ooo, r.castling_them_oo) = (right(2), right(3));
        r.side_to_move_or_enpassant = (board.stm == Color::Black) as u8;
        r.rule50 = board.rule50.min(255) as u8;
        (r.orig_q, r.orig_d, r.orig_m) = (f32::NAN, f32::NAN, f32::NAN);
        r
    }

    pub fn black_to_move(&self) -> bool {
        // Canonical formats keep the en passant file here and the side elsewhere.
        if self.input_format >= 3 { self.invariance_info & 0x80 != 0 } else { self.side_to_move_or_enpassant != 0 }
    }

    /// The position as classical network input, whatever format it was stored in. Canonical
    /// formats mirror boards, and their move indices with them, only where chess is symmetric, so
    /// the stored position and policy are a valid pair as they are.
    pub fn to_planes(&self) -> Planes {
        let mut masks = [0u64; 112];
        let planes = self.planes;
        for (m, p) in masks.iter_mut().zip(planes) {
            *m = p.reverse_bits().swap_bytes();
        }
        let fill = |on: bool| if on { !0 } else { 0 };
        // Canonical records omit history before a pawn push and keep the en passant file in
        // `side_to_move_or_enpassant`; reconstruct the previous ply so classical nets see it.
        if self.input_format >= 3
            && self.side_to_move_or_enpassant.count_ones() == 1
            && masks[13..26].iter().all(|&m| m == 0)
        {
            let file = self.side_to_move_or_enpassant.trailing_zeros();
            masks.copy_within(0..12, 13);
            masks[13 + 6] ^= (1u64 << (32 + file)) | (1u64 << (48 + file));
        }
        masks[104] = fill(self.castling_us_ooo != 0);
        masks[105] = fill(self.castling_us_oo != 0);
        masks[106] = fill(self.castling_them_ooo != 0);
        masks[107] = fill(self.castling_them_oo != 0);
        masks[108] = fill(self.black_to_move());
        masks[109] = !0;
        masks[111] = !0;
        Planes { masks, rule50: self.rule50 as f32, transform: 0 }
    }
}

/// Writes the fields known only once the game is over, then stores the game.
/// `result` is 1 for a white win, 0 for a draw, -1 for a black win.
pub fn write_game(path: &Path, records: &mut [Record], result: i8, final_ply_distance: f32) -> Result<()> {
    let n = records.len();
    for (i, r) in records.iter_mut().enumerate() {
        let sign = if r.black_to_move() { -1.0 } else { 1.0 };
        r.result_q = result as f32 * sign;
        r.result_d = if result == 0 { 1.0 } else { 0.0 };
        r.plies_left = (n - i) as f32 + final_ply_distance;
    }
    // Write under another name first so readers never see half a game.
    let tmp = path.with_extension("tmp");
    let mut gz = flate2::write::GzEncoder::new(std::fs::File::create(&tmp)?, flate2::Compression::fast());
    gz.write_all(bytemuck::cast_slice(records))?;
    gz.finish()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// One game: a file of its own or a member of a tar archive, as lc0 publishes them.
#[derive(Clone, Debug)]
pub struct Game {
    pub name: String,
    path: Arc<Path>,
    /// Offset and size inside an archive.
    part: Option<(u64, u64)>,
}

/// Lists all games in a directory, its subdirectories and any archives in them. A path to an
/// archive works as well.
pub fn find_games(path: &Path) -> Result<Vec<Game>> {
    let mut games = vec![];
    if path.is_dir() {
        for entry in std::fs::read_dir(path).with_context(|| format!("reading {}", path.display()))? {
            let p = entry?.path();
            if p.is_dir() || p.extension().is_some_and(|e| e == "tar" || e == "gz") {
                games.extend(find_games(&p)?);
            }
        }
    } else if path.extension().is_some_and(|e| e == "tar") {
        games = list_tar(path).with_context(|| format!("reading {}", path.display()))?;
    } else {
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        games.push(Game { name, path: path.into(), part: None });
    }
    Ok(games)
}

fn list_tar(path: &Path) -> Result<Vec<Game>> {
    let shared: Arc<Path> = path.into();
    let mut f = std::fs::File::open(path)?;
    let length = f.metadata()?.len();
    let (mut at, mut games) = (0u64, vec![]);
    let mut header = [0u8; 512];
    while at + 512 <= length {
        f.seek(SeekFrom::Start(at))?;
        f.read_exact(&mut header)?;
        if header.iter().all(|&b| b == 0) {
            break;
        }
        ensure!(&header[257..262] == b"ustar", "not a tar archive");
        let text = |r: std::ops::Range<usize>| {
            String::from_utf8_lossy(&header[r]).split('\0').next().unwrap_or("").trim().to_string()
        };
        let size = u64::from_str_radix(&text(124..136), 8).context("bad size in tar header")?;
        let name = text(0..100);
        // An unfinished download ends in the middle of a game.
        if matches!(header[156], 0 | b'0') && name.ends_with(".gz") && at + 512 + size <= length {
            let name = name.rsplit('/').next().unwrap().to_string();
            games.push(Game { name, path: shared.clone(), part: Some((at + 512, size)) });
        }
        at += 512 + size.next_multiple_of(512);
    }
    Ok(games)
}

impl Game {
    pub fn read(&self) -> Result<Vec<Record>> {
        let mut file = std::fs::File::open(&self.path)?;
        let (start, size) = self.part.unwrap_or((0, u64::MAX));
        file.seek(SeekFrom::Start(start))?;
        let mut data = Vec::new();
        flate2::read::GzDecoder::new(file.take(size)).read_to_end(&mut data)?;
        let version = data.first_chunk::<4>().map(|b| u32::from_le_bytes(*b));
        ensure!(version == Some(6), "unsupported training data version {version:?}, only 6 can be read");
        ensure!(data.len() % RECORD_SIZE == 0, "truncated training data");
        let records: Vec<Record> = bytemuck::pod_collect_to_vec(&data);
        for r in &records {
            let format = r.input_format;
            ensure!(matches!(format, 1..=5 | 132 | 133), "unknown input format {format}");
        }
        Ok(records)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chess::History;
    use crate::nn::{FillHistory, encode};

    #[test]
    fn planes_survive_a_round_trip() {
        let mut h = History::new(Board::startpos());
        for m in ["e2e4", "c7c5", "g1f3", "d7d6", "f1b5", "c8d7", "e1g1"] {
            let m = h.last().parse_uci(m).unwrap();
            h.play(m);
            let p = encode(1, h.entries(), FillHistory::FenOnly);
            let back = Record::new(&p, h.last()).to_planes();
            assert_eq!(p.masks, back.masks);
            assert_eq!(p.rule50, back.rule50);
        }
    }

    #[test]
    fn games_are_read_from_files_and_archives() {
        let dir = std::env::temp_dir().join(format!("valkyrie-data-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let h = History::new(Board::startpos());
        let planes = encode(1, h.entries(), FillHistory::FenOnly);
        let mut records = vec![Record::new(&planes, h.last()); 3];
        write_game(&dir.join("sub/a.gz"), &mut records, 1, 0.0).unwrap();
        let body = std::fs::read(dir.join("sub/a.gz")).unwrap();
        let mut tar = vec![];
        for name in ["x/b.gz", "x/c.gz"] {
            let mut header = [0u8; 512];
            header[..name.len()].copy_from_slice(name.as_bytes());
            header[124..135].copy_from_slice(format!("{:011o}", body.len()).as_bytes());
            header[156] = b'0';
            header[257..262].copy_from_slice(b"ustar");
            tar.extend(header);
            tar.extend(&body);
            tar.resize(tar.len().next_multiple_of(512), 0);
        }
        tar.extend([0; 1024]);
        std::fs::write(dir.join("games.tar"), tar).unwrap();
        let mut games = find_games(&dir).unwrap();
        games.sort_by(|a, b| a.name.cmp(&b.name));
        assert_eq!(games.iter().map(|g| &g.name[..]).collect::<Vec<_>>(), ["a.gz", "b.gz", "c.gz"]);
        for g in &games {
            let r = g.read().unwrap();
            assert_eq!((r.len(), { r[0].result_q }, { r[0].plies_left }), (3, 1.0, 3.0));
            assert_eq!(r[0].to_planes().masks, planes.masks);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn canonical_records_become_classical_input() {
        // White to move with rights on one side, then Black to move without any.
        for (fen, black, castling) in
            [("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1", false, 1u8), ("4k3/8/8/8/8/8/4P3/4K3 b - - 7 9", true, 0)]
        {
            let h = History::new(Board::from_fen(fen).unwrap());
            let stored = encode(3, h.entries(), FillHistory::FenOnly);
            let mut r = Record::new(&stored, h.last());
            r.input_format = 3;
            (r.castling_us_ooo, r.castling_us_oo, r.castling_them_ooo, r.castling_them_oo) = (castling, 0, 0, 0);
            r.side_to_move_or_enpassant = 0;
            r.invariance_info = (black as u8) << 7 | stored.transform;
            let p = r.to_planes();
            assert_eq!(p.masks[..104], stored.masks[..104]);
            let full = |on: bool| if on { !0 } else { 0 };
            assert_eq!(p.masks[104..109], [full(castling != 0), 0, 0, 0, full(black)]);
            assert_eq!(p.rule50, h.last().rule50 as f32);
        }
        // En passant in a canonical record reconstructs the double pawn push in history slot 1.
        let ep_fen = "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3";
        let h = History::new(Board::from_fen(ep_fen).unwrap());
        let stored = encode(3, h.entries(), FillHistory::No);
        let mut r = Record::new(&stored, h.last());
        r.input_format = 3;
        r.side_to_move_or_enpassant = (stored.masks[108] >> 56) as u8;
        r.invariance_info = 1 << 7 | stored.transform;
        let p = r.to_planes();
        assert_eq!(p.masks[6] ^ p.masks[13 + 6], 1 << 36 | 1 << 52);
    }
}
