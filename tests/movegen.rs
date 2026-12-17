use esper_gpu::chess::movegen::perft;
use esper_gpu::chess::{Board, History, history::Outcome};
use esper_gpu::util::Rng;
use shakmaty::{CastlingMode, Chess, Position, fen::Fen};

#[test]
fn perft_known_positions() {
    // Reference counts from the Chess Programming Wiki perft suites.
    for (fen, depth, nodes) in [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4_865_609),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4_085_603),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11_030_083),
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15_833_292),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487),
        // Chess960, Shredder-FEN castling fields.
        ("bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9", 4, 326_672),
        ("2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 1 9", 4, 667_366),
    ] {
        assert_eq!(perft(&Board::from_fen(fen).unwrap(), depth), nodes, "{fen}");
    }
}

/// Plays random games, checking every position against the independent `shakmaty` library.
#[test]
fn random_games_match_shakmaty() {
    let mut rng = Rng::new(7);
    for game in 0..600 {
        let start = if game % 2 == 0 {
            esper_gpu::chess::STARTPOS
        } else {
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
        };
        let mut hist = History::new(Board::from_fen(start).unwrap());
        for _ in 0..200 {
            let b = *hist.last();
            let theirs: Chess = b.fen().parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap();
            let mut a: Vec<String> = b.legal_moves().iter().map(|m| m.to_uci(&b, false)).collect();
            let mut e: Vec<String> =
                theirs.legal_moves().iter().map(|m| m.to_uci(CastlingMode::Standard).to_string()).collect();
            a.sort();
            e.sort();
            assert_eq!(a, e, "{}", b.fen());
            let fresh = Board::from_fen(&b.fen()).unwrap();
            assert!(fresh == b, "incremental state differs from FEN state: {}", b.fen());
            let moves = b.legal_moves();
            for &m in moves.iter() {
                let sm = shakmaty::uci::UciMove::from_ascii(m.to_uci(&b, false).as_bytes()).unwrap();
                let san = shakmaty::san::SanPlus::from_move(theirs.clone(), sm.to_move(&theirs).unwrap());
                assert_eq!(b.san(m), san.to_string());
            }
            if hist.outcome().is_some() {
                break;
            }
            hist.play(moves[rng.below(moves.len())]);
        }
    }
}

#[test]
fn repetition_and_rule50() {
    let mut h = History::new(Board::startpos());
    for (i, m) in ["g1f3", "g8f6", "f3g1", "f6g8"].iter().cycle().take(8).enumerate() {
        assert_eq!(h.outcome(), None, "ply {i}");
        let m = h.last().parse_uci(m).unwrap();
        h.play(m);
    }
    assert_eq!(h.last_entry().repetitions, 2);
    assert_eq!(h.last_entry().cycle, 4);
    assert_eq!(h.outcome(), Some(Outcome::Draw));
    let h = History::new(Board::from_fen("7k/8/8/8/8/8/R7/K7 w - - 100 80").unwrap());
    assert_eq!(h.outcome(), Some(Outcome::Draw));
}
