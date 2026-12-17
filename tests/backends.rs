//! The GPU backend must agree with the straightforward CPU implementation for every architecture.
use esper_gpu::chess::{Board, History};
use esper_gpu::nn::random::random_net;
use esper_gpu::nn::{BackendKind, BackendOptions, FillHistory, Planes, create_backend, encode};
use esper_gpu::util::Rng;

fn positions(format: i32, n: usize) -> Vec<Planes> {
    let mut rng = Rng::new(3);
    let mut h = History::new(Board::startpos());
    let mut out = vec![];
    while out.len() < n {
        if h.outcome().is_some() || h.ply() > 120 {
            h = History::new(Board::startpos());
        }
        out.push(encode(format, h.entries(), FillHistory::FenOnly));
        let m = h.last().legal_moves();
        h.play(m[rng.below(m.len())]);
    }
    out
}

fn compare(kind: &str, blocks: usize, width: usize) {
    let net = random_net(kind, blocks, width, 11).unwrap();
    let opts = |kind| BackendOptions { kind, max_batch: 33, ..Default::default() };
    let cpu = create_backend(&net, &opts(BackendKind::Cpu)).unwrap();
    let batch = positions(cpu.info().input_format, 33);
    let want = cpu.evaluate(&batch).unwrap();
    for (k, tol) in [(BackendKind::GpuF32, 2e-3), (BackendKind::Gpu, 4e-2), (BackendKind::GpuPortable, 4e-2)] {
        let gpu = match create_backend(&net, &opts(k)) {
            Ok(g) => g,
            Err(e) if e.to_string().contains("no usable GPU") => return eprintln!("skipped: {e}"),
            Err(e) => panic!("{e:#}"),
        };
        // Repeats check that no batch disturbs the weights or leaks stale data into the next. The
        // capacity (33, rounded to 64) is below the largest workgroup on purpose.
        for n in [33, 5, 33] {
            let got = gpu.evaluate(&batch[..n]).unwrap();
            let (mut worst, mut scale) = (0f32, 0f32);
            for i in 0..n {
                for (a, b) in got.policy(i).iter().zip(want.policy(i)) {
                    worst = worst.max((a - b).abs());
                    scale = scale.max(b.abs());
                }
                let ((q, d), (wq, wd)) = (got.value(i), want.value(i));
                assert!((q - wq).abs() < tol && (d - wd).abs() < tol, "{kind} {k:?} value {i}: {q} {d} vs {wq} {wd}");
                let (m, wm) = (got.moves_left(i), want.moves_left(i));
                assert!((m - wm).abs() < tol * (1.0 + wm.abs()), "{kind} {k:?} moves left {i}: {m} vs {wm}");
            }
            println!("{kind} {k:?} n={n}: max policy error {worst:.2e} at logit scale {scale:.2}");
            assert!(scale > 0.01 && worst < tol * scale.max(1.0), "{kind} {k:?} policy error {worst} (scale {scale})");
        }
    }
}

#[test]
fn classical_resnet() {
    compare("classical", 3, 64);
}
#[test]
fn se_resnet_conv_policy() {
    compare("se", 3, 64);
}
#[test]
fn se_resnet_attention_policy() {
    compare("se-attn", 2, 64);
}
#[test]
fn transformer_with_position_map() {
    compare("t1", 2, 128);
}
#[test]
fn transformer_multihead() {
    compare("bt", 2, 128);
}
