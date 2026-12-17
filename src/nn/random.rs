//! Randomly initialized networks in every supported architecture, for tests, benchmarks and as
//! the starting point of a self-play run.
use super::proto::{self, ConvBlock, Layer, Net, NetworkFormat, Weights, fmt};
use super::weights::NetFile;
use crate::util::Rng;
use anyhow::{Result, bail};

struct Init(Rng);

impl Init {
    /// Normal weights with variance 1 / inputs.
    fn w(&mut self, out: usize, inp: usize) -> Option<Layer> {
        let s = (1.0 / inp as f64).sqrt();
        Some(Layer::from_f32(&(0..out * inp).map(|_| (self.0.normal() * s) as f32).collect::<Vec<_>>()))
    }
    fn b(&mut self, n: usize) -> Option<Layer> {
        Some(Layer::from_f32(&(0..n).map(|_| (self.0.normal() * 0.05) as f32).collect::<Vec<_>>()))
    }
    fn ones(&mut self, n: usize) -> Option<Layer> {
        Some(Layer::from_f32(&(0..n).map(|_| (1.0 + self.0.normal() * 0.05) as f32).collect::<Vec<_>>()))
    }
    fn conv(&mut self, out: usize, inp: usize, size: usize) -> Option<ConvBlock> {
        Some(ConvBlock {
            weights: self.w(out, inp * size * size),
            bn_means: self.b(out),
            bn_stddivs: self.ones(out),
            bn_gammas: self.ones(out),
            bn_betas: self.b(out),
            ..Default::default()
        })
    }
    fn ffn(&mut self, d: usize, hidden: usize) -> Option<proto::Ffn> {
        Some(proto::Ffn {
            dense1_w: self.w(hidden, d),
            dense1_b: self.b(hidden),
            dense2_w: self.w(d, hidden),
            dense2_b: self.b(d),
        })
    }
    fn encoder(&mut self, d: usize, heads: usize, smolgen: bool) -> proto::EncoderLayer {
        proto::EncoderLayer {
            mha: Some(proto::Mha {
                q_w: self.w(d, d),
                q_b: self.b(d),
                k_w: self.w(d, d),
                k_b: self.b(d),
                v_w: self.w(d, d),
                v_b: self.b(d),
                dense_w: self.w(d, d),
                dense_b: self.b(d),
                smolgen: smolgen.then(|| proto::Smolgen {
                    compress: self.w(32, d),
                    dense1_w: self.w(256, 64 * 32),
                    dense1_b: self.b(256),
                    ln1_gammas: self.ones(256),
                    ln1_betas: self.b(256),
                    dense2_w: self.w(256 * heads, 256),
                    dense2_b: self.b(256 * heads),
                    ln2_gammas: self.ones(256 * heads),
                    ln2_betas: self.b(256 * heads),
                }),
                ..Default::default()
            }),
            ln1_gammas: self.ones(d),
            ln1_betas: self.b(d),
            ffn: self.ffn(d, 2 * d),
            ln2_gammas: self.ones(d),
            ln2_betas: self.b(d),
        }
    }
}

/// Builds a random network. `kind` is one of `classical`, `se`, `se-attn`, `t1` (transformer with
/// smolgen and a positional map) and `bt` (transformer with dense embedding and several heads).
pub fn random_net(kind: &str, blocks: usize, width: usize, seed: u64) -> Result<NetFile> {
    let mut r = Init(Rng::new(seed));
    let mut f = NetworkFormat {
        input: Some(fmt::INPUT_CLASSICAL),
        output: Some(fmt::OUTPUT_WDL),
        value: Some(fmt::VALUE_WDL),
        moves_left: Some(1),
        ..Default::default()
    };
    let mut w = Weights::default();
    let resnet = matches!(kind, "classical" | "se" | "se-attn");
    let c = width;
    if resnet {
        let se = (c / 8).max(4).next_multiple_of(4);
        w.input = r.conv(c, 112, 3);
        for _ in 0..blocks {
            w.residual.push(proto::Residual {
                conv1: r.conv(c, c, 3),
                conv2: r.conv(c, c, 3),
                se: (kind != "classical").then(|| proto::SeUnit {
                    w1: r.w(se, c),
                    b1: r.b(se),
                    w2: r.w(2 * c, se),
                    b2: r.b(2 * c),
                }),
            });
        }
        f.network = Some(if kind == "classical" { fmt::NET_CLASSICAL_HEADS } else { fmt::NET_SE_HEADS });
        w.value = r.conv(32, c, 1);
        w.ip1_val_w = r.w(128, 32 * 64);
        w.ip1_val_b = r.b(128);
        w.ip2_val_w = r.w(3, 128);
        w.ip2_val_b = r.b(3);
        w.moves_left = r.conv(8, c, 1);
        w.ip1_mov_w = r.w(128, 8 * 64);
        w.ip1_mov_b = r.b(128);
        w.ip2_mov_w = r.w(1, 128);
        w.ip2_mov_b = r.b(1);
    }
    let attention_policy = |r: &mut Init, d: usize| proto::PolicyHead {
        ip2_pol_w: r.w(d, d),
        ip2_pol_b: r.b(d),
        ip3_pol_w: r.w(d, d),
        ip3_pol_b: r.b(d),
        ip4_pol_w: r.w(4, d),
        ..Default::default()
    };
    match kind {
        "classical" => {
            f.policy = Some(fmt::POLICY_CLASSICAL);
            f.value = Some(fmt::VALUE_CLASSICAL);
            f.output = Some(fmt::OUTPUT_CLASSICAL);
            f.moves_left = None;
            w.moves_left = None;
            w.ip2_val_w = r.w(1, 128);
            w.ip2_val_b = r.b(1);
            w.policy = r.conv(32, c, 1);
            w.ip_pol_w = r.w(1858, 32 * 64);
            w.ip_pol_b = r.b(1858);
        }
        "se" => {
            f.policy = Some(fmt::POLICY_CONV);
            w.policy1 = r.conv(c, c, 3);
            w.policy = r.conv(80, c, 3);
        }
        "se-attn" => {
            f.policy = Some(fmt::POLICY_ATTENTION);
            f.default_activation = Some(1);
            w.ip_pol_w = r.w(c, c);
            w.ip_pol_b = r.b(c);
            let h = attention_policy(&mut r, c);
            (w.ip2_pol_w, w.ip2_pol_b, w.ip3_pol_w, w.ip3_pol_b, w.ip4_pol_w) =
                (h.ip2_pol_w, h.ip2_pol_b, h.ip3_pol_w, h.ip3_pol_b, h.ip4_pol_w);
            w.pol_encoder = vec![r.encoder(c, 4, false)];
            w.pol_headcount = Some(4);
        }
        "t1" | "bt" => {
            let heads = c / 32;
            f.policy = Some(fmt::POLICY_ATTENTION);
            f.default_activation = Some(1);
            f.network = Some(fmt::NET_ATTENTION);
            w.headcount = Some(heads as u32);
            w.smolgen_w = r.w(4096, 256);
            w.ip_mov_w = r.w(8, c);
            w.ip_mov_b = r.b(8);
            w.ip1_mov_w = r.w(128, 8 * 64);
            w.ip1_mov_b = r.b(128);
            w.ip2_mov_w = r.w(1, 128);
            w.ip2_mov_b = r.b(1);
            let value = proto::ValueHead {
                ip_val_w: r.w(32, c),
                ip_val_b: r.b(32),
                ip1_val_w: r.w(128, 32 * 64),
                ip1_val_b: r.b(128),
                ip2_val_w: r.w(3, 128),
                ip2_val_b: r.b(3),
                value: None,
            };
            if kind == "t1" {
                f.ffn_activation = Some(fmt::ACT_RELU_2);
                f.smolgen_activation = Some(fmt::ACT_SWISH);
                f.input_embedding = Some(fmt::EMBEDDING_PE_MAP);
                w.ip_emb_w = r.w(c, 176);
                w.ip_mult_gate = r.ones(c * 64);
                w.ip_add_gate = r.b(c * 64);
                w.ip_pol_w = r.w(c, c);
                w.ip_pol_b = r.b(c);
                let h = attention_policy(&mut r, c);
                (w.ip2_pol_w, w.ip2_pol_b, w.ip3_pol_w, w.ip3_pol_b, w.ip4_pol_w) =
                    (h.ip2_pol_w, h.ip2_pol_b, h.ip3_pol_w, h.ip3_pol_b, h.ip4_pol_w);
                (w.ip_val_w, w.ip_val_b, w.ip1_val_w, w.ip1_val_b, w.ip2_val_w, w.ip2_val_b) = (
                    value.ip_val_w,
                    value.ip_val_b,
                    value.ip1_val_w,
                    value.ip1_val_b,
                    value.ip2_val_w,
                    value.ip2_val_b,
                );
            } else {
                f.network = Some(fmt::NET_ATTENTION_MULTIHEAD);
                f.input = Some(fmt::INPUT_CANONICAL_V2);
                f.input_embedding = Some(fmt::EMBEDDING_PE_DENSE);
                w.ip_emb_preproc_w = r.w(64 * 64, 64 * 12);
                w.ip_emb_preproc_b = r.b(64 * 64);
                w.ip_emb_w = r.w(c, 112 + 64);
                w.ip_emb_ln_gammas = r.ones(c);
                w.ip_emb_ln_betas = r.b(c);
                w.ip_emb_ffn = r.ffn(c, 2 * c);
                w.ip_emb_ffn_ln_gammas = r.ones(c);
                w.ip_emb_ffn_ln_betas = r.b(c);
                w.policy_heads = Some(proto::PolicyHeads {
                    ip_pol_w: r.w(c, c),
                    ip_pol_b: r.b(c),
                    vanilla: Some(attention_policy(&mut r, c)),
                    soft: Some(attention_policy(&mut r, c)),
                    ..Default::default()
                });
                w.value_heads =
                    Some(proto::ValueHeads { winner: Some(value.clone()), q: Some(value), ..Default::default() });
            }
            w.ip_emb_b = r.b(c);
            w.encoder = (0..blocks).map(|_| r.encoder(c, heads, true)).collect();
        }
        k => bail!("unknown architecture '{k}' (expected classical, se, se-attn, t1 or bt)"),
    }
    let net: Net = NetFile::assemble(w, f, Default::default());
    NetFile::from_net(net, format!("random-{kind}-{blocks}x{width}"))
}
