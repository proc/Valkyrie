//! Loading and saving lc0 `.pb.gz` network files.
use super::proto::{self, ConvBlock, Layer, Net, NetworkFormat, Weights, fmt};
use anyhow::{Context, Result, bail, ensure};
use prost::Message;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const MAGIC: u32 = 0x1c0;

/// A parsed network file with a normalized format description.
pub struct NetFile {
    pub net: Net,
    pub format: NetworkFormat,
    pub name: String,
}

impl Layer {
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        let raw = self.params.as_deref().unwrap_or(&[]);
        let words = || raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b));
        Ok(match self.encoding.unwrap_or(proto::ENCODING_LINEAR16) {
            // 0 is "unknown", which old files used for the only encoding that existed.
            0 | proto::ENCODING_LINEAR16 => {
                let (lo, hi) = (self.min_val.unwrap_or(0.0), self.max_val.unwrap_or(0.0));
                words().map(|v| v as f32 / 65535.0).map(|t| lo * (1.0 - t) + hi * t).collect()
            }
            proto::ENCODING_FLOAT16 => words().map(|v| half::f16::from_bits(v).to_f32()).collect(),
            proto::ENCODING_BFLOAT16 => words().map(|v| half::bf16::from_bits(v).to_f32()).collect(),
            proto::ENCODING_FLOAT32 => bytemuck::pod_collect_to_vec(&raw[..raw.len() / 4 * 4]),
            e => bail!("unknown layer encoding {e}"),
        })
    }

    /// Encodes with lc0's default 16-bit linear quantization.
    pub fn from_f32(v: &[f32]) -> Layer {
        let lo = v.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let scale = if hi > lo { 65535.0 / (hi - lo) as f64 } else { 0.0 };
        let params = v.iter().flat_map(|&x| (((x - lo) as f64 * scale).round() as u16).to_le_bytes()).collect();
        Layer { min_val: Some(lo), max_val: Some(hi), params: Some(params), ..Default::default() }
    }
}

/// Decodes an optional layer; a missing layer is an empty vector.
pub fn floats(l: &Option<Layer>) -> Result<Vec<f32>> {
    l.as_ref().map_or(Ok(vec![]), Layer::to_f32)
}

/// A convolution with batch normalization folded into weights and biases.
#[derive(Clone, Default)]
pub struct Conv {
    /// `[out][in][y][x]`
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
}

impl Conv {
    pub fn decode(block: &Option<ConvBlock>) -> Result<Conv> {
        let Some(b) = block else { return Ok(Conv::default()) };
        let mut weights = floats(&b.weights)?;
        let mut biases = floats(&b.biases)?;
        let means = floats(&b.bn_means)?;
        let vars = floats(&b.bn_stddivs)?; // Variances, despite the name.
        if weights.is_empty() || means.is_empty() {
            return Ok(Conv { weights, biases });
        }
        let n = means.len();
        let or = |v: Vec<f32>, d: f32| if v.is_empty() { vec![d; n] } else { v };
        let gammas = or(floats(&b.bn_gammas)?, 1.0);
        let betas = or(floats(&b.bn_betas)?, 0.0);
        biases = or(biases, 0.0);
        ensure!(
            vars.len() == n && gammas.len() == n && betas.len() == n && biases.len() == n && weights.len() % n == 0,
            "inconsistent batch normalization sizes"
        );
        let per_out = weights.len() / n;
        for o in 0..n {
            let g = gammas[o] / (vars[o] + 1e-5).sqrt();
            weights[o * per_out..(o + 1) * per_out].iter_mut().for_each(|w| *w *= g);
            biases[o] = betas[o] - g * (means[o] - biases[o]);
        }
        Ok(Conv { weights, biases })
    }
    pub fn outputs(&self) -> usize {
        self.biases.len()
    }
}

impl NetFile {
    pub fn load(path: &Path) -> Result<NetFile> {
        let raw = std::fs::read(path).with_context(|| format!("cannot read network {}", path.display()))?;
        let name = path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        Self::parse(&raw, name).with_context(|| format!("loading network {}", path.display()))
    }

    pub fn parse(raw: &[u8], name: String) -> Result<NetFile> {
        let mut data = Vec::new();
        let bytes = if raw.starts_with(&[0x1f, 0x8b]) {
            flate2::read::MultiGzDecoder::new(raw).read_to_end(&mut data).context("bad gzip data")?;
            &data[..]
        } else {
            raw
        };
        ensure!(!bytes.starts_with(b"2\n") && !bytes.starts_with(b"1\n"), "text weight files are not supported");
        let net = Net::decode(bytes).context("not an lc0 protobuf network")?;
        ensure!(net.magic == Some(MAGIC), "not an lc0 network (bad magic)");
        Self::from_net(net, name)
    }

    pub fn from_net(net: Net, name: String) -> Result<NetFile> {
        let w = net.weights.as_deref().context("file has no weights (ONNX networks are not supported)")?;
        let format = normalize(net.format.as_ref().and_then(|f| f.network_format.clone()), w);
        Ok(NetFile { net, format, name })
    }

    pub fn weights(&self) -> &Weights {
        self.net.weights.as_deref().unwrap()
    }

    pub fn save(net: &Net, path: &Path) -> Result<()> {
        let tmp = path.with_extension("tmp");
        let mut gz = flate2::write::GzEncoder::new(std::fs::File::create(&tmp)?, flate2::Compression::default());
        gz.write_all(&net.encode_to_vec())?;
        gz.finish()?.sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Wraps weights into a complete file structure.
    pub fn assemble(weights: Weights, format: NetworkFormat, params: proto::TrainingParams) -> Net {
        Net {
            magic: Some(MAGIC),
            license: None,
            min_version: Some(proto::EngineVersion { major: Some(0), minor: Some(28), patch: Some(0) }),
            format: Some(proto::Format {
                weights_encoding: Some(proto::ENCODING_LINEAR16),
                network_format: Some(format),
            }),
            training_params: Some(params),
            weights: Some(Box::new(weights)),
        }
    }

    pub fn describe(&self) -> String {
        let f = &self.format;
        let w = self.weights();
        let filters = floats(&w.input.as_ref().and_then(|i| i.weights.clone())).map_or(0, |v| v.len() / 112 / 9);
        let body = if w.encoder.is_empty() {
            let se = w.residual.first().is_some_and(|r| r.se.is_some());
            format!("{}x{} {}", w.residual.len(), filters, if se { "SE-ResNet" } else { "ResNet" })
        } else {
            let emb = floats(&w.ip_emb_b).map_or(0, |v| v.len());
            let smol = if w.smolgen_w.is_some() { " + smolgen" } else { "" };
            format!("{}x{} transformer, {} heads{}", w.encoder.len(), emb, w.headcount.unwrap_or(0), smol)
        };
        let policy = match f.policy() {
            fmt::POLICY_CONV => "conv",
            fmt::POLICY_ATTENTION => "attention",
            _ => "classical",
        };
        let value = if f.value() == fmt::VALUE_WDL { "WDL" } else { "classical" };
        let mlh = if f.moves_left() != 0 { ", moves left" } else { "" };
        format!("{body}; policy {policy}, value {value}{mlh}; input format {}", f.input())
    }
}

/// Fills in fields that old files left implicit, following lc0's own loader.
fn normalize(format: Option<NetworkFormat>, w: &Weights) -> NetworkFormat {
    let mut f = format.unwrap_or_else(|| NetworkFormat {
        input: Some(fmt::INPUT_CLASSICAL),
        output: Some(fmt::OUTPUT_CLASSICAL),
        network: Some(fmt::NET_CLASSICAL),
        ..Default::default()
    });
    match f.network() {
        n @ (0 | fmt::NET_CLASSICAL | fmt::NET_SE) => {
            f.network = Some(if n == fmt::NET_SE { fmt::NET_SE_HEADS } else { fmt::NET_CLASSICAL_HEADS });
            f.value = Some(fmt::VALUE_CLASSICAL);
            f.policy = Some(fmt::POLICY_CLASSICAL);
        }
        fmt::NET_SE_HEADS if !w.encoder.is_empty() => {
            f.network = Some(fmt::NET_ATTENTION);
            if w.smolgen_w.is_some() {
                f.ffn_activation = Some(fmt::ACT_RELU_2);
                f.smolgen_activation = Some(fmt::ACT_SWISH);
            }
        }
        fmt::NET_ATTENTION_LEGACY_MULTIHEAD => f.network = Some(fmt::NET_ATTENTION_MULTIHEAD),
        _ => {}
    }
    if f.network() == fmt::NET_ATTENTION {
        if w.policy_heads.is_some() && w.value_heads.is_some() {
            f.network = Some(fmt::NET_ATTENTION_MULTIHEAD);
            f.input_embedding = Some(fmt::EMBEDDING_PE_DENSE);
        }
        if f.input_embedding.is_none() {
            f.input_embedding = Some(fmt::EMBEDDING_PE_MAP);
        }
    }
    if f.input() == 0 {
        f.input = Some(fmt::INPUT_CLASSICAL);
    }
    f
}

/// The network to use when none is chosen.
pub const DEFAULT_NETWORK: &str = "BT4-1024x15x32h-swa-6147500-policytune-332.pb.gz";

/// Finds a network in the working directory, in `networks/`, or near the binary: the default one if any of
/// them has it, otherwise the newest in the first that has any.
pub fn discover() -> Option<PathBuf> {
    let mut dirs = vec![PathBuf::from("."), PathBuf::from("networks")];
    if let Ok(exe) = std::env::current_exe().and_then(|p| p.canonicalize()) {
        // target/release/valkyrie inside the source tree also finds the tree's networks/.
        for dir in exe.ancestors().skip(1).take(4) {
            dirs.extend([dir.to_path_buf(), dir.join("networks")]);
        }
    }
    discover_in(&dirs)
}

fn discover_in(dirs: &[PathBuf]) -> Option<PathBuf> {
    if let Some(path) = dirs.iter().map(|d| d.join(DEFAULT_NETWORK)).find(|p| p.is_file()) {
        return Some(path);
    }
    dirs.iter().find_map(|d| {
        std::fs::read_dir(d)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.to_string_lossy().ends_with(".pb.gz") || p.extension().is_some_and(|e| e == "pb"))
            .max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_network_beats_newer_ones() {
        let root = std::env::temp_dir().join(format!("valkyrie-discover-{}", std::process::id()));
        let dirs = [root.join("a"), root.join("b")];
        for d in &dirs {
            std::fs::create_dir_all(d).unwrap();
        }
        assert_eq!(discover_in(&dirs), None);
        let other = dirs[0].join("mine.pb.gz");
        std::fs::write(&other, "").unwrap();
        assert_eq!(discover_in(&dirs), Some(other.clone()));
        let default = dirs[1].join(DEFAULT_NETWORK);
        std::fs::write(&default, "").unwrap();
        std::fs::write(&other, "newer").unwrap();
        assert_eq!(discover_in(&dirs), Some(default));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
