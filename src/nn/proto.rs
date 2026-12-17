//! Message types of lc0's `net.proto` (field numbers are the file format).
use prost::Message;

#[derive(Clone, PartialEq, Message)]
pub struct Net {
    #[prost(fixed32, optional, tag = "1")]
    pub magic: Option<u32>,
    #[prost(string, optional, tag = "2")]
    pub license: Option<String>,
    #[prost(message, optional, tag = "3")]
    pub min_version: Option<EngineVersion>,
    #[prost(message, optional, tag = "4")]
    pub format: Option<Format>,
    #[prost(message, optional, tag = "5")]
    pub training_params: Option<TrainingParams>,
    #[prost(message, optional, boxed, tag = "10")]
    pub weights: Option<Box<Weights>>,
}
#[derive(Clone, PartialEq, Message)]
pub struct EngineVersion {
    #[prost(uint32, optional, tag = "1")]
    pub major: Option<u32>,
    #[prost(uint32, optional, tag = "2")]
    pub minor: Option<u32>,
    #[prost(uint32, optional, tag = "3")]
    pub patch: Option<u32>,
}
#[derive(Clone, PartialEq, Message)]
pub struct TrainingParams {
    #[prost(uint32, optional, tag = "1")]
    pub training_steps: Option<u32>,
    #[prost(float, optional, tag = "2")]
    pub learning_rate: Option<f32>,
    #[prost(float, optional, tag = "3")]
    pub mse_loss: Option<f32>,
    #[prost(float, optional, tag = "4")]
    pub policy_loss: Option<f32>,
    #[prost(float, optional, tag = "5")]
    pub accuracy: Option<f32>,
}
#[derive(Clone, PartialEq, Message)]
pub struct Format {
    #[prost(int32, optional, tag = "1")]
    pub weights_encoding: Option<i32>,
    #[prost(message, optional, tag = "2")]
    pub network_format: Option<NetworkFormat>,
}
#[derive(Clone, PartialEq, Message)]
pub struct NetworkFormat {
    #[prost(int32, optional, tag = "1")]
    pub input: Option<i32>,
    #[prost(int32, optional, tag = "2")]
    pub output: Option<i32>,
    #[prost(int32, optional, tag = "3")]
    pub network: Option<i32>,
    #[prost(int32, optional, tag = "4")]
    pub policy: Option<i32>,
    #[prost(int32, optional, tag = "5")]
    pub value: Option<i32>,
    #[prost(int32, optional, tag = "6")]
    pub moves_left: Option<i32>,
    #[prost(int32, optional, tag = "7")]
    pub default_activation: Option<i32>,
    #[prost(int32, optional, tag = "8")]
    pub smolgen_activation: Option<i32>,
    #[prost(int32, optional, tag = "9")]
    pub ffn_activation: Option<i32>,
    #[prost(int32, optional, tag = "10")]
    pub input_embedding: Option<i32>,
}

/// Enum values of `NetworkFormat`.
pub mod fmt {
    pub const INPUT_CLASSICAL: i32 = 1;
    pub const INPUT_CASTLING_PLANE: i32 = 2;
    pub const INPUT_CANONICAL: i32 = 3;
    pub const INPUT_CANONICAL_HECTOPLIES: i32 = 4;
    pub const INPUT_CANONICAL_V2: i32 = 5;
    pub const INPUT_CANONICAL_HECTOPLIES_ARMAGEDDON: i32 = 132;
    pub const INPUT_CANONICAL_V2_ARMAGEDDON: i32 = 133;

    pub const OUTPUT_CLASSICAL: i32 = 1;
    pub const OUTPUT_WDL: i32 = 2;

    pub const NET_CLASSICAL: i32 = 1;
    pub const NET_SE: i32 = 2;
    pub const NET_CLASSICAL_HEADS: i32 = 3;
    pub const NET_SE_HEADS: i32 = 4;
    pub const NET_ONNX: i32 = 5;
    pub const NET_ATTENTION: i32 = 6;
    pub const NET_ATTENTION_MULTIHEAD: i32 = 7;
    pub const NET_ATTENTION_LEGACY_MULTIHEAD: i32 = 134;

    pub const POLICY_CLASSICAL: i32 = 1;
    pub const POLICY_CONV: i32 = 2;
    pub const POLICY_ATTENTION: i32 = 3;

    pub const VALUE_CLASSICAL: i32 = 1;
    pub const VALUE_WDL: i32 = 2;

    pub const EMBEDDING_PE_MAP: i32 = 1;
    pub const EMBEDDING_PE_DENSE: i32 = 2;

    pub const ACT_RELU_2: i32 = 8;
    pub const ACT_SWISH: i32 = 7;
}

pub const ENCODING_LINEAR16: i32 = 1;
pub const ENCODING_FLOAT16: i32 = 2;
pub const ENCODING_BFLOAT16: i32 = 3;
pub const ENCODING_FLOAT32: i32 = 4;

#[derive(Clone, PartialEq, Message)]
pub struct Layer {
    #[prost(float, optional, tag = "1")]
    pub min_val: Option<f32>,
    #[prost(float, optional, tag = "2")]
    pub max_val: Option<f32>,
    #[prost(bytes = "vec", optional, tag = "3")]
    pub params: Option<Vec<u8>>,
    #[prost(int32, optional, tag = "4")]
    pub encoding: Option<i32>,
    #[prost(uint32, repeated, packed = "false", tag = "5")]
    pub dims: Vec<u32>,
}

/// Declares messages whose fields are all optional sub-messages or repeated messages.
macro_rules! messages {
    ($( $name:ident { $( $kind:ident $field:ident : $ty:ty = $tag:literal ),* $(,)? } )*) => {
        $( messages!(@one $name [] $( $kind $field : $ty = $tag, )* ); )*
    };
    (@one $name:ident [$($done:tt)*]) => {
        #[derive(Clone, PartialEq, Message)]
        pub struct $name { $($done)* }
    };
    (@one $name:ident [$($done:tt)*] opt $f:ident : $ty:ty = $tag:literal, $($rest:tt)*) => {
        messages!(@one $name [$($done)* #[prost(message, optional, tag = $tag)] pub $f: Option<$ty>,] $($rest)*);
    };
    (@one $name:ident [$($done:tt)*] rep $f:ident : $ty:ty = $tag:literal, $($rest:tt)*) => {
        messages!(@one $name [$($done)* #[prost(message, repeated, tag = $tag)] pub $f: Vec<$ty>,] $($rest)*);
    };
    (@one $name:ident [$($done:tt)*] num $f:ident : $ty:ty = $tag:literal, $($rest:tt)*) => {
        messages!(@one $name [$($done)* #[prost(uint32, optional, tag = $tag)] pub $f: Option<$ty>,] $($rest)*);
    };
    (@one $name:ident [$($done:tt)*] str $f:ident : $ty:ty = $tag:literal, $($rest:tt)*) => {
        messages!(@one $name [$($done)* #[prost(string, optional, tag = $tag)] pub $f: Option<$ty>,] $($rest)*);
    };
}

messages! {
    ConvBlock {
        opt weights: Layer = "1", opt biases: Layer = "2", opt bn_means: Layer = "3",
        opt bn_stddivs: Layer = "4", opt bn_gammas: Layer = "5", opt bn_betas: Layer = "6",
    }
    SeUnit { opt w1: Layer = "1", opt b1: Layer = "2", opt w2: Layer = "3", opt b2: Layer = "4" }
    Residual { opt conv1: ConvBlock = "1", opt conv2: ConvBlock = "2", opt se: SeUnit = "3" }
    Smolgen {
        opt compress: Layer = "1", opt dense1_w: Layer = "2", opt dense1_b: Layer = "3",
        opt ln1_gammas: Layer = "4", opt ln1_betas: Layer = "5", opt dense2_w: Layer = "6",
        opt dense2_b: Layer = "7", opt ln2_gammas: Layer = "8", opt ln2_betas: Layer = "9",
    }
    Mha {
        opt q_w: Layer = "1", opt q_b: Layer = "2", opt k_w: Layer = "3", opt k_b: Layer = "4",
        opt v_w: Layer = "5", opt v_b: Layer = "6", opt dense_w: Layer = "7", opt dense_b: Layer = "8",
        opt smolgen: Smolgen = "9", opt rpe_q: Layer = "10", opt rpe_k: Layer = "11", opt rpe_v: Layer = "12",
    }
    Ffn { opt dense1_w: Layer = "1", opt dense1_b: Layer = "2", opt dense2_w: Layer = "3", opt dense2_b: Layer = "4" }
    EncoderLayer {
        opt mha: Mha = "1", opt ln1_gammas: Layer = "2", opt ln1_betas: Layer = "3",
        opt ffn: Ffn = "4", opt ln2_gammas: Layer = "5", opt ln2_betas: Layer = "6",
    }
    PolicyHead {
        opt ip_pol_w: Layer = "1", opt ip_pol_b: Layer = "2", opt ip2_pol_w: Layer = "3", opt ip2_pol_b: Layer = "4",
        opt ip3_pol_w: Layer = "5", opt ip3_pol_b: Layer = "6", opt ip4_pol_w: Layer = "7",
        rep pol_encoder: EncoderLayer = "8", num pol_headcount: u32 = "9",
        opt policy1: ConvBlock = "10", opt policy: ConvBlock = "11",
    }
    ValueHead {
        opt ip_val_w: Layer = "1", opt ip_val_b: Layer = "2", opt ip1_val_w: Layer = "3", opt ip1_val_b: Layer = "4",
        opt ip2_val_w: Layer = "5", opt ip2_val_b: Layer = "6", opt value: ConvBlock = "11",
    }
    PolicyHeadMap { str key: String = "1", opt value: PolicyHead = "2" }
    PolicyHeads {
        opt ip_pol_w: Layer = "1", opt ip_pol_b: Layer = "2", opt vanilla: PolicyHead = "3",
        opt optimistic_st: PolicyHead = "4", opt soft: PolicyHead = "5", opt opponent: PolicyHead = "6",
        rep policy_head_map: PolicyHeadMap = "7",
    }
    ValueHeadMap { str key: String = "1", opt value: ValueHead = "2" }
    ValueHeads {
        opt winner: ValueHead = "1", opt q: ValueHead = "2", opt st: ValueHead = "3",
        rep value_head_map: ValueHeadMap = "4",
    }
    Weights {
        opt input: ConvBlock = "1", rep residual: Residual = "2",
        opt policy: ConvBlock = "3", opt ip_pol_w: Layer = "4", opt ip_pol_b: Layer = "5",
        opt value: ConvBlock = "6", opt ip1_val_w: Layer = "7", opt ip1_val_b: Layer = "8",
        opt ip2_val_w: Layer = "9", opt ip2_val_b: Layer = "10",
        opt policy1: ConvBlock = "11", opt moves_left: ConvBlock = "12",
        opt ip1_mov_w: Layer = "13", opt ip1_mov_b: Layer = "14", opt ip2_mov_w: Layer = "15", opt ip2_mov_b: Layer = "16",
        opt ip2_pol_w: Layer = "17", opt ip2_pol_b: Layer = "18", opt ip3_pol_w: Layer = "19", opt ip3_pol_b: Layer = "20",
        rep pol_encoder: EncoderLayer = "21", opt ip4_pol_w: Layer = "22", num pol_headcount: u32 = "24",
        opt ip_emb_w: Layer = "25", opt ip_emb_b: Layer = "26",
        rep encoder: EncoderLayer = "27", num headcount: u32 = "28",
        opt ip_val_w: Layer = "29", opt ip_val_b: Layer = "30", opt ip_mov_w: Layer = "31", opt ip_mov_b: Layer = "32",
        opt ip_mult_gate: Layer = "33", opt ip_add_gate: Layer = "34",
        opt smolgen_w: Layer = "35", opt smolgen_b: Layer = "36",
        opt ip_emb_preproc_w: Layer = "37", opt ip_emb_preproc_b: Layer = "38",
        opt ip_emb_ln_gammas: Layer = "39", opt ip_emb_ln_betas: Layer = "40",
        opt ip_emb_ffn: Ffn = "41", opt ip_emb_ffn_ln_gammas: Layer = "42", opt ip_emb_ffn_ln_betas: Layer = "43",
        opt value_heads: ValueHeads = "44", opt policy_heads: PolicyHeads = "45",
    }
}
