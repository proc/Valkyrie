//! The trainable network: an SE-ResNet with convolutional policy, WDL and moves-left heads,
//! and its conversion to lc0's file format.
use crate::winograd::{Winograd, exact};
use burn::module::{Module, ModuleMapper, Param};
use burn::nn::{BatchNorm, BatchNormConfig, Initializer, Linear, LinearConfig};
use burn::tensor::activation::{relu, sigmoid};
use burn::tensor::{Device, Int, Tensor};
use valkyrie::nn::NetFile;
use valkyrie::nn::policy::{POLICY_SIZE, conv_policy_map};
use valkyrie::nn::proto::{self, ConvBlock, Layer, Net, NetworkFormat, Weights, fmt};

const POLICY_PLANES: usize = 80;
const VALUE_PLANES: usize = 32;
const MOVES_PLANES: usize = 8;
/// The moves-left head predicts in units of this many plies while training.
pub const MOVES_SCALE: f32 = 20.0;

/// A 3x3 or 1x1 convolution. Activations are `[64 squares, batch, channels]`.
#[derive(Module, Debug)]
pub struct Conv {
    /// `[outputs, inputs, size, size]`
    weight: Param<Tensor<4>>,
}

impl Conv {
    fn new(inputs: usize, outputs: usize, size: usize, device: &Device) -> Self {
        let init = Initializer::KaimingNormal { gain: 1.0, fan_out_only: false };
        Conv { weight: init.init_with([outputs, inputs, size, size], Some(inputs * size * size), None, device) }
    }
    fn forward(&self, x: Tensor<3>, w: &Winograd) -> Tensor<3> {
        let [co, ci, size, _] = self.weight.dims();
        if size == 3 {
            return w.conv(x, self.weight.val());
        }
        let [_, n, _] = x.dims();
        x.reshape([64 * n, ci]).matmul(self.weight.val().reshape([co, ci]).transpose()).reshape([64, n, co])
    }
}

/// Convolution and batch normalization.
#[derive(Module, Debug)]
pub struct ConvNorm {
    conv: Conv,
    norm: BatchNorm,
}

impl ConvNorm {
    fn new(inputs: usize, outputs: usize, size: usize, device: &Device) -> Self {
        ConvNorm {
            conv: Conv::new(inputs, outputs, size, device),
            norm: BatchNormConfig::new(outputs).with_momentum(0.02).init(device),
        }
    }
    fn forward(&self, x: Tensor<3>, w: &Winograd) -> Tensor<3> {
        let x = self.conv.forward(x, w);
        let [s, n, c] = x.dims();
        self.norm.forward(x.reshape([s * n, c])).reshape([s, n, c])
    }
    fn export(&self) -> Option<ConvBlock> {
        Some(ConvBlock {
            weights: layer(self.conv.weight.val()),
            bn_means: layer(self.norm.running_mean.value_sync()),
            bn_stddivs: layer(self.norm.running_var.value_sync()),
            bn_gammas: layer(self.norm.gamma.val()),
            bn_betas: layer(self.norm.beta.val()),
            ..Default::default()
        })
    }
}

#[derive(Module, Debug)]
pub struct Block {
    conv1: ConvNorm,
    conv2: ConvNorm,
    squeeze: Linear,
    excite: Linear,
}

impl Block {
    fn new(width: usize, device: &Device) -> Self {
        let se = (width / 8).max(4).next_multiple_of(4);
        Block {
            conv1: ConvNorm::new(width, width, 3, device),
            conv2: ConvNorm::new(width, width, 3, device),
            squeeze: LinearConfig::new(width, se).init(device),
            excite: LinearConfig::new(se, 2 * width).init(device),
        }
    }
    fn forward(&self, x: Tensor<3>, w: &Winograd) -> Tensor<3> {
        let y = self.conv2.forward(relu(self.conv1.forward(x.clone(), w)), w);
        let [_, n, c] = y.dims();
        let pooled = y.clone().mean_dim(0).reshape([n, c]);
        let g = self.excite.forward(relu(self.squeeze.forward(pooled)));
        let scale = sigmoid(g.clone().narrow(1, 0, c)).reshape([1, n, c]);
        let shift = g.narrow(1, c, c).reshape([1, n, c]);
        relu(y * scale + shift + x)
    }
}

#[derive(Module, Debug)]
pub struct Model {
    input: ConvNorm,
    blocks: Vec<Block>,
    policy1: ConvNorm,
    policy2: Conv,
    policy_bias: Param<Tensor<1>>,
    /// Position of every policy entry in the flattened policy planes.
    policy_map: Param<Tensor<1, Int>>,
    value_conv: ConvNorm,
    value1: Linear,
    value2: Linear,
    moves_conv: ConvNorm,
    moves1: Linear,
    moves2: Linear,
}

pub struct Output {
    /// `[batch, 1858]` logits.
    pub policy: Tensor<2>,
    /// `[batch, 3]` win, draw, loss logits.
    pub value: Tensor<2>,
    /// `[batch, 1]`, in units of `MOVES_SCALE` plies.
    pub moves: Tensor<2>,
}

impl Model {
    pub fn new(blocks: usize, width: usize, device: &Device) -> Model {
        let map: Vec<i32> = conv_policy_map(POLICY_PLANES)
            .iter()
            .map(|&i| i as usize)
            // The engine stores planes last, this network stores them first.
            .map(|i| (i % POLICY_PLANES * 64 + i / POLICY_PLANES) as i32)
            .collect();
        assert_eq!(map.len(), POLICY_SIZE);
        Model {
            input: ConvNorm::new(112, width, 3, device),
            blocks: (0..blocks).map(|_| Block::new(width, device)).collect(),
            policy1: ConvNorm::new(width, width, 3, device),
            policy2: Conv::new(width, POLICY_PLANES, 3, device),
            policy_bias: Initializer::Zeros.init([POLICY_PLANES], device),
            policy_map: Param::initialized(burn::module::ParamId::new(), Tensor::from_data(map.as_slice(), device)),
            value_conv: ConvNorm::new(width, VALUE_PLANES, 1, device),
            value1: LinearConfig::new(VALUE_PLANES * 64, 128).init(device),
            value2: LinearConfig::new(128, 3).init(device),
            moves_conv: ConvNorm::new(width, MOVES_PLANES, 1, device),
            moves1: LinearConfig::new(MOVES_PLANES * 64, 64).init(device),
            moves2: LinearConfig::new(64, 1).init(device),
        }
    }

    /// A copy that computes with `exact` tensors.
    pub fn exact(self) -> Model {
        struct Exact;
        impl ModuleMapper for Exact {
            fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
                p.map(exact)
            }
        }
        self.map(&mut Exact)
    }

    /// `planes` is `[batch, 112, 64]`.
    pub fn forward(&self, planes: Tensor<3>, w: &Winograd) -> Output {
        let [n, _, _] = planes.dims();
        // Heads see plane after plane, like in lc0.
        let flatten = |x: Tensor<3>, c: usize| x.permute([1, 2, 0]).reshape([n, c * 64]);
        let mut x = relu(self.input.forward(planes.permute([2, 0, 1]), w));
        for b in &self.blocks {
            x = b.forward(x, w);
        }
        let p = self.policy2.forward(relu(self.policy1.forward(x.clone(), w)), w);
        let p = p + self.policy_bias.val().reshape([1, 1, POLICY_PLANES]);
        let policy = flatten(p, POLICY_PLANES).select(1, self.policy_map.val());
        let v = flatten(relu(self.value_conv.forward(x.clone(), w)), VALUE_PLANES);
        let value = self.value2.forward(relu(self.value1.forward(v)));
        let m = flatten(relu(self.moves_conv.forward(x, w)), MOVES_PLANES);
        let moves = relu(self.moves2.forward(relu(self.moves1.forward(m))));
        Output { policy, value, moves }
    }

    pub fn export(&self, steps: u32) -> Net {
        let dense = |l: &Linear| (layer(l.weight.val().transpose()), layer(l.bias.as_ref().unwrap().val()));
        let mut w = Weights { input: self.input.export(), ..Default::default() };
        for b in &self.blocks {
            let ((w1, b1), (w2, b2)) = (dense(&b.squeeze), dense(&b.excite));
            w.residual.push(proto::Residual {
                conv1: b.conv1.export(),
                conv2: b.conv2.export(),
                se: Some(proto::SeUnit { w1, b1, w2, b2 }),
            });
        }
        w.policy1 = self.policy1.export();
        w.policy = Some(ConvBlock {
            weights: layer(self.policy2.weight.val()),
            biases: layer(self.policy_bias.val()),
            ..Default::default()
        });
        w.value = self.value_conv.export();
        (w.ip1_val_w, w.ip1_val_b) = dense(&self.value1);
        (w.ip2_val_w, w.ip2_val_b) = dense(&self.value2);
        w.moves_left = self.moves_conv.export();
        (w.ip1_mov_w, w.ip1_mov_b) = dense(&self.moves1);
        let scale = |t: Tensor<1>| layer(t * MOVES_SCALE);
        w.ip2_mov_w = scale(self.moves2.weight.val().transpose().flatten(0, 1));
        w.ip2_mov_b = scale(self.moves2.bias.as_ref().unwrap().val());
        let format = NetworkFormat {
            input: Some(fmt::INPUT_CLASSICAL),
            output: Some(fmt::OUTPUT_WDL),
            network: Some(fmt::NET_SE_HEADS),
            policy: Some(fmt::POLICY_CONV),
            value: Some(fmt::VALUE_WDL),
            moves_left: Some(1),
            ..Default::default()
        };
        let params = proto::TrainingParams { training_steps: Some(steps), ..Default::default() };
        NetFile::assemble(w, format, params)
    }
}

fn layer<const D: usize>(t: Tensor<D>) -> Option<Layer> {
    Some(Layer::from_f32(&t.into_data_as::<f32>().try_to_vec::<f32>().unwrap()))
}
