//! 3x3 convolution on an 8x8 board through Winograd's F(4x4, 3x3), written with ordinary
//! tensor operations so that gradients come for free. It needs a quarter of the
//! multiplications of the direct method and turns them into large matrix products.
//!
//! Activations are `[64 squares, batch, channels]` throughout the network. In that layout each
//! transform is a single product with a constant matrix and nothing ever has to be permuted.
use burn::tensor::{DType, Device, Tensor, TensorData};

const H: f32 = std::f32::consts::FRAC_1_SQRT_2;
const R: f32 = std::f32::consts::SQRT_2;

/// Input transform for the interpolation points 0, ±√½, ±√2 and infinity.
const B: [[f32; 6]; 6] = [
    [1.0, 0.0, -2.5, 0.0, 1.0, 0.0],
    [0.0, -R, -2.0, H, 1.0, 0.0],
    [0.0, R, -2.0, -H, 1.0, 0.0],
    [0.0, -H, -0.5, R, 1.0, 0.0],
    [0.0, H, -0.5, -R, 1.0, 0.0],
    [0.0, 1.0, 0.0, -2.5, 0.0, 1.0],
];
/// Kernel transform.
const G: [[f32; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [-2.0 / 3.0, -R / 3.0, -1.0 / 3.0],
    [-2.0 / 3.0, R / 3.0, -1.0 / 3.0],
    [1.0 / 6.0, R / 6.0, 1.0 / 3.0],
    [1.0 / 6.0, -R / 6.0, 1.0 / 3.0],
    [0.0, 0.0, 1.0],
];
/// Output transform.
const A: [[f32; 6]; 4] = [
    [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    [0.0, H, -H, R, -R, 0.0],
    [0.0, 0.5, 0.5, 2.0, 2.0, 0.0],
    [0.0, H / 2.0, -H / 2.0, 2.0 * R, -2.0 * R, 1.0],
];

/// Prepares a tensor for checks that need full single precision. On CUDA, burn multiplies 32-bit
/// matrices on tensor cores that keep only 10 bits of each mantissa (TF32). Training does not mind,
/// and 64-bit matrices avoid it. Metal has neither.
pub fn exact<const D: usize>(t: Tensor<D>) -> Tensor<D> {
    if cfg!(target_os = "macos") { t } else { t.cast(DType::F64) }
}

/// The constant matrices, kept on the device.
pub struct Winograd {
    /// `[36 points * 4 tiles, 64]`
    input: Tensor<2>,
    /// `[9, 36]`
    kernel: Tensor<2>,
    /// `[64, 36 points * 4 tiles]`
    output: Tensor<2>,
}

impl Winograd {
    pub fn new(device: &Device) -> Winograd {
        let mut input = vec![0.0; 144 * 64];
        let mut output = vec![0.0; 64 * 144];
        let mut kernel = vec![0.0; 9 * 36];
        for (i, j) in (0..6).flat_map(|i| (0..6).map(move |j| (i, j))) {
            let point = i * 6 + j;
            for (y, x) in (0..3).flat_map(|y| (0..3).map(move |x| (y, x))) {
                kernel[(y * 3 + x) * 36 + point] = G[i][y] * G[j][x];
            }
            for tile in 0..4 {
                let (rank, file) = (tile / 2 * 4, tile % 2 * 4);
                let row = point * 4 + tile;
                for (a, b) in (0..6).flat_map(|a| (0..6).map(move |b| (a, b))) {
                    // Tiles overlap by one square on each side; off-board squares are zero.
                    let (r, f) = (rank + a, file + b);
                    if (1..9).contains(&r) && (1..9).contains(&f) {
                        input[row * 64 + (r - 1) * 8 + f - 1] = B[i][a] * B[j][b];
                    }
                }
                for (a, b) in (0..4).flat_map(|a| (0..4).map(move |b| (a, b))) {
                    output[((rank + a) * 8 + file + b) * 144 + row] = A[a][i] * A[b][j];
                }
            }
        }
        let t = |v: Vec<f32>, r: usize, c: usize| Tensor::from_data(TensorData::new(v, [r, c]), device);
        Winograd { input: t(input, 144, 64), kernel: t(kernel, 9, 36), output: t(output, 64, 144) }
    }

    /// For use with `exact` tensors.
    pub fn exact(self) -> Winograd {
        Winograd { input: exact(self.input), kernel: exact(self.kernel), output: exact(self.output) }
    }

    /// Same result as a convolution with stride 1 and padding 1.
    /// `x` is `[64, n, inputs]` and `weight` is `[outputs, inputs, 3, 3]`.
    pub fn conv(&self, x: Tensor<3>, weight: Tensor<4>) -> Tensor<3> {
        let [_, n, _] = x.dims();
        let [co, ci, _, _] = weight.dims();
        let w = weight.reshape([co * ci, 9]).matmul(self.kernel.clone());
        let w: Tensor<3> = w.reshape([co, ci, 36]).permute([2, 1, 0]);
        let x = self.input.clone().matmul(x.reshape([64, n * ci])).reshape([36, 4 * n, ci]);
        let y = x.matmul(w).reshape([144, n * co]);
        self.output.clone().matmul(y).reshape([64, n, co])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::ops::ConvOptions;
    use burn::tensor::{Distribution, module::conv2d};

    #[test]
    fn equals_a_direct_convolution() {
        let d = crate::gpu();
        let x = exact(Tensor::<4>::random([3, 5, 8, 8], Distribution::Normal(0.0, 1.0), &d));
        let w = exact(Tensor::<4>::random([7, 5, 3, 3], Distribution::Normal(0.0, 1.0), &d));
        let direct = conv2d(x.clone(), w.clone(), None, ConvOptions::new([1, 1], [1, 1], [1, 1], 1));
        let x = x.reshape([3, 5, 64]).permute([2, 0, 1]);
        let ours = Winograd::new(&d).exact().conv(x, w).permute([1, 2, 0]).reshape([3, 7, 8, 8]);
        let diff = (direct - ours).abs().max().into_data_as::<f32>().try_to_vec::<f32>().unwrap()[0];
        assert!(diff < 1e-4, "{diff}");
    }

    /// Run with `--ignored --nocapture` to compare speeds.
    #[test]
    #[ignore]
    fn speed() {
        let d = crate::gpu();
        let wino = Winograd::new(&d);
        let x = Tensor::<4>::random([1024, 128, 8, 8], Distribution::Normal(0.0, 1.0), &d);
        let w = Tensor::<4>::random([128, 128, 3, 3], Distribution::Normal(0.0, 0.03), &d);
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let mut y = x.clone();
            for _ in 0..20 {
                y = conv2d(y, w.clone(), None, ConvOptions::new([1, 1], [1, 1], [1, 1], 1));
            }
            y.sum().into_scalar::<f32>();
            println!("direct: {:.2} ms per layer", t.elapsed().as_secs_f64() * 50.0);
        }
        for _ in 0..3 {
            let t = std::time::Instant::now();
            let mut y = x.clone().reshape([64, 1024, 128]);
            for _ in 0..20 {
                y = wino.conv(y, w.clone());
            }
            y.sum().into_scalar::<f32>();
            println!("winograd: {:.2} ms per layer", t.elapsed().as_secs_f64() * 50.0);
        }
    }

    #[test]
    #[ignore]
    fn products() {
        let d = crate::gpu();
        for (b, m, k, n) in [
            (1usize, 4096usize, 4096usize, 4096usize),
            (36, 4096, 128, 128),
            (1, 144, 64, 131072),
            (1, 64, 144, 131072),
            (1, 131072, 64, 144),
        ] {
            let x = Tensor::<3>::random([b, m, k], Distribution::Normal(0.0, 1.0), &d);
            let y = Tensor::<3>::random([b, k, n], Distribution::Normal(0.0, 1.0), &d);
            let mut best = f64::MAX;
            for _ in 0..6 {
                let t = std::time::Instant::now();
                for _ in 0..4 {
                    d.flush().unwrap();
                    let _z = x.clone().matmul(y.clone());
                }
                d.sync().unwrap();
                best = best.min(t.elapsed().as_secs_f64() / 4.0);
            }
            println!("{b}x{m}x{k}x{n}: {:.2} ms, {:.2} TFLOPS", best * 1e3, 2.0 * (b * m * k * n) as f64 / best / 1e12);
        }
    }
}
