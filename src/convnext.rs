//! DINOv3 ConvNeXt convolutional backbone.

use alloc::{vec, vec::Vec};

use burn::{
    config::Config,
    module::{Flag, Module, Param},
    nn::{
        Gelu, Initializer, LayerNorm, LayerNormConfig, Linear, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{DType, Device, Distribution, FloatDType, Tensor},
};

use crate::model::{DinoFeatures, DinoIntermediateLayer, LayerSelection};

const CONVNEXT_NORM_EPS: f64 = 1e-6;

fn convnext_layer_norm(dim: usize, device: &Device) -> LayerNorm {
    LayerNormConfig::new(dim)
        .with_epsilon(CONVNEXT_NORM_EPS)
        .init(device)
}

fn convnext_conv2d(
    channels: [usize; 2],
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: PaddingConfig2d,
    groups: usize,
    device: &Device,
) -> Conv2d {
    let mut conv = Conv2dConfig::new(channels, kernel_size)
        .with_stride(stride)
        .with_padding(padding)
        .with_groups(groups)
        .with_bias(false)
        .with_initializer(Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        })
        .init(device);
    conv.bias = Some(Initializer::Zeros.init([channels[1]], device));
    conv
}

fn convnext_linear(input: usize, output: usize, device: &Device) -> Linear {
    Linear {
        weight: Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        }
        .init([input, output], device),
        bias: Some(Initializer::Zeros.init([output], device)),
    }
}

fn layer_norm_channels_first(norm: &LayerNorm, x: Tensor<4>) -> Tensor<4> {
    norm.forward(x.permute([0, 2, 3, 1])).permute([0, 3, 1, 2])
}

/// Stochastic depth (per-sample drop path) applied to residual branches during training.
///
/// Drops entire samples along axis `0` with probability [`Self::prob`] and rescales kept samples
/// by `1 / (1 - prob)` while [`Self::training`] is enabled and `x` lives on an autodiff device.
#[derive(Module, Debug)]
pub struct DropPath {
    /// Probability of zeroing out an entire sample in the residual branch.
    pub prob: f64,
    /// Training mode flag (cleared by [`Module::freeze`] / [`Module::valid`]).
    pub training: Param<Flag>,
}

impl DropPath {
    /// Initialize a [`DropPath`] module with drop probability `prob` in `[0, 1)`.
    ///
    /// # Panics
    ///
    /// Panics if `prob` is not finite or outside `[0.0, 1.0)`.
    pub fn new(prob: f64) -> Self {
        assert!(
            prob.is_finite() && (0.0..1.0).contains(&prob),
            "drop path probability must be finite and in [0, 1), got {prob}"
        );
        Self {
            prob,
            training: Param::from_bool(true),
        }
    }

    /// Apply per-sample stochastic depth to `x`.
    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        if !self.training.is_enabled() || !x.device().is_autodiff() || self.prob == 0.0 {
            return x;
        }
        let keep_prob = 1.0 - self.prob;
        let mut shape = [1; D];
        if D > 0 {
            shape[0] = x.dims()[0];
        }
        let device = x.device();
        let input_dtype = x.dtype();
        let mask_dtype = match input_dtype {
            DType::F16 | DType::BF16 => DType::F32,
            other => other,
        };
        let mut scale = Tensor::<D>::random(
            shape,
            Distribution::Bernoulli(keep_prob),
            (&device, mask_dtype),
        ) / keep_prob;
        if mask_dtype != input_dtype {
            scale = scale.cast(FloatDType::from(input_dtype));
        }
        x * scale
    }
}

/// Stem or inter-stage downsampling layer in a [`ConvNeXt`] backbone.
///
/// Each variant wraps a 2-tuple so Burn's module path uses `.0` and `.1` indices matching
/// PyTorch's `nn.Sequential` layout when enum variant names are skipped.
#[derive(Module, Debug)]
pub enum DownsampleLayer {
    /// Initial patch stem: `4x4` stride-4 convolution followed by channels-first layer norm.
    Stem((Conv2d, LayerNorm)),
    /// Inter-stage downsampler: channels-first layer norm followed by `2x2` stride-2 convolution.
    Downsample((LayerNorm, Conv2d)),
}

impl DownsampleLayer {
    /// Initialize the stem layer (`4x4` stride-4 convolution followed by channels-first layer norm).
    pub fn stem(in_chans: usize, out_chans: usize, device: &Device) -> Self {
        let conv = convnext_conv2d(
            [in_chans, out_chans],
            [4, 4],
            [4, 4],
            PaddingConfig2d::Valid,
            1,
            device,
        );
        let norm = convnext_layer_norm(out_chans, device);
        Self::Stem((conv, norm))
    }

    /// Initialize an inter-stage downsampling layer (channels-first layer norm followed by `2x2`
    /// stride-2 convolution).
    pub fn downsample(in_chans: usize, out_chans: usize, device: &Device) -> Self {
        let norm = convnext_layer_norm(in_chans, device);
        let conv = convnext_conv2d(
            [in_chans, out_chans],
            [2, 2],
            [2, 2],
            PaddingConfig2d::Valid,
            1,
            device,
        );
        Self::Downsample((norm, conv))
    }

    /// Apply the stem or downsampling layer to an NCHW tensor `[batch, channels, height, width]`.
    ///
    /// # Panics
    ///
    /// Panics if the input spatial dimensions are smaller than the convolution kernel (`4x4` for
    /// [`Self::Stem`], `2x2` for [`Self::Downsample`]).
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [_, _, height, width] = x.dims();
        match self {
            Self::Stem((conv, norm)) => {
                assert!(
                    height >= 4 && width >= 4,
                    "ConvNeXt stem requires spatial dimensions >= 4x4, got {height}x{width}"
                );
                layer_norm_channels_first(norm, conv.forward(x))
            }
            Self::Downsample((norm, conv)) => {
                assert!(
                    height >= 2 && width >= 2,
                    "ConvNeXt downsample requires spatial dimensions >= 2x2, got {height}x{width}"
                );
                conv.forward(layer_norm_channels_first(norm, x))
            }
        }
    }
}

/// ConvNeXt residual block: `7x7` depthwise convolution, channels-last layer norm, inverted
/// bottleneck pointwise MLP, optional LayerScale, and stochastic depth.
#[derive(Module, Debug)]
pub struct ConvNeXtBlock {
    /// Depthwise `7x7` convolution (`groups = dim`, padding `3`).
    pub dwconv: Conv2d,
    /// Channels-last layer normalization (`eps = 1e-6`).
    pub norm: LayerNorm,
    /// Pointwise expansion projection `[dim -> 4 * dim]`.
    pub pwconv1: Linear,
    /// GELU nonlinearity.
    pub act: Gelu,
    /// Pointwise projection `[4 * dim -> dim]`.
    pub pwconv2: Linear,
    /// Optional learnable LayerScale multipliers of shape `[dim]`.
    pub gamma: Option<Param<Tensor<1>>>,
    /// Stochastic depth residual drop path.
    pub drop_path: DropPath,
}

impl ConvNeXtBlock {
    /// Initialize a [`ConvNeXtBlock`] on `device`.
    ///
    /// # Panics
    ///
    /// Panics if `dim == 0`, `drop_path` is not finite or outside `[0, 1)`, or
    /// `layer_scale_init_value` is not finite.
    pub fn new(dim: usize, drop_path: f64, layer_scale_init_value: f32, device: &Device) -> Self {
        assert!(dim > 0, "ConvNeXt block dimension must be positive");
        assert!(
            layer_scale_init_value.is_finite(),
            "layer_scale_init_value must be finite, got {layer_scale_init_value}"
        );
        let dwconv = convnext_conv2d(
            [dim, dim],
            [7, 7],
            [1, 1],
            PaddingConfig2d::Explicit(3, 3, 3, 3),
            dim,
            device,
        );
        let norm = convnext_layer_norm(dim, device);
        let pwconv1 = convnext_linear(dim, 4 * dim, device);
        let act = Gelu::new();
        let pwconv2 = convnext_linear(4 * dim, dim, device);
        let gamma = (layer_scale_init_value > 0.0).then(|| {
            Initializer::Constant {
                value: layer_scale_init_value.into(),
            }
            .init([dim], device)
        });
        let drop_path = DropPath::new(drop_path);
        Self {
            dwconv,
            norm,
            pwconv1,
            act,
            pwconv2,
            gamma,
            drop_path,
        }
    }

    /// Run the ConvNeXt block on an NCHW tensor `[batch, dim, height, width]`.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let input = x.clone();
        let x = self.dwconv.forward(x).permute([0, 2, 3, 1]);
        let x = self
            .pwconv2
            .forward(self.act.forward(self.pwconv1.forward(self.norm.forward(x))));
        let x = match &self.gamma {
            Some(gamma) => x * gamma.val().unsqueeze::<4>(),
            None => x,
        };
        let x = x.permute([0, 3, 1, 2]);
        input + self.drop_path.forward(x)
    }
}

/// Configuration for [`ConvNeXt`].
///
/// Use [`Self::new`] for custom stage depths and widths or one of the preset constructors
/// ([`Self::convnext_tiny`], [`Self::convnext_small`], [`Self::convnext_base`],
/// [`Self::convnext_large`]), then customize optional fields with `.with_*` before calling
/// [`Self::init`].
#[derive(Config, Debug)]
pub struct ConvNeXtConfig {
    /// Number of [`ConvNeXtBlock`]s in each of the four stages.
    pub depths: [usize; 4],
    /// Channel width of each of the four stages.
    pub dims: [usize; 4],
    /// Number of input image channels.
    #[config(default = 3)]
    pub in_chans: usize,
    /// Maximum stochastic depth drop rate linearly ramped across all blocks from `0.0`.
    #[config(default = 0.0)]
    pub drop_path_rate: f64,
    /// Initial value for per-channel LayerScale `gamma`; values `<= 0.0` disable LayerScale.
    #[config(default = 1e-6)]
    pub layer_scale_init_value: f32,
}

impl ConvNeXtConfig {
    /// Initialize a [`ConvNeXt`] backbone on `device`.
    ///
    /// # Panics
    ///
    /// Panics if `in_chans == 0`, any stage dimension is `0`, `drop_path_rate` is not finite or
    /// outside `[0, 1)`, or `layer_scale_init_value` is not finite.
    pub fn init(&self, device: &Device) -> ConvNeXt {
        assert!(
            self.in_chans > 0,
            "ConvNeXt requires a positive number of input channels"
        );
        assert!(
            self.dims.iter().all(|&dim| dim > 0),
            "ConvNeXt stage dimensions must all be positive"
        );
        assert!(
            self.drop_path_rate.is_finite() && (0.0..1.0).contains(&self.drop_path_rate),
            "drop_path_rate must be finite and in [0, 1), got {}",
            self.drop_path_rate
        );
        assert!(
            self.layer_scale_init_value.is_finite(),
            "layer_scale_init_value must be finite, got {}",
            self.layer_scale_init_value
        );

        let mut downsample_layers = Vec::with_capacity(4);
        downsample_layers.push(DownsampleLayer::stem(self.in_chans, self.dims[0], device));
        for i in 0..3 {
            downsample_layers.push(DownsampleLayer::downsample(
                self.dims[i],
                self.dims[i + 1],
                device,
            ));
        }

        let total_blocks: usize = self.depths.iter().sum();
        let mut stages = Vec::with_capacity(4);
        let mut block_idx = 0usize;
        for stage_idx in 0..4 {
            let dim = self.dims[stage_idx];
            let depth = self.depths[stage_idx];
            let mut blocks = Vec::with_capacity(depth);
            for _ in 0..depth {
                let dp_rate = if total_blocks <= 1 {
                    0.0
                } else {
                    self.drop_path_rate * (block_idx as f64) / ((total_blocks - 1) as f64)
                };
                blocks.push(ConvNeXtBlock::new(
                    dim,
                    dp_rate,
                    self.layer_scale_init_value,
                    device,
                ));
                block_idx += 1;
            }
            stages.push(blocks);
        }

        ConvNeXt {
            downsample_layers,
            stages,
            norm: convnext_layer_norm(self.dims[3], device),
        }
    }

    /// DINOv3 ConvNeXt-Tiny configuration (`depths = [3, 3, 9, 3]`, `dims = [96, 192, 384, 768]`).
    pub fn convnext_tiny() -> Self {
        Self::new([3, 3, 9, 3], [96, 192, 384, 768])
    }

    /// DINOv3 ConvNeXt-Small configuration (`depths = [3, 3, 27, 3]`, `dims = [96, 192, 384, 768]`).
    pub fn convnext_small() -> Self {
        Self::new([3, 3, 27, 3], [96, 192, 384, 768])
    }

    /// DINOv3 ConvNeXt-Base configuration (`depths = [3, 3, 27, 3]`, `dims = [128, 256, 512, 1024]`).
    pub fn convnext_base() -> Self {
        Self::new([3, 3, 27, 3], [128, 256, 512, 1024])
    }

    /// DINOv3 ConvNeXt-Large configuration (`depths = [3, 3, 27, 3]`, `dims = [192, 384, 768, 1536]`).
    pub fn convnext_large() -> Self {
        Self::new([3, 3, 27, 3], [192, 384, 768, 1536])
    }
}

/// DINOv3 ConvNeXt convolutional backbone.
#[derive(Module, Debug)]
pub struct ConvNeXt {
    /// Patch stem (`[0]`) and three inter-stage downsampling layers (`[1..4]`).
    pub downsample_layers: Vec<DownsampleLayer>,
    /// Four feature resolution stages, each containing a sequence of [`ConvNeXtBlock`]s.
    pub stages: Vec<Vec<ConvNeXtBlock>>,
    /// Final layer normalization (`eps = 1e-6`) applied to stage-3 pooled and spatial tokens.
    pub norm: LayerNorm,
}

impl ConvNeXt {
    fn forward_stage(&self, stage: usize, mut x: Tensor<4>) -> Tensor<4> {
        x = self.downsample_layers[stage].forward(x);
        for block in &self.stages[stage] {
            x = block.forward(x);
        }
        x
    }

    fn encode(&self, mut image: Tensor<4>) -> Tensor<4> {
        assert_eq!(
            self.downsample_layers.len(),
            self.stages.len(),
            "downsample_layers and stages must have the same length"
        );
        for stage in 0..self.downsample_layers.len() {
            image = self.forward_stage(stage, image);
        }
        image
    }

    fn extract_stage_layer(&self, x: Tensor<4>, apply_norm: bool) -> DinoIntermediateLayer {
        let [_, _, height, width] = x.dims();
        let patch_tokens: Tensor<3> = x.flatten::<3>(2, 3).swap_dims(1, 2);
        let cls_token: Tensor<2> = patch_tokens.clone().mean_dim(1).squeeze_dim(1);
        let (cls_token, patch_tokens) = if apply_norm {
            (
                self.norm.forward(cls_token),
                self.norm.forward(patch_tokens),
            )
        } else {
            (cls_token, patch_tokens)
        };
        DinoIntermediateLayer {
            patch_tokens,
            cls_token,
            storage_tokens: None,
            patch_grid: [height, width],
        }
    }

    /// Normalized tokens `[batch, 1 + height * width, embed_dim]` with the pooled CLS token at
    /// index `0` followed by row-major spatial tokens from the final stage.
    pub fn forward(&self, image: Tensor<4>) -> Tensor<3> {
        let x = self.encode(image);
        let patches: Tensor<3> = x.flatten::<3>(2, 3).swap_dims(1, 2);
        let cls = patches.clone().mean_dim(1);
        self.norm.forward(Tensor::cat(vec![cls, patches], 1))
    }

    /// Normalized global-average-pooled CLS image embedding `[batch, embed_dim]` returned by the
    /// upstream inference forward pass.
    pub fn forward_cls(&self, image: Tensor<4>) -> Tensor<2> {
        let x = self.encode(image);
        let cls: Tensor<2> = x.flatten::<3>(2, 3).mean_dim(2).squeeze_dim(2);
        self.norm.forward(cls)
    }

    /// Run the full backbone and return separated normalized CLS and spatial patch tokens,
    /// together with the unnormalized final-stage spatial tokens (`prenorm`) and spatial grid.
    pub fn forward_features(&self, image: Tensor<4>) -> DinoFeatures {
        let x = self.encode(image);
        let [_, _, height, width] = x.dims();
        let prenorm: Tensor<3> = x.flatten::<3>(2, 3).swap_dims(1, 2);
        let cls = prenorm.clone().mean_dim(1);
        let patch_count = height * width;
        let x_norm = self
            .norm
            .forward(Tensor::cat(vec![cls, prenorm.clone()], 1));
        let cls_token = x_norm.clone().select_dim(1, 0);
        let patch_tokens = x_norm.narrow(1, 1, patch_count);
        DinoFeatures {
            cls_token,
            storage_tokens: None,
            patch_tokens,
            prenorm,
            patch_grid: [height, width],
        }
    }

    /// Extract token representations from selected ConvNeXt stages (`0..4`) in shallow-to-deep
    /// order.
    ///
    /// Matches upstream DINOv3's `ConvNeXt.get_intermediate_layers`:
    /// - [`LayerSelection::Last`] returns the final `n` stages in ascending order.
    /// - [`LayerSelection::Indices`] returns the specified unique stage indices in ascending order.
    /// - When `norm` is `true`, [`Self::norm`] is applied only to the final stage (index `3`);
    ///   earlier stages (`0..3`) use identity normalization, matching upstream.
    /// - Features are returned on each stage's native spatial grid (matching upstream's default
    ///   `patch_size = None`, without bilinear resizing).
    ///
    /// # Panics
    ///
    /// Panics if `Last(n)` exceeds the number of stages, or if `Indices` contains an out-of-range
    /// or duplicate index.
    pub fn get_intermediate_layers(
        &self,
        image: Tensor<4>,
        selection: LayerSelection<'_>,
        norm: bool,
    ) -> Vec<DinoIntermediateLayer> {
        assert_eq!(
            self.downsample_layers.len(),
            self.stages.len(),
            "downsample_layers and stages must have the same length"
        );
        let num_stages = self.downsample_layers.len();
        let mut selected = vec![false; num_stages];
        let mut last_needed: Option<usize> = None;
        match selection {
            LayerSelection::Last(n) => {
                assert!(
                    n <= num_stages,
                    "requested last {n} stages from a model with {num_stages} stages"
                );
                if n > 0 {
                    selected[num_stages - n..num_stages].fill(true);
                    last_needed = Some(num_stages - 1);
                }
            }
            LayerSelection::Indices(indices) => {
                for &index in indices {
                    assert!(
                        index < num_stages,
                        "stage index {index} out of bounds for model with {num_stages} stages"
                    );
                    assert!(
                        !selected[index],
                        "duplicate stage index {index} in selection"
                    );
                    selected[index] = true;
                    last_needed = Some(last_needed.map_or(index, |max| max.max(index)));
                }
            }
        }
        let Some(last_needed) = last_needed else {
            return Vec::new();
        };

        let mut x = image;
        let mut layers = Vec::new();
        for (stage, &is_selected) in selected.iter().enumerate().take(last_needed + 1) {
            x = self.forward_stage(stage, x);
            let apply_norm = norm && stage == num_stages - 1;
            if stage == last_needed {
                layers.push(self.extract_stage_layer(x, apply_norm));
                break;
            }
            if is_selected {
                layers.push(self.extract_stage_layer(x.clone(), apply_norm));
            }
        }
        layers
    }
}

/// Initialize a DINOv3 ConvNeXt-Tiny backbone on `device`.
pub fn convnext_tiny(device: &Device) -> ConvNeXt {
    ConvNeXtConfig::convnext_tiny().init(device)
}

/// Initialize a DINOv3 ConvNeXt-Small backbone on `device`.
pub fn convnext_small(device: &Device) -> ConvNeXt {
    ConvNeXtConfig::convnext_small().init(device)
}

/// Initialize a DINOv3 ConvNeXt-Base backbone on `device`.
pub fn convnext_base(device: &Device) -> ConvNeXt {
    ConvNeXtConfig::convnext_base().init(device)
}

/// Initialize a DINOv3 ConvNeXt-Large backbone on `device`.
pub fn convnext_large(device: &Device) -> ConvNeXt {
    ConvNeXtConfig::convnext_large().init(device)
}
