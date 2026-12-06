use alloc::{vec, vec::Vec};
use core::f32::consts::TAU;

use burn::{
    config::Config,
    module::{Flag, Module, Param},
    nn::{
        Dropout, DropoutConfig, Gelu, Initializer, LayerNorm, LayerNormConfig, Linear,
        conv::{Conv2d, Conv2dConfig},
    },
    tensor::{Bool, DType, Device, Distribution, FloatDType, Tensor, activation, module},
};

/// Projects an input image `[batch, in_chans, height, width]` into a flat sequence of
/// patch embeddings `[batch, patch_height * patch_width, embed_dim]`.
#[derive(Module, Debug)]
pub struct PatchEmbed {
    /// Strided convolution implementing non-overlapping patch projection.
    pub proj: Conv2d,
}

impl PatchEmbed {
    /// Initialize a patch embedding projection on `device`.
    pub fn new(in_chans: usize, embed_dim: usize, patch_size: usize, device: &Device) -> Self {
        assert!(
            in_chans > 0 && patch_size > 0,
            "patch embedding requires positive input channels and patch size"
        );
        let proj = Conv2dConfig::new([in_chans, embed_dim], [patch_size, patch_size])
            .with_stride([patch_size, patch_size])
            .init(device);
        Self { proj }
    }

    /// Project `x` into `(tokens, patch_height, patch_width)` in row-major spatial order.
    pub fn forward(&self, x: Tensor<4>) -> (Tensor<3>, usize, usize) {
        let x = self.proj.forward(x);
        let [_, _, height, width] = x.dims();
        (x.flatten(2, -1).swap_dims(1, 2), height, width)
    }
}

/// 2D axial rotary positional embedding (RoPE) for vision transformer patch grids.
///
/// Periods are always kept in `f32` to preserve angular precision under mixed-precision training.
#[derive(Module, Debug)]
pub struct RopePositionEmbedding {
    /// Precomputed angular periods of shape `[head_dim / 4]` in `f32`.
    pub periods: Param<Tensor<1>>,
    /// Optional log-uniform coordinate rescaling factor applied during training.
    pub rescale_coords: Option<f32>,
    /// Training mode flag (cleared by [`Module::freeze`] / [`Module::valid`]).
    pub training: Param<Flag>,
}

impl RopePositionEmbedding {
    /// Initialize 2D RoPE frequencies for `embed_dim` and `num_heads` with angular `base`.
    pub fn new(embed_dim: usize, num_heads: usize, base: f32, device: &Device) -> Self {
        assert!(
            embed_dim > 0
                && num_heads > 0
                && embed_dim.is_multiple_of(num_heads)
                && (embed_dim / num_heads).is_multiple_of(4),
            "2D RoPE requires an embedding dimension divisible by four times the number of heads"
        );
        assert!(
            base.is_finite() && base > 0.0,
            "RoPE base must be finite and positive"
        );
        let d_head = embed_dim / num_heads;
        let exponents =
            Tensor::arange_step(0..d_head as i64, 4, device).cast(FloatDType::F32) / d_head as f32;
        let periods = Tensor::full([1], base, (device, DType::F32)).powf(exponents);
        Self {
            periods: Param::from_tensor(periods).set_require_grad(false),
            rescale_coords: None,
            training: Param::from_bool(true),
        }
    }

    fn training_rescale(&self) -> Option<f32> {
        self.rescale_coords
            .filter(|_| self.training.is_enabled() && self.periods.lazy_device().is_autodiff())
    }

    /// Compute `(sin, cos)` tables of shape `[height * width, head_dim]` in `f32`.
    ///
    /// # Panics
    ///
    /// Panics if `height == 0` or `width == 0`.
    pub fn forward(&self, height: usize, width: usize) -> (Tensor<2>, Tensor<2>) {
        assert!(
            height > 0 && width > 0,
            "RoPE grid dimensions must be positive"
        );
        let device = self.periods.lazy_device();
        let centers = |length: usize| {
            (Tensor::arange(0..length as i64, &device).cast(FloatDType::F32) + 0.5) / length as f32
        };
        let rows = centers(height)
            .unsqueeze_dim::<2>(1)
            .expand([height, width]);
        let cols = centers(width).unsqueeze_dim::<2>(0).expand([height, width]);
        let mut coords =
            Tensor::stack::<3>(vec![rows, cols], 2).reshape([height * width, 2]) * 2.0 - 1.0;
        if let Some(rescale) = self.training_rescale() {
            let u =
                Tensor::<1>::random([1], Distribution::Uniform(-1.0, 1.0), (&device, DType::F32));
            let scale = Tensor::<1>::full([1], rescale, (&device, DType::F32)).powf(u);
            coords = coords * scale.unsqueeze::<2>();
        }
        // Each half of the head contains the row frequencies followed by the column frequencies.
        let periods = self.periods.val().detach();
        let periods = if periods.dtype() != DType::F32 {
            periods.cast(FloatDType::F32)
        } else {
            periods
        };
        let angles = coords.unsqueeze_dim::<3>(2) * TAU / periods.unsqueeze::<3>();
        let angles = angles.flatten(1, 2);
        let sin = angles.clone().sin();
        let cos = angles.cos();
        (
            Tensor::cat(vec![sin.clone(), sin], 1),
            Tensor::cat(vec![cos.clone(), cos], 1),
        )
    }
}

// PyTorch initializes ViT linear weights with std=0.02 and truncation bounds of ±2 (100 std).
fn vit_linear(input: usize, output: usize, bias: bool, device: &Device) -> Linear {
    Linear {
        weight: Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        }
        .init([input, output], device),
        bias: bias.then(|| Initializer::Zeros.init([output], device)),
    }
}

/// Fused QKV linear projection whose key-bias slice is masked to zero, matching DINOv3.
#[derive(Module, Debug)]
pub struct LinearKMaskedBias {
    /// Underlying fused `[dim -> 3 * dim]` projection.
    pub linear: Linear,
    /// Optional non-trainable `[3 * dim]` mask (`1` for Q/V, `0` for K).
    pub bias_mask: Option<Param<Tensor<1>>>,
}

impl LinearKMaskedBias {
    /// Project `input` of shape `[batch, seq, dim]` into fused QKV `[batch, seq, 3 * dim]`.
    pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let input_dtype = input.dtype();
        let bias = self.linear.bias.as_ref().map(|b| {
            let bias = b.val();
            let target_dtype = if bias.dtype().is_float() {
                FloatDType::from(bias.dtype())
            } else {
                FloatDType::from(input_dtype)
            };
            match &self.bias_mask {
                Some(mask) => {
                    let mask = mask.val().detach();
                    let mask = if mask.dtype() != DType::from(target_dtype) {
                        mask.cast(target_dtype)
                    } else {
                        mask
                    };
                    mask * bias
                }
                None => bias,
            }
        });
        module::linear(input, self.linear.weight.val(), bias)
    }
}

/// Per-channel learnable residual scaling (`gamma * x`).
#[derive(Module, Debug)]
pub struct LayerScale {
    /// Learnable channel multipliers of shape `[dim]`.
    pub gamma: Param<Tensor<1>>,
}

impl LayerScale {
    /// Initialize a [`LayerScale`] filled with `init_values`.
    pub fn new(dim: usize, init_values: f32, device: &Device) -> Self {
        let gamma = Initializer::Constant {
            value: init_values.into(),
        }
        .init([dim], device);
        Self { gamma }
    }

    /// Scale `x` channel-wise by [`Self::gamma`].
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        x * self.gamma.val().unsqueeze::<3>()
    }
}

/// Configuration for [`Attention`].
#[derive(Config, Debug)]
pub struct AttentionConfig {
    /// Model embedding dimension.
    pub dim: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Whether the QKV projection includes a bias (with the K slice masked to zero).
    #[config(default = true)]
    pub qkv_bias: bool,
    /// Dropout probability applied after the output projection.
    #[config(default = 0.0)]
    pub proj_drop: f64,
}

/// Multi-head self-attention with K-bias-masked QKV projection and optional 2D RoPE.
#[derive(Module, Debug)]
pub struct Attention {
    /// Fused QKV linear projection with masked key bias.
    pub qkv: LinearKMaskedBias,
    /// Output projection `[dim -> dim]`.
    pub proj: Linear,
    /// Dropout applied after [`Self::proj`].
    pub drop_out: Dropout,
    /// Number of attention heads.
    pub num_heads: usize,
}

impl AttentionConfig {
    /// Initialize an [`Attention`] module on `device`.
    pub fn init(&self, device: &Device) -> Attention {
        assert!(
            self.num_heads > 0 && self.dim > 0 && self.dim.is_multiple_of(self.num_heads),
            "attention requires an embedding dimension divisible by the number of heads"
        );
        let dim = self.dim;
        Attention {
            qkv: LinearKMaskedBias {
                linear: vit_linear(dim, dim * 3, self.qkv_bias, device),
                bias_mask: self.qkv_bias.then(|| {
                    let ones = Tensor::ones([dim], device);
                    let mask = Tensor::cat(vec![ones.clone(), ones.zeros_like(), ones], 0);
                    Param::from_tensor(mask).set_require_grad(false)
                }),
            },
            proj: vit_linear(dim, dim, true, device),
            drop_out: DropoutConfig::new(self.proj_drop).init(),
            num_heads: self.num_heads,
        }
    }
}

impl Attention {
    /// Apply multi-head self-attention to `x` (`[batch, seq, dim]`) with optional 2D RoPE
    /// `(sin, cos)` tables applied to trailing patch tokens.
    pub fn forward(&self, x: Tensor<3>, rope: Option<&(Tensor<2>, Tensor<2>)>) -> Tensor<3> {
        let [batch_size, seq_len, dim] = x.dims();
        let qkv = self
            .qkv
            .forward(x)
            .reshape([batch_size, seq_len, 3, self.num_heads, dim / self.num_heads]);
        let [mut q, mut k, v] =
            [0, 1, 2].map(|i| qkv.clone().select_dim::<4>(2, i).swap_dims(1, 2));
        if let Some((sin, cos)) = rope {
            q = Self::apply_rope(q, sin, cos);
            k = Self::apply_rope(k, sin, cos);
        }
        let out = module::attention(q, k, v, None, None, Default::default());
        let out = out.swap_dims(1, 2).reshape([batch_size, seq_len, dim]);
        self.drop_out.forward(self.proj.forward(out))
    }

    fn apply_rope(x: Tensor<4>, sin: &Tensor<2>, cos: &Tensor<2>) -> Tensor<4> {
        let [_, _, seq, head_dim] = x.dims();
        let [patches, _] = sin.dims();
        let prefix = seq
            .checked_sub(patches)
            .expect("RoPE grid exceeds sequence length");
        let dtype = FloatDType::from(x.dtype());
        let tokens = x
            .clone()
            .narrow(2, prefix, patches)
            .cast(FloatDType::from(sin.dtype()));
        let half = head_dim / 2;
        let rotated = Tensor::cat(
            vec![
                -tokens.clone().narrow(3, half, half),
                tokens.clone().narrow(3, 0, half),
            ],
            3,
        );
        let tokens = (tokens * cos.clone().unsqueeze::<4>()
            + rotated * sin.clone().unsqueeze::<4>())
        .cast(dtype);
        if prefix == 0 {
            tokens
        } else {
            Tensor::cat(vec![x.narrow(2, 0, prefix), tokens], 2)
        }
    }
}

/// Two-layer GELU feed-forward network.
#[derive(Module, Debug)]
pub struct Mlp {
    /// Expansion projection `[in_features -> hidden_features]`.
    pub fc1: Linear,
    /// GELU nonlinearity.
    pub act: Gelu,
    /// Output projection `[hidden_features -> in_features]`.
    pub fc2: Linear,
}

impl Mlp {
    /// Initialize a GELU MLP on `device`.
    pub fn new(in_features: usize, hidden_features: usize, device: &Device) -> Self {
        Self {
            fc1: vit_linear(in_features, hidden_features, true, device),
            act: Gelu::new(),
            fc2: vit_linear(hidden_features, in_features, true, device),
        }
    }

    /// Apply the feed-forward network to `x`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.fc2.forward(self.act.forward(self.fc1.forward(x)))
    }
}

/// SwiGLU gated feed-forward network used by DINOv3 `+` and `7B` variants.
#[derive(Module, Debug)]
pub struct SwiGlu {
    /// Gate projection `[dim -> width]`.
    pub w1: Linear,
    /// Value projection `[dim -> width]`.
    pub w2: Linear,
    /// Output projection `[width -> dim]`.
    pub w3: Linear,
}

impl SwiGlu {
    /// Apply `w3(silu(w1(x)) * w2(x))`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let hidden = activation::silu(self.w1.forward(x.clone())) * self.w2.forward(x);
        self.w3.forward(hidden)
    }
}

/// Feed-forward layer variant for transformer blocks.
#[derive(Config, Debug, Copy)]
pub enum FfnConfig {
    /// Standard two-layer GELU MLP.
    Mlp,
    /// SwiGLU FFN with hidden width `((dim * ffn_ratio) * 2 / 3)` rounded up to `align_to`.
    SwiGlu { align_to: usize },
}

/// Runtime feed-forward block implementing either [`Mlp`] or [`SwiGlu`].
#[derive(Module, Debug)]
pub enum FeedForward {
    /// Standard two-layer GELU MLP.
    Mlp(Mlp),
    /// SwiGLU gated feed-forward network.
    SwiGlu(SwiGlu),
}

impl FfnConfig {
    fn init(self, dim: usize, hidden: usize, device: &Device) -> FeedForward {
        let hidden = if hidden == 0 { dim } else { hidden };
        match self {
            Self::Mlp => FeedForward::Mlp(Mlp::new(dim, hidden, device)),
            Self::SwiGlu { align_to } => {
                assert!(align_to > 0, "SwiGLU alignment must be positive");
                let width = (hidden * 2 / 3).next_multiple_of(align_to);
                FeedForward::SwiGlu(SwiGlu {
                    w1: vit_linear(dim, width, true, device),
                    w2: vit_linear(dim, width, true, device),
                    w3: vit_linear(width, dim, true, device),
                })
            }
        }
    }
}

impl FeedForward {
    /// Apply the configured feed-forward network to `x`.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        match self {
            Self::Mlp(mlp) => mlp.forward(x),
            Self::SwiGlu(swiglu) => swiglu.forward(x),
        }
    }
}

/// Configuration for a single DINOv3 transformer [`Block`].
#[derive(Config, Debug)]
pub struct BlockConfig {
    /// Embedding dimension.
    pub dim: usize,
    /// Number of attention heads.
    pub num_heads: usize,
    /// Feed-forward hidden dimension ratio relative to `dim`.
    pub ffn_ratio: f64,
    /// Feed-forward block architecture.
    #[config(default = "FfnConfig::Mlp")]
    pub ffn_layer: FfnConfig,
    /// Whether the QKV projection includes a bias (with K slice masked to zero).
    #[config(default = true)]
    pub qkv_bias: bool,
    /// Dropout probability applied after the attention output projection.
    #[config(default = 0.0)]
    pub proj_drop: f64,
}

/// Pre-norm transformer block with LayerScale residuals.
#[derive(Module, Debug)]
pub struct Block {
    /// Pre-attention layer normalization.
    pub norm1: LayerNorm,
    /// Multi-head self-attention.
    pub attn: Attention,
    /// Residual scaling after attention.
    pub ls1: LayerScale,
    /// Pre-FFN layer normalization.
    pub norm2: LayerNorm,
    /// Feed-forward network.
    pub mlp: FeedForward,
    /// Residual scaling after the feed-forward network.
    pub ls2: LayerScale,
}

impl BlockConfig {
    /// Initialize a transformer [`Block`] on `device`.
    pub fn init(&self, device: &Device) -> Block {
        let hidden = (self.dim as f64 * self.ffn_ratio) as usize;
        Block {
            norm1: LayerNormConfig::new(self.dim).init(device),
            attn: AttentionConfig::new(self.dim, self.num_heads)
                .with_qkv_bias(self.qkv_bias)
                .with_proj_drop(self.proj_drop)
                .init(device),
            ls1: LayerScale::new(self.dim, 1e-5, device),
            norm2: LayerNormConfig::new(self.dim).init(device),
            mlp: self.ffn_layer.init(self.dim, hidden, device),
            ls2: LayerScale::new(self.dim, 1e-5, device),
        }
    }
}

impl Block {
    /// Run the transformer block on `x` (`[batch, seq, dim]`) with optional 2D RoPE tables.
    pub fn forward(&self, x: Tensor<3>, rope: Option<&(Tensor<2>, Tensor<2>)>) -> Tensor<3> {
        let attn = self.attn.forward(self.norm1.forward(x.clone()), rope);
        let x = x + self.ls1.forward(attn);
        let ffn = self.mlp.forward(self.norm2.forward(x.clone()));
        x + self.ls2.forward(ffn)
    }
}

/// Configuration for [`DinoVisionTransformer`].
///
/// Use [`Self::new`] for custom architectures or one of the preset constructors such as
/// [`Self::vit_small`], [`Self::vit_base`], [`Self::vit_large`], [`Self::vit_large_sat`], or
/// [`Self::vit_7b`], then customize optional knobs with `.with_*` before calling [`Self::init`].
#[derive(Config, Debug)]
pub struct DinoVisionTransformerConfig {
    /// Square patch edge length in pixels.
    pub patch_size: usize,
    /// Embedding dimension across the transformer.
    pub embed_dim: usize,
    /// Number of register / storage tokens prepended after the CLS token.
    pub num_storage_tokens: usize,
    /// Number of transformer blocks.
    pub depth: usize,
    /// Number of self-attention heads per block.
    pub num_heads: usize,
    /// Feed-forward hidden width multiplier relative to `embed_dim`.
    pub ffn_ratio: f64,
    /// Number of input image channels.
    #[config(default = 3)]
    pub in_chans: usize,
    /// Feed-forward block architecture (`Mlp` or `SwiGlu`).
    #[config(default = "FfnConfig::Mlp")]
    pub ffn_layer: FfnConfig,
    /// Whether the QKV projection includes a bias (with K slice masked to zero).
    #[config(default = true)]
    pub qkv_bias: bool,
    /// Dropout probability applied after each attention output projection.
    #[config(default = 0.0)]
    pub proj_drop: f64,
    /// Angular base used to compute 2D RoPE frequencies.
    #[config(default = 100.0)]
    pub rope_base: f32,
    /// Use a separate [`DinoVisionTransformer::cls_norm`] for CLS and storage tokens instead of
    /// sharing [`DinoVisionTransformer::norm`] with patch tokens.
    #[config(default = false)]
    pub untie_cls_and_patch_norms: bool,
    /// Enable [`DinoVisionTransformer::local_cls_norm`] for local training crops (used by `7B` and
    /// `SAT493M` ViT-L checkpoints).
    #[config(default = false)]
    pub untie_global_and_local_cls_norm: bool,
    /// Optional training-time RoPE coordinate rescaling factor (`>= 1.0`). Defaults to `None`
    /// (deterministic coordinates).
    pub rope_rescale_coords: Option<f32>,
    /// Initializer for `cls_token` and `storage_tokens`.
    #[config(default = "Initializer::Normal { mean: 0.0, std: 0.02 }")]
    pub initializer: Initializer,
}

/// Structured output from [`DinoVisionTransformer::forward_features`] and
/// [`ConvNeXt::forward_features`](crate::convnext::ConvNeXt::forward_features).
#[derive(Debug, Clone)]
pub struct DinoFeatures {
    /// Normalized class token with shape `[batch, embed_dim]`.
    pub cls_token: Tensor<2>,
    /// Normalized storage (register) tokens with shape `[batch, num_storage_tokens, embed_dim]`,
    /// or `None` when the backbone has no storage tokens (including [`ConvNeXt`](crate::convnext::ConvNeXt)).
    pub storage_tokens: Option<Tensor<3>>,
    /// Normalized patch tokens in row-major order with shape
    /// `[batch, patch_height * patch_width, embed_dim]`.
    pub patch_tokens: Tensor<3>,
    /// Unnormalized final-layer token sequence.
    ///
    /// - For [`DinoVisionTransformer`], shape is
    ///   `[batch, 1 + num_storage_tokens + patch_height * patch_width, embed_dim]` (including the
    ///   CLS and storage prefix tokens).
    /// - For [`ConvNeXt`](crate::convnext::ConvNeXt), shape is
    ///   `[batch, patch_height * patch_width, embed_dim]` (spatial patch tokens only, with no CLS
    ///   prefix, matching upstream `convnext.py`).
    pub prenorm: Tensor<3>,
    /// Spatial patch grid dimensions `[patch_height, patch_width]`.
    pub patch_grid: [usize; 2],
}

impl DinoFeatures {
    /// Reshape [`Self::patch_tokens`] from `[batch, patch_height * patch_width, embed_dim]` into
    /// `[batch, embed_dim, patch_height, patch_width]`.
    pub fn patch_tokens_2d(&self) -> Tensor<4> {
        patch_tokens_to_2d(self.patch_tokens.clone(), self.patch_grid)
    }
}

/// Layer or stage selection strategy for [`DinoVisionTransformer::get_intermediate_layers`] and
/// [`ConvNeXt::get_intermediate_layers`](crate::convnext::ConvNeXt::get_intermediate_layers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerSelection<'a> {
    /// Return the final `n` transformer blocks (ViT) or stages (ConvNeXt) in shallow-to-deep order.
    Last(usize),
    /// Return the specified unique 0-based transformer block (ViT) or stage (ConvNeXt) indices in
    /// shallow-to-deep order.
    Indices(&'a [usize]),
}

/// Token outputs captured from a single transformer block or ConvNeXt stage by
/// [`DinoVisionTransformer::get_intermediate_layers`] or
/// [`ConvNeXt::get_intermediate_layers`](crate::convnext::ConvNeXt::get_intermediate_layers).
#[derive(Debug, Clone)]
pub struct DinoIntermediateLayer {
    /// Patch tokens in row-major order with shape `[batch, patch_height * patch_width, embed_dim]`.
    pub patch_tokens: Tensor<3>,
    /// Class token with shape `[batch, embed_dim]` (global-average-pooled spatial features for
    /// [`ConvNeXt`](crate::convnext::ConvNeXt)).
    pub cls_token: Tensor<2>,
    /// Storage (register) tokens with shape `[batch, num_storage_tokens, embed_dim]`,
    /// or `None` when the backbone has no storage tokens (including [`ConvNeXt`](crate::convnext::ConvNeXt)).
    pub storage_tokens: Option<Tensor<3>>,
    /// Spatial patch grid dimensions `[patch_height, patch_width]`.
    pub patch_grid: [usize; 2],
}

impl DinoIntermediateLayer {
    /// Reshape [`Self::patch_tokens`] from `[batch, patch_height * patch_width, embed_dim]` into
    /// `[batch, embed_dim, patch_height, patch_width]`.
    pub fn patch_tokens_2d(&self) -> Tensor<4> {
        patch_tokens_to_2d(self.patch_tokens.clone(), self.patch_grid)
    }
}

fn patch_tokens_to_2d(patch_tokens: Tensor<3>, patch_grid: [usize; 2]) -> Tensor<4> {
    let [batch, _, dim] = patch_tokens.dims();
    let [height, width] = patch_grid;
    patch_tokens
        .reshape([batch, height, width, dim])
        .permute([0, 3, 1, 2])
}

/// DINOv3 Vision Transformer backbone.
#[derive(Module, Debug)]
pub struct DinoVisionTransformer {
    /// Image-to-patch convolution projection.
    pub patch_embed: PatchEmbed,
    /// Learnable class token of shape `[1, 1, embed_dim]`.
    pub cls_token: Param<Tensor<3>>,
    /// Optional learnable register / storage tokens of shape `[1, num_storage_tokens, embed_dim]`.
    pub storage_tokens: Option<Param<Tensor<3>>>,
    /// 2D rotary positional embedding generator.
    pub rope_embed: RopePositionEmbedding,
    /// Sequence of transformer blocks.
    pub blocks: Vec<Block>,
    /// Final layer normalization applied to patch tokens (and prefix tokens unless untied).
    pub norm: LayerNorm,
    /// Optional separate normalization for CLS and storage tokens when
    /// `untie_cls_and_patch_norms` is enabled.
    pub cls_norm: Option<LayerNorm>,
    /// Optional separate prefix normalization applied by [`Self::forward_local`] during training.
    pub local_cls_norm: Option<LayerNorm>,
    /// Training mode flag (cleared by [`Module::freeze`] / [`Module::valid`]).
    pub training: Param<Flag>,
    /// Learnable replacement embedding of shape `[1, embed_dim]` for masked patches.
    pub mask_token: Param<Tensor<2>>,
}

impl DinoVisionTransformerConfig {
    /// Initialize a [`DinoVisionTransformer`] on `device`.
    pub fn init(&self, device: &Device) -> DinoVisionTransformer {
        let dim = self.embed_dim;
        let mut rope_embed = RopePositionEmbedding::new(dim, self.num_heads, self.rope_base, device);
        if let Some(rescale) = self.rope_rescale_coords {
            assert!(
                rescale.is_finite() && rescale >= 1.0,
                "RoPE coordinate rescaling must be at least one"
            );
            rope_embed.rescale_coords = (rescale > 1.0).then_some(rescale);
        }
        let block = BlockConfig::new(dim, self.num_heads, self.ffn_ratio)
            .with_ffn_layer(self.ffn_layer)
            .with_qkv_bias(self.qkv_bias)
            .with_proj_drop(self.proj_drop);
        let blocks = (0..self.depth).map(|_| block.init(device)).collect();
        DinoVisionTransformer {
            patch_embed: PatchEmbed::new(self.in_chans, dim, self.patch_size, device),
            cls_token: self.initializer.init([1, 1, dim], device),
            storage_tokens: (self.num_storage_tokens > 0)
                .then(|| self.initializer.init([1, self.num_storage_tokens, dim], device)),
            rope_embed,
            blocks,
            norm: LayerNormConfig::new(dim).init(device),
            cls_norm: self
                .untie_cls_and_patch_norms
                .then(|| LayerNormConfig::new(dim).init(device)),
            local_cls_norm: self
                .untie_global_and_local_cls_norm
                .then(|| LayerNormConfig::new(dim).init(device)),
            training: Param::from_bool(true),
            mask_token: Initializer::Zeros.init([1, dim], device),
        }
    }

    /// DINOv3 ViT-S configuration (`embed_dim = 384`, `depth = 12`, `num_heads = 6`).
    pub fn vit_small(patch_size: usize) -> Self {
        Self::new(patch_size, 384, 4, 12, 6, 4.0)
    }

    /// DINOv3 ViT-S+ configuration with SwiGLU FFN (`embed_dim = 384`, `depth = 12`, `num_heads = 6`).
    pub fn vit_small_plus(patch_size: usize) -> Self {
        Self::new(patch_size, 384, 4, 12, 6, 6.0)
            .with_ffn_layer(FfnConfig::SwiGlu { align_to: 8 })
    }

    /// DINOv3 ViT-B configuration (`embed_dim = 768`, `depth = 12`, `num_heads = 12`).
    pub fn vit_base(patch_size: usize) -> Self {
        Self::new(patch_size, 768, 4, 12, 12, 4.0)
    }

    /// DINOv3 ViT-L configuration for LVD-1689M checkpoints (`embed_dim = 1024`, `depth = 24`, `num_heads = 16`).
    pub fn vit_large(patch_size: usize) -> Self {
        Self::new(patch_size, 1024, 4, 24, 16, 4.0)
    }

    /// DINOv3 ViT-L configuration for SAT-493M satellite checkpoints (enables `local_cls_norm`).
    pub fn vit_large_sat(patch_size: usize) -> Self {
        Self::vit_large(patch_size).with_untie_global_and_local_cls_norm(true)
    }

    /// DINOv3 ViT-L+ configuration with SwiGLU FFN (`embed_dim = 1024`, `depth = 24`, `num_heads = 16`).
    pub fn vit_large_plus(patch_size: usize) -> Self {
        Self::new(patch_size, 1024, 4, 24, 16, 6.0)
            .with_ffn_layer(FfnConfig::SwiGlu { align_to: 8 })
    }

    /// DINOv3 ViT-SO400M configuration (`embed_dim = 1152`, `depth = 27`, `num_heads = 18`).
    pub fn vit_so400m(patch_size: usize) -> Self {
        Self::new(patch_size, 1152, 4, 27, 18, 3.777777778)
    }

    /// DINOv3 ViT-H/2 configuration (`embed_dim = 1280`, `depth = 32`, `num_heads = 20`).
    pub fn vit_huge2(patch_size: usize) -> Self {
        Self::new(patch_size, 1280, 4, 32, 20, 4.0)
    }

    /// DINOv3 ViT-H+ configuration with SwiGLU FFN (`embed_dim = 1280`, `depth = 32`, `num_heads = 20`).
    pub fn vit_huge_plus(patch_size: usize) -> Self {
        Self::new(patch_size, 1280, 4, 32, 20, 6.0)
            .with_ffn_layer(FfnConfig::SwiGlu { align_to: 8 })
    }

    /// DINOv3 ViT-g/2 configuration (`embed_dim = 1536`, `depth = 40`, `num_heads = 24`).
    pub fn vit_giant2(patch_size: usize) -> Self {
        Self::new(patch_size, 1536, 4, 40, 24, 4.0)
    }

    /// DINOv3 ViT-7B configuration (`embed_dim = 4096`, `depth = 40`, `num_heads = 32`, SwiGLU-64,
    /// no QKV bias, untied local CLS norm).
    pub fn vit_7b(patch_size: usize) -> Self {
        Self::new(patch_size, 4096, 4, 40, 32, 3.0)
            .with_ffn_layer(FfnConfig::SwiGlu { align_to: 64 })
            .with_qkv_bias(false)
            .with_untie_global_and_local_cls_norm(true)
    }
}

impl DinoVisionTransformer {
    fn num_storage_tokens(&self) -> usize {
        self.storage_tokens.as_ref().map_or(0, |s| s.lazy_shape()[1])
    }

    fn prepare_tokens(
        &self,
        image: Tensor<4>,
        masks: Option<&Tensor<2, Bool>>,
    ) -> (Tensor<3>, usize, usize) {
        let (mut patches, height, width) = self.patch_embed.forward(image);
        let [batch, seq, dim] = patches.dims();
        let mut cls = self.cls_token.val();
        if let Some(masks) = masks {
            let masks = masks.clone().expand([batch, seq]).unsqueeze_dim(2);
            let replacement = self
                .mask_token
                .val()
                .dequantize()
                .cast(FloatDType::from(patches.dtype()));
            patches = patches.mask_where(masks, replacement.unsqueeze());
        } else {
            // Keep the mask parameter in the training graph for unmasked batches, as in DINOv3.
            cls = cls + self.mask_token.val().unsqueeze::<3>() * 0.0;
        }
        let mut tokens = vec![cls.expand([batch, 1, dim])];
        if let Some(storage) = &self.storage_tokens
            && storage.lazy_shape()[1] > 0
        {
            tokens.push(storage.val().expand([batch as i64, -1, -1]));
        }
        tokens.push(patches);
        (Tensor::cat(tokens, 1), height, width)
    }

    fn encode(
        &self,
        image: Tensor<4>,
        masks: Option<&Tensor<2, Bool>>,
    ) -> (Tensor<3>, [usize; 2]) {
        let (mut x, height, width) = self.prepare_tokens(image, masks);
        let shared_rope = self
            .rope_embed
            .training_rescale()
            .is_none()
            .then(|| self.rope_embed.forward(height, width));
        for block in &self.blocks {
            let rope = shared_rope
                .clone()
                .unwrap_or_else(|| self.rope_embed.forward(height, width));
            x = block.forward(x, Some(&rope));
        }
        (x, [height, width])
    }

    fn normalize_tokens(&self, x: Tensor<3>, local: bool) -> Tensor<3> {
        let prefix_norm = if local && self.training.is_enabled() && x.device().is_autodiff() {
            self.local_cls_norm.as_ref().or(self.cls_norm.as_ref())
        } else {
            self.cls_norm.as_ref()
        };
        if let Some(prefix_norm) = prefix_norm {
            let prefix = 1 + self.num_storage_tokens();
            let patches = x.dims()[1] - prefix;
            Tensor::cat(
                vec![
                    prefix_norm.forward(x.clone().narrow(1, 0, prefix)),
                    self.norm.forward(x.narrow(1, prefix, patches)),
                ],
                1,
            )
        } else {
            self.norm.forward(x)
        }
    }

    fn split_tokens(&self, x: Tensor<3>, norm: bool) -> (Tensor<2>, Option<Tensor<3>>, Tensor<3>) {
        let num_storage = self.num_storage_tokens();
        let prefix = 1 + num_storage;
        let patches = x.dims()[1] - prefix;
        if norm && let Some(cls_norm) = &self.cls_norm {
            let prefix_tokens = cls_norm.forward(x.clone().narrow(1, 0, prefix));
            let cls_token = prefix_tokens.clone().select_dim(1, 0);
            let storage_tokens = (num_storage > 0).then(|| prefix_tokens.narrow(1, 1, num_storage));
            let patch_tokens = self.norm.forward(x.narrow(1, prefix, patches));
            return (cls_token, storage_tokens, patch_tokens);
        }
        let x = if norm { self.norm.forward(x) } else { x };
        let cls_token = x.clone().select_dim(1, 0);
        let storage_tokens = (num_storage > 0).then(|| x.clone().narrow(1, 1, num_storage));
        let patch_tokens = x.narrow(1, prefix, patches);
        (cls_token, storage_tokens, patch_tokens)
    }

    /// Normalized tokens in CLS, storage, then row-major patch order.
    ///
    /// When [`Self::cls_norm`] is configured, it is applied to CLS and storage tokens while
    /// [`Self::norm`] is applied to patch tokens.
    pub fn forward(&self, image: Tensor<4>, masks: Option<&Tensor<2, Bool>>) -> Tensor<3> {
        let (x, _) = self.encode(image, masks);
        self.normalize_tokens(x, false)
    }

    /// The normalized CLS image embedding returned by the upstream inference forward pass.
    pub fn forward_cls(&self, image: Tensor<4>, masks: Option<&Tensor<2, Bool>>) -> Tensor<2> {
        let (x, _) = self.encode(image, masks);
        let cls = x.select_dim(1, 0);
        match &self.cls_norm {
            Some(cls_norm) => cls_norm.forward(cls),
            None => self.norm.forward(cls),
        }
    }

    /// Normalized tokens for a local training crop, using [`Self::local_cls_norm`] on prefix
    /// tokens while training on an autodiff device and falling back to [`Self::cls_norm`] /
    /// [`Self::norm`] otherwise.
    pub fn forward_local(&self, image: Tensor<4>, masks: Option<&Tensor<2, Bool>>) -> Tensor<3> {
        let (x, _) = self.encode(image, masks);
        self.normalize_tokens(x, true)
    }

    /// Run the full backbone and return separated normalized CLS, storage, and patch tokens,
    /// together with the unnormalized final-block sequence and spatial patch grid.
    pub fn forward_features(
        &self,
        image: Tensor<4>,
        masks: Option<&Tensor<2, Bool>>,
    ) -> DinoFeatures {
        let (prenorm, patch_grid) = self.encode(image, masks);
        let (cls_token, storage_tokens, patch_tokens) = self.split_tokens(prenorm.clone(), true);
        DinoFeatures {
            cls_token,
            storage_tokens,
            patch_tokens,
            prenorm,
            patch_grid,
        }
    }

    /// Extract token representations from selected transformer blocks in shallow-to-deep order.
    ///
    /// Matches upstream DINOv3's `get_intermediate_layers`:
    /// - [`LayerSelection::Last`] returns the final `n` blocks in ascending order.
    /// - [`LayerSelection::Indices`] returns the specified unique block indices in ascending order.
    /// - When `norm` is `true`, [`Self::cls_norm`] (if configured) normalizes the CLS and storage
    ///   tokens while [`Self::norm`] normalizes the patch tokens.
    ///
    /// # Panics
    ///
    /// Panics if `Last(n)` exceeds the number of blocks, or if `Indices` contains an out-of-range
    /// or duplicate index.
    pub fn get_intermediate_layers(
        &self,
        image: Tensor<4>,
        selection: LayerSelection<'_>,
        norm: bool,
    ) -> Vec<DinoIntermediateLayer> {
        let depth = self.blocks.len();
        let mut selected = vec![false; depth];
        let mut last_needed: Option<usize> = None;
        match selection {
            LayerSelection::Last(n) => {
                assert!(
                    n <= depth,
                    "requested last {n} layers from a model with {depth} blocks"
                );
                if n > 0 {
                    selected[depth - n..depth].fill(true);
                    last_needed = Some(depth - 1);
                }
            }
            LayerSelection::Indices(indices) => {
                for &index in indices {
                    assert!(
                        index < depth,
                        "layer index {index} out of bounds for model with {depth} blocks"
                    );
                    assert!(
                        !selected[index],
                        "duplicate layer index {index} in selection"
                    );
                    selected[index] = true;
                    last_needed = Some(last_needed.map_or(index, |max| max.max(index)));
                }
            }
        }
        let Some(last_needed) = last_needed else {
            return Vec::new();
        };

        let (mut x, height, width) = self.prepare_tokens(image, None);
        let patch_grid = [height, width];
        let shared_rope = self
            .rope_embed
            .training_rescale()
            .is_none()
            .then(|| self.rope_embed.forward(height, width));
        let mut layers = Vec::new();
        for (index, block) in self.blocks[..=last_needed].iter().enumerate() {
            let rope = shared_rope
                .clone()
                .unwrap_or_else(|| self.rope_embed.forward(height, width));
            x = block.forward(x, Some(&rope));
            if index == last_needed {
                let (cls_token, storage_tokens, patch_tokens) = self.split_tokens(x, norm);
                layers.push(DinoIntermediateLayer {
                    patch_tokens,
                    cls_token,
                    storage_tokens,
                    patch_grid,
                });
                break;
            }
            if selected[index] {
                let (cls_token, storage_tokens, patch_tokens) = self.split_tokens(x.clone(), norm);
                layers.push(DinoIntermediateLayer {
                    patch_tokens,
                    cls_token,
                    storage_tokens,
                    patch_grid,
                });
            }
        }
        layers
    }
}

/// Initialize a DINOv3 ViT-S backbone on `device`.
pub fn vit_small(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_small(patch_size).init(device)
}

/// Initialize a DINOv3 ViT-S+ backbone on `device`.
pub fn vit_small_plus(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_small_plus(patch_size).init(device)
}

/// Initialize a DINOv3 ViT-B backbone on `device`.
pub fn vit_base(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_base(patch_size).init(device)
}

/// Initialize a DINOv3 ViT-L backbone (LVD-1689M architecture) on `device`.
pub fn vit_large(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_large(patch_size).init(device)
}

/// Initialize a DINOv3 ViT-L backbone (SAT-493M architecture with `local_cls_norm`) on `device`.
pub fn vit_large_sat(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_large_sat(patch_size).init(device)
}

/// Initialize a DINOv3 ViT-L+ backbone on `device`.
pub fn vit_large_plus(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_large_plus(patch_size).init(device)
}

/// Initialize a DINOv3 ViT-SO400M backbone on `device`.
pub fn vit_so400m(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_so400m(patch_size).init(device)
}

/// Initialize a DINOv3 ViT-H/2 backbone on `device`.
pub fn vit_huge2(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_huge2(patch_size).init(device)
}

/// Initialize a DINOv3 ViT-H+ backbone on `device`.
pub fn vit_huge_plus(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_huge_plus(patch_size).init(device)
}

/// Initialize a DINOv3 ViT-g/2 backbone on `device`.
pub fn vit_giant2(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_giant2(patch_size).init(device)
}

/// Initialize a DINOv3 ViT-7B backbone on `device`.
pub fn vit_7b(patch_size: usize, device: &Device) -> DinoVisionTransformer {
    DinoVisionTransformerConfig::vit_7b(patch_size).init(device)
}
