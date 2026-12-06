//! Burn 0.22 LoRA reparameterizations and parameter-group presets for DINOv3.
//!
//! Use Burn's native [`Module::apply_lora`] /
//! [`Module::apply_qlora`] with [`attention_weights`],
//! [`mlp_weights`], [`all_linear_weights`], or [`convnext_pwconv_weights`] for standard per-matrix
//! LoRA, or use [`QkvLora`] via
//! [`Module::apply_reparameterization`] to adapt
//! only the query (`Q`) and value (`V`) slices of fused attention QKV projections while keeping
//! the key (`K`) slice frozen.

use alloc::vec;

use burn::{
    module::{Module, Param, ParamGroup, Reparameterization, Reparameterizer},
    tensor::{Distribution, FloatDType, Tensor},
};

/// A Q/V-only LoRA adapter attached to a fused attention QKV projection weight (`[d_in, 3 * dim]`).
///
/// Separate low-rank factor pairs `(a_q, b_q)` and `(a_v, b_v)` adapt the query and value output
/// slices while the key slice receives a zero delta. When attached to a frozen base weight
/// [`Param`], [`Param::val`] materializes `base + delta`, where `delta` concatenates `[Q, 0, V]`
/// along the output feature dimension.
#[derive(Debug, Module)]
pub struct QkvLoraAdapter {
    /// Query down-projection factor with shape `[d_in, rank]` (trainable).
    pub a_q: Param<Tensor<2>>,
    /// Query up-projection factor with shape `[rank, dim]` (trainable).
    pub b_q: Param<Tensor<2>>,
    /// Value down-projection factor with shape `[d_in, rank]` (trainable).
    pub a_v: Param<Tensor<2>>,
    /// Value up-projection factor with shape `[rank, dim]` (trainable).
    pub b_v: Param<Tensor<2>>,
    /// Scaling factor applied to each low-rank product, typically `alpha / rank`.
    ///
    /// Burn records and stores skip scalar fields, so loading saved adapter factors into a newly
    /// initialized [`QkvLoraAdapter`] uses the destination adapter's `scale`.
    pub scale: f64,
}

impl QkvLoraAdapter {
    /// Compute the full QKV weight delta `[d_in, 3 * dim]` with a zeroed key slice.
    ///
    /// Factors are read through [`Param::val`] so the delta tracks optimizer updates and keeps the
    /// adapter factors as autodiff leaves during backpropagation.
    pub fn delta(&self) -> Tensor<2> {
        let q = self.a_q.val().matmul(self.b_q.val()).mul_scalar(self.scale);
        let v = self.a_v.val().matmul(self.b_v.val()).mul_scalar(self.scale);
        let k = q.zeros_like();
        Tensor::cat(vec![q, k, v], 1)
    }
}

impl Reparameterization for QkvLoraAdapter {
    const NAME: &'static str = "qkv_lora";

    fn apply<const D: usize>(&self, base: Tensor<D>) -> Tensor<D> {
        let delta = self.delta().reshape(base.shape());
        // Preserve a dense float base's dtype when adapter factors use a different float dtype,
        // while leaving packed quantized bases untouched so mixed addition dequantizes directly
        // to `delta.dtype()`.
        let delta = if base.dtype().is_float() && base.dtype() != delta.dtype() {
            delta.cast(FloatDType::from(base.dtype()))
        } else {
            delta
        };
        base + delta
    }
}

/// A [`Reparameterizer`] that attaches [`QkvLoraAdapter`]s to matched fused QKV weight matrices.
///
/// Apply it via [`Module::apply_reparameterization`]
/// (typically after [`Module::freeze`]). Every existing
/// floating-point parameter in the module is frozen, and every matching 2-D parameter receives
/// independent trainable query and value low-rank factors initialized with `A ~ Normal(0, std)`
/// and `B = 0`, leaving initial outputs unchanged.
///
/// By default [`QkvLora::new`] targets [`qkv_weights`].
#[derive(Debug, Clone)]
pub struct QkvLora {
    /// Rank of each low-rank decomposition (`Q` and `V`).
    pub rank: usize,
    /// Scaling numerator; each adapter contribution is scaled by `alpha / rank`.
    pub alpha: f64,
    /// Standard deviation used to initialize `a_q` and `a_v`. Defaults to `1 / rank`.
    pub init_std: Option<f64>,
    /// Floating-point precision for the adapter factors. Defaults to the base weight's float dtype.
    pub dtype: Option<FloatDType>,
    /// Parameter group selecting which 2-D QKV weights receive adapters.
    pub param_group: ParamGroup,
}

impl QkvLora {
    /// Create a new Q/V-only LoRA reparameterizer targeting [`qkv_weights`].
    ///
    /// # Panics
    ///
    /// Panics if `rank == 0`.
    pub fn new(rank: usize, alpha: f64) -> Self {
        assert!(rank > 0, "LoRA rank must be positive");
        Self {
            rank,
            alpha,
            init_std: None,
            dtype: None,
            param_group: qkv_weights(),
        }
    }

    /// Set the standard deviation used to initialize the `a_q` and `a_v` factors.
    pub fn set_init_std(mut self, std: f64) -> Self {
        self.init_std = Some(std);
        self
    }

    /// Set the floating-point dtype used for the adapter factors.
    ///
    /// On a dense float base, the adapter delta is cast to the base weight's dtype during
    /// materialization. On a quantized (`QFloat`) base, this sets the dequantized effective weight
    /// dtype (matching Burn's [`Lora`](burn::module::Lora)) and should match activation precision.
    pub fn set_dtype(mut self, dtype: FloatDType) -> Self {
        self.dtype = Some(dtype);
        self
    }

    /// Set the parameter group selecting which 2-D QKV weights receive adapters.
    pub fn set_param_group(mut self, group: ParamGroup) -> Self {
        self.param_group = group;
        self
    }
}

impl Reparameterizer for QkvLora {
    type Reparam = QkvLoraAdapter;

    fn reparameterize<const D: usize>(
        &mut self,
        path: &str,
        param: Param<Tensor<D>>,
    ) -> (Param<Tensor<D>>, Option<Self::Reparam>) {
        if D != 2 {
            return (param.set_require_grad(false), None);
        }

        let id = param.id;
        if !self.param_group.matches(&id, Some(path)) {
            return (param.set_require_grad(false), None);
        }

        let rank = self.rank;
        assert!(rank > 0, "LoRA rank must be positive");
        let tensor = param.base();
        let device = tensor.device();
        let dims = tensor.dims();
        let (d_in, d_out) = (dims[0], dims[1]);
        assert!(
            d_out.is_multiple_of(3),
            "QKV LoRA requires output dimension divisible by 3, got {d_out} at '{path}'"
        );
        let dim = d_out / 3;
        let base_dtype = tensor.dtype();
        let dtype = self
            .dtype
            .or_else(|| base_dtype.is_float().then(|| FloatDType::from(base_dtype)));

        let base = param.set_require_grad(false);
        let std = self.init_std.unwrap_or(1.0 / rank as f64);
        let (a_q, b_q, a_v, b_v) = device.memory_persistent_allocations((), |_| {
            let a_q = Tensor::<2>::random([d_in, rank], Distribution::Normal(0.0, std), &device);
            let b_q = Tensor::<2>::zeros([rank, dim], &device);
            let a_v = Tensor::<2>::random([d_in, rank], Distribution::Normal(0.0, std), &device);
            let b_v = Tensor::<2>::zeros([rank, dim], &device);
            match dtype {
                Some(dtype) => (
                    a_q.cast(dtype),
                    b_q.cast(dtype),
                    a_v.cast(dtype),
                    b_v.cast(dtype),
                ),
                None => (a_q, b_q, a_v, b_v),
            }
        });

        let adapter = QkvLoraAdapter {
            a_q: Param::from_tensor(a_q),
            b_q: Param::from_tensor(b_q),
            a_v: Param::from_tensor(a_v),
            b_v: Param::from_tensor(b_v),
            scale: self.alpha / rank as f64,
        };

        (base, Some(adapter))
    }
}

/// [`ParamGroup`] matching every attention QKV projection weight (`*.attn.qkv.linear.weight`).
///
/// Uses substring matching (`PathMatcher::Include`) intended for initial
/// [`Module::apply_lora`], [`Module::apply_qlora`], or [`Module::apply_reparameterization`] calls
/// (rather than post-attachment [`Module::freeze_group`], where nested `*.lora.*` / `*.qkv_lora.*`
/// descendants also match). When using [`Module::apply_qlora`], scope
/// `Quantizer::set_param_group(...)` to the target weight group so auxiliary parameters such as
/// `rope_embed.periods`, norms, biases, and `cls_token` stay unquantized.
pub fn qkv_weights() -> ParamGroup {
    ParamGroup::from_predicate("attn.qkv.linear.weight")
}

/// [`ParamGroup`] matching every attention linear weight (`*.attn.qkv.linear.weight` and
/// `*.attn.proj.weight`).
///
/// Uses substring matching (`PathMatcher::Include`) intended for initial
/// [`Module::apply_lora`], [`Module::apply_qlora`], or [`Module::apply_reparameterization`] calls
/// (rather than post-attachment [`Module::freeze_group`], where nested adapter descendants also
/// match). When using [`Module::apply_qlora`], scope `Quantizer::set_param_group(...)` to the
/// target weight group so non-target parameters stay unquantized.
pub fn attention_weights() -> ParamGroup {
    ParamGroup::from_any_predicates(vec!["attn.qkv.linear.weight", "attn.proj.weight"])
}

/// [`ParamGroup`] matching every feed-forward linear weight in both GELU MLP
/// (`*.mlp.Mlp.{fc1,fc2}.weight`) and SwiGLU (`*.mlp.SwiGlu.{w1,w2,w3}.weight`) blocks.
///
/// Uses substring matching (`PathMatcher::Include`) intended for initial
/// [`Module::apply_lora`], [`Module::apply_qlora`], or [`Module::apply_reparameterization`] calls
/// (rather than post-attachment [`Module::freeze_group`], where nested adapter descendants also
/// match). When using [`Module::apply_qlora`], scope `Quantizer::set_param_group(...)` to the
/// target weight group so non-target parameters stay unquantized.
pub fn mlp_weights() -> ParamGroup {
    ParamGroup::from_predicates(vec!["mlp.", ".fc1.weight"])
        .fuse(&ParamGroup::from_predicates(vec!["mlp.", ".fc2.weight"]))
        .fuse(&ParamGroup::from_predicates(vec!["mlp.", ".w1.weight"]))
        .fuse(&ParamGroup::from_predicates(vec!["mlp.", ".w2.weight"]))
        .fuse(&ParamGroup::from_predicates(vec!["mlp.", ".w3.weight"]))
}

/// [`ParamGroup`] matching every transformer block linear weight (attention and feed-forward).
///
/// Uses substring matching (`PathMatcher::Include`) intended for initial
/// [`Module::apply_lora`], [`Module::apply_qlora`], or [`Module::apply_reparameterization`] calls
/// (rather than post-attachment [`Module::freeze_group`], where nested adapter descendants also
/// match). When using [`Module::apply_qlora`], scope `Quantizer::set_param_group(...)` to the
/// target weight group so non-target parameters stay unquantized.
pub fn all_linear_weights() -> ParamGroup {
    attention_weights().fuse(&mlp_weights())
}

/// [`ParamGroup`] matching every pointwise linear weight (`*.pwconv1.weight` and
/// `*.pwconv2.weight`) in [`ConvNeXtBlock`](crate::convnext::ConvNeXtBlock).
///
/// Uses substring matching (`PathMatcher::Include`) intended for initial
/// [`Module::apply_lora`], [`Module::apply_qlora`], or [`Module::apply_reparameterization`] calls
/// (rather than post-attachment [`Module::freeze_group`], where nested adapter descendants also
/// match). When using [`Module::apply_qlora`], scope `Quantizer::set_param_group(...)` to the
/// target weight group so non-target parameters stay unquantized.
pub fn convnext_pwconv_weights() -> ParamGroup {
    ParamGroup::from_any_predicates(vec!["pwconv1.weight", "pwconv2.weight"])
}
