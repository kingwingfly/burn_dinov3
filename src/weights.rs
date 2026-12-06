//! Helpers for loading official Meta DINOv3 checkpoints.

/// Regex key remapping `(from_pattern, to_pattern)` mapping Meta's `*.attn.qkv.{weight,bias}`
/// checkpoint keys onto [`LinearKMaskedBias`](crate::model::LinearKMaskedBias)'s inner
/// `linear` projection (`*.attn.qkv.linear.{weight,bias}`).
pub const META_QKV_KEY_REMAP: (&str, &str) = (r"\.attn\.qkv\.(weight|bias)$", ".attn.qkv.linear.$1");

/// Regex key remapping `(from_pattern, to_pattern)` mapping Meta ConvNeXt's duplicate
/// `norms.3.{weight,bias}` alias keys onto `norm.{weight,bias}`.
pub const META_CONVNEXT_NORM_KEY_REMAP: (&str, &str) = (r"^norms\.3\.(weight|bias)$", "norm.$1");

#[cfg(feature = "pytorch")]
mod pytorch {
    use alloc::{boxed::Box, vec::Vec};
    use core::fmt;
    use std::path::PathBuf;

    use burn::{
        store::{
            ApplyResult, ModuleAdapter, ModuleContext, ModuleSnapshot, ModuleStore,
            PyTorchToBurnAdapter, PytorchStore, PytorchStoreError, bridge,
            burn_pack::Tensor as PackTensor,
        },
        tensor::DType,
    };

    use super::{META_CONVNEXT_NORM_KEY_REMAP, META_QKV_KEY_REMAP};
    use crate::{convnext::ConvNeXt, model::DinoVisionTransformer};

    /// Adapter chained after [`PyTorchToBurnAdapter`] that converts non-`f32` float
    /// `rope_embed.periods` checkpoint tensors (Meta ViT `.pth` files store them as `bf16`) to
    /// `f32` on the host before device upload.
    #[derive(Clone, Default)]
    struct RopePeriodsF32Adapter;

    impl ModuleAdapter for RopePeriodsF32Adapter {
        fn adapt(&self, tensor: PackTensor, ctx: ModuleContext<'_>) -> PackTensor {
            let is_rope_periods = tensor.name == "rope_embed.periods"
                || (ctx.module_type() == Some("Struct:RopePositionEmbedding")
                    && tensor.name.rsplit('.').next() == Some("periods"));
            if is_rope_periods && tensor.dtype.is_float() && tensor.dtype != DType::F32 {
                let (name, shape) = (tensor.name.clone(), tensor.shape.clone());
                return bridge::map_data(tensor, name, DType::F32, shape, |data| {
                    data.convert_dtype(DType::F32)
                });
            }
            tensor
        }

        fn clone_box(&self) -> Box<dyn ModuleAdapter> {
            Box::new(self.clone())
        }
    }

    /// Create a [`PytorchStore`] pre-configured with [`META_QKV_KEY_REMAP`] and
    /// `.map_indices_contiguous(false)` for loading official Meta DINOv3 `.pth` checkpoints.
    ///
    /// Note that official Meta ViT `.pth` checkpoints store `rope_embed.periods` in `bf16`, and
    /// [`PytorchStore`] preserves checkpoint dtypes on load. Prefer
    /// [`DinoVisionTransformer::load_meta_pytorch`], which converts `rope_embed.periods` to `f32`
    /// on the host before uploading to the compute device (required on backends without `bf16`
    /// support such as WebGPU/WGSL) and loads atomically.
    pub fn meta_pytorch_store(path: impl Into<PathBuf>) -> PytorchStore {
        PytorchStore::from_file(path)
            .with_key_remapping(META_QKV_KEY_REMAP.0, META_QKV_KEY_REMAP.1)
            .map_indices_contiguous(false)
    }

    /// Create a [`PytorchStore`] configured for loading official Meta DINOv3 ConvNeXt `.pth`
    /// checkpoints into [`ConvNeXt`].
    ///
    /// Upstream DINOv3 registers `self.norm` a second time inside `self.norms[3]`, emitting
    /// duplicate `norms.3.{weight,bias}` alias keys alongside `norm.{weight,bias}`. Remapping
    /// `norms.3.{weight,bias}` onto `norm.{weight,bias}` via [`META_CONVNEXT_NORM_KEY_REMAP`]
    /// deduplicates the alias before application so no unexpected unused tensors remain, and
    /// disabling contiguous index renumbering preserves original stage indices.
    ///
    /// This deduplication assumes `norms.3.{weight,bias}` and `norm.{weight,bias}` are identical
    /// aliases (as in official Meta checkpoints, where `model.norms[3] is model.norm`). Custom
    /// checkpoints with untied, divergent `norm` and `norms.3` tensors will overwrite
    /// non-deterministically.
    pub fn meta_convnext_pytorch_store(path: impl Into<PathBuf>) -> PytorchStore {
        PytorchStore::from_file(path)
            .with_key_remapping(
                META_CONVNEXT_NORM_KEY_REMAP.0,
                META_CONVNEXT_NORM_KEY_REMAP.1,
            )
            .map_indices_contiguous(false)
    }

    /// Errors returned when loading an official Meta PyTorch checkpoint via
    /// [`DinoVisionTransformer::load_meta_pytorch`] or [`ConvNeXt::load_meta_pytorch`].
    #[derive(Debug)]
    pub enum MetaLoadError {
        /// The underlying PyTorch store failed to open or parse the checkpoint.
        Store(PytorchStoreError),
        /// The checkpoint did not match the model completely (unused, missing, or errored tensors).
        Incomplete(ApplyResult),
    }

    impl fmt::Display for MetaLoadError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::Store(err) => fmt::Display::fmt(err, f),
                Self::Incomplete(result) => {
                    write!(f, "incomplete Meta DINOv3 checkpoint load:\n{result}")
                }
            }
        }
    }

    impl std::error::Error for MetaLoadError {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            match self {
                Self::Store(err) => Some(err),
                Self::Incomplete(_) => None,
            }
        }
    }

    impl From<PytorchStoreError> for MetaLoadError {
        fn from(err: PytorchStoreError) -> Self {
            Self::Store(err)
        }
    }

    impl DinoVisionTransformer {
        /// Load official Meta DINOv3 PyTorch checkpoint weights into this model atomically.
        ///
        /// Uses [`meta_pytorch_store`] to remap Meta's `*.attn.qkv.{weight,bias}` keys onto
        /// [`LinearKMaskedBias`](crate::model::LinearKMaskedBias), converts non-`f32` float
        /// `rope_embed.periods` tensors (stored as `bf16` in official checkpoints) to `f32` on the
        /// host before uploading to the compute device, and returns [`MetaLoadError::Incomplete`]
        /// without mutating `self` if any tensor is unused, missing, or fails to apply.
        pub fn load_meta_pytorch(
            &mut self,
            path: impl Into<PathBuf>,
        ) -> Result<ApplyResult, MetaLoadError> {
            let mut store = meta_pytorch_store(path);
            let tensors: Vec<_> = store.get_all_tensors()?.values().cloned().collect();
            let mut candidate = self.clone();
            let result = candidate.apply(
                tensors,
                None,
                Some(Box::new(PyTorchToBurnAdapter.chain(RopePeriodsF32Adapter))),
                true,
            );
            if !result.unused.is_empty() || !result.missing.is_empty() || !result.errors.is_empty()
            {
                return Err(MetaLoadError::Incomplete(result));
            }
            *self = candidate;
            Ok(result)
        }
    }

    impl ConvNeXt {
        /// Load official Meta DINOv3 ConvNeXt PyTorch checkpoint weights into this model atomically.
        ///
        /// Uses [`meta_convnext_pytorch_store`] to deduplicate Meta's `norms.3.{weight,bias}`
        /// alias onto `norm.{weight,bias}` and returns [`MetaLoadError::Incomplete`] without
        /// mutating `self` if any tensor is unused, missing, or fails to apply.
        pub fn load_meta_pytorch(
            &mut self,
            path: impl Into<PathBuf>,
        ) -> Result<ApplyResult, MetaLoadError> {
            let mut store = meta_convnext_pytorch_store(path)
                .allow_partial(true)
                .validate(false);
            let mut candidate = self.clone();
            let result = candidate.load_from(&mut store)?;
            if !result.unused.is_empty() || !result.missing.is_empty() || !result.errors.is_empty()
            {
                return Err(MetaLoadError::Incomplete(result));
            }
            *self = candidate;
            Ok(result)
        }
    }
}

#[cfg(feature = "pytorch")]
pub use pytorch::{MetaLoadError, meta_convnext_pytorch_store, meta_pytorch_store};
