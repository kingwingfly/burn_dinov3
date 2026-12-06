//! Helpers for loading official Meta DINOv3 checkpoints.

/// Regex key remapping `(from_pattern, to_pattern)` mapping Meta's `*.attn.qkv.{weight,bias}`
/// checkpoint keys onto [`LinearKMaskedBias`](crate::model::LinearKMaskedBias)'s inner
/// `linear` projection (`*.attn.qkv.linear.{weight,bias}`).
pub const META_QKV_KEY_REMAP: (&str, &str) = (r"\.attn\.qkv\.(weight|bias)$", ".attn.qkv.linear.$1");

#[cfg(feature = "pytorch")]
mod pytorch {
    use core::fmt;
    use std::path::PathBuf;

    use burn::store::{ApplyResult, ModuleSnapshot, PytorchStore, PytorchStoreError};

    use super::META_QKV_KEY_REMAP;
    use crate::model::DinoVisionTransformer;

    /// Create a [`PytorchStore`] pre-configured with [`META_QKV_KEY_REMAP`] for loading official
    /// Meta DINOv3 `.pth` checkpoints.
    pub fn meta_pytorch_store(path: impl Into<PathBuf>) -> PytorchStore {
        PytorchStore::from_file(path)
            .with_key_remapping(META_QKV_KEY_REMAP.0, META_QKV_KEY_REMAP.1)
    }

    /// Errors returned when loading an official Meta PyTorch checkpoint via
    /// [`DinoVisionTransformer::load_meta_pytorch`].
    #[derive(Debug)]
    pub enum MetaLoadError {
        /// The underlying PyTorch store failed to open, parse, or validate the checkpoint.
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
        /// Load official Meta DINOv3 PyTorch checkpoint weights into this model.
        ///
        /// Uses [`meta_pytorch_store`] to remap Meta's `*.attn.qkv.{weight,bias}` keys onto
        /// [`LinearKMaskedBias`](crate::model::LinearKMaskedBias) and returns
        /// [`MetaLoadError::Incomplete`] if any tensor is unused, missing, or fails to apply.
        pub fn load_meta_pytorch(
            &mut self,
            path: impl Into<PathBuf>,
        ) -> Result<ApplyResult, MetaLoadError> {
            let mut store = meta_pytorch_store(path);
            let result = self.load_from(&mut store)?;
            if !result.unused.is_empty() || !result.missing.is_empty() || !result.errors.is_empty()
            {
                return Err(MetaLoadError::Incomplete(result));
            }
            Ok(result)
        }
    }
}

#[cfg(feature = "pytorch")]
pub use pytorch::{MetaLoadError, meta_pytorch_store};
