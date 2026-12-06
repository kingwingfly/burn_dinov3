//! Input image normalization presets matching Meta's DINOv3 pretraining distributions.

use burn::tensor::{DType, FloatDType, Tensor};

/// Per-channel RGB mean used for web-image models pretrained on LVD-1689M (standard ImageNet).
pub const LVD1689M_MEAN: [f32; 3] = [0.485, 0.456, 0.406];

/// Per-channel RGB standard deviation used for web-image models pretrained on LVD-1689M
/// (standard ImageNet).
pub const LVD1689M_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Per-channel RGB mean used for satellite-imagery models pretrained on SAT-493M.
pub const SAT493M_MEAN: [f32; 3] = [0.430, 0.411, 0.296];

/// Per-channel RGB standard deviation used for satellite-imagery models pretrained on SAT-493M.
pub const SAT493M_STD: [f32; 3] = [0.213, 0.156, 0.143];

/// Channel-wise normalization statistics for official DINOv3 pretraining datasets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PretrainNormalization {
    /// Web-image pretraining distribution (LVD-1689M / ImageNet).
    Lvd1689m,
    /// Satellite-imagery pretraining distribution (SAT-493M).
    Sat493m,
}

impl PretrainNormalization {
    /// Per-channel RGB mean values for this pretraining preset.
    pub const fn mean(self) -> [f32; 3] {
        match self {
            Self::Lvd1689m => LVD1689M_MEAN,
            Self::Sat493m => SAT493M_MEAN,
        }
    }

    /// Per-channel RGB standard deviation values for this pretraining preset.
    pub const fn std(self) -> [f32; 3] {
        match self {
            Self::Lvd1689m => LVD1689M_STD,
            Self::Sat493m => SAT493M_STD,
        }
    }

    /// Normalize a batch of RGB images `[B, 3, H, W]` in `[0, 1]` using `(images - mean) / std`.
    ///
    /// Preserves the input tensor's device and floating-point dtype.
    ///
    /// # Panics
    ///
    /// Panics if the channel dimension is not `3` or if `images` does not have a floating-point
    /// dtype.
    pub fn normalize(self, images: Tensor<4>) -> Tensor<4> {
        let [_, channels, _, _] = images.dims();
        assert_eq!(
            channels, 3,
            "expected 3-channel RGB images with shape [B, 3, H, W], got {channels} channels"
        );
        let device = images.device();
        let dtype = DType::from(FloatDType::from(images.dtype()));
        let mean = Tensor::<1>::from_data(self.mean(), (&device, dtype)).reshape([1, 3, 1, 1]);
        let std = Tensor::<1>::from_data(self.std(), (&device, dtype)).reshape([1, 3, 1, 1]);
        (images - mean) / std
    }
}
