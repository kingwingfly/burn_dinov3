#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]

extern crate alloc;

pub mod convnext;
pub mod lora;
pub mod model;
pub mod preprocess;
pub mod weights;

pub use convnext::{
    ConvNeXt, ConvNeXtBlock, ConvNeXtConfig, DownsampleLayer, DropPath, convnext_base,
    convnext_large, convnext_small, convnext_tiny,
};
pub use lora::{
    QkvLora, QkvLoraAdapter, all_linear_weights, attention_weights, convnext_pwconv_weights,
    mlp_weights, qkv_weights,
};
pub use model::{
    DinoFeatures, DinoIntermediateLayer, DinoVisionTransformer, DinoVisionTransformerConfig,
    FfnConfig, LayerSelection, vit_7b, vit_base, vit_giant2, vit_huge_plus, vit_huge2, vit_large,
    vit_large_plus, vit_large_sat, vit_small, vit_small_plus, vit_so400m,
};
pub use preprocess::{
    LVD1689M_MEAN, LVD1689M_STD, PretrainNormalization, SAT493M_MEAN, SAT493M_STD,
};
#[cfg(feature = "pytorch")]
pub use weights::{MetaLoadError, meta_convnext_pytorch_store, meta_pytorch_store};
pub use weights::{META_CONVNEXT_NORM_KEY_REMAP, META_QKV_KEY_REMAP};
