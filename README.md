A pure-Rust implementation of Meta's [DINOv3](https://github.com/facebookresearch/dinov3) Vision Transformer and ConvNeXt backbones built on [Burn](https://github.com/tracel-ai/burn) 0.22.

# Features

- **Pure Rust & `no_std` core**: Builds with `default-features = false` (`no_std` + `alloc`), making it ready for embedded targets and WebAssembly (`webgpu` or `flex` backends).
- **Official Meta checkpoints**: Load pretrained `.pth` weights directly with `META_QKV_KEY_REMAP` / `META_CONVNEXT_NORM_KEY_REMAP` or the `pytorch` feature's `load_meta_pytorch` / `meta_pytorch_store` (ViT) and `meta_convnext_pytorch_store` (ConvNeXt) helpers, and normalize inputs with `PretrainNormalization` (`Lvd1689m` / `Sat493m`).
- **Complete ViT & ConvNeXt backbone suites**: ViT presets (ViT-S, ViT-S+, ViT-B, ViT-L, ViT-L SAT493M, ViT-L+, ViT-SO400M, ViT-H/2, ViT-H+, ViT-G/2, ViT-7B) and ConvNeXt presets (Tiny, Small, Base, Large), all with structured `forward_features`, dense `patch_tokens_2d`, and `get_intermediate_layers`.
- **Native Burn 0.22 LoRA, QLoRA, and `QkvLora`**: Fine-tune with Burn's built-in `Module::apply_lora` / `Module::apply_qlora` using `ParamGroup` presets (`qkv_weights`, `attention_weights`, `mlp_weights`, `all_linear_weights`, `convnext_pwconv_weights`), or attach Q/V-only `QkvLora` adapters via `Module::apply_reparameterization` and fold them back into dense weights with `.valid().materialize()`.

## Cargo Features

| Feature | Default | Description |
| --- | --- | --- |
| `std` | yes | Enables standard library support (`burn/std`). Disable for `no_std` + `alloc` / WASM builds. |
| `store` | no | Enables Burn's checkpoint store tooling (`burn/store`). |
| `pytorch` | no | Enables `meta_pytorch_store`, `meta_convnext_pytorch_store`, `DinoVisionTransformer::load_meta_pytorch`, `ConvNeXt::load_meta_pytorch`, and `MetaLoadError` (implies `std`). |
| `safetensors` | no | Enables `no_std`-compatible SafeTensors checkpoint support (`burn/safetensors`). |
| `cuda`, `metal`, `wgpu`, `webgpu` | no | Forwards the corresponding Burn execution backend feature. |

Burn 0.22 selects backends at runtime through `Device`, so you can also enable a backend such as `flex`, `cuda`, `metal`, `wgpu`, or `webgpu` directly on `burn` in your application crate.

# Usage

Download official pretrained weights from [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3).

## Loading Meta Checkpoints & Extracting Features

The snippet below requires the `pytorch` feature enabled on `burn` (or `burn_dinov3`):

```rust no_run
use burn::{
    store::{ModuleSnapshot, PytorchStore},
    tensor::{Device, Tensor},
};
use burn_dinov3::{
    LayerSelection, META_QKV_KEY_REMAP, PretrainNormalization, vit_small,
};

fn main() {
    let device = Device::default();

    let mut dino = vit_small(16, &device);
    // For official Meta checkpoints, prefer enabling the `pytorch` feature and calling
    // `dino.load_meta_pytorch("models/...")?`, which handles key remapping and host-side
    // `BF16 -> F32` `rope_embed.periods` conversion automatically.
    let mut store = PytorchStore::from_file("models/dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
        .with_key_remapping(META_QKV_KEY_REMAP.0, META_QKV_KEY_REMAP.1);
    let result = dino.load_from(&mut store).unwrap();
    assert!(result.unused.is_empty() && result.missing.is_empty(), "{result}");

    // Normalize an NCHW [0, 1] RGB batch with LVD-1689M channel statistics.
    // Use `PretrainNormalization::Sat493m` for satellite checkpoints.
    let images =
        PretrainNormalization::Lvd1689m.normalize(Tensor::zeros([1, 3, 256, 256], &device));

    // Structured feature extraction (CLS, storage, patch tokens, and [B, D, H_p, W_p] grid).
    let features = dino.forward_features(images.clone(), None);
    assert_eq!(features.cls_token.dims(), [1, 384]);
    assert_eq!(features.patch_tokens_2d().dims(), [1, 384, 16, 16]);

    // Extract intermediate transformer layers for segmentation or depth heads.
    let layers = dino.get_intermediate_layers(images, LayerSelection::Last(4), true);
    assert_eq!(layers.len(), 4);
    assert_eq!(layers[0].patch_tokens_2d().dims(), [1, 384, 16, 16]);
}
```

With the `pytorch` feature enabled (`burn_dinov3 = { version = "0.2", features = ["pytorch"] }`), prefer `dino.load_meta_pytorch("models/...")?` or `convnext.load_meta_pytorch("models/...")?`, which load atomically, reject partial/mismatched checkpoints, and (for ViT) widen `bf16` `rope_embed.periods` to `f32` on the host before uploading to the device (required for WebGPU/WGSL). You can also customize the pre-configured stores returned by `meta_pytorch_store("models/...")` and `meta_convnext_pytorch_store("models/...")`.

- `forward(images, masks)` (or `convnext.forward(images)`) returns all normalized tokens in CLS, optional storage, then row-major patch order.
- `forward_cls(images, masks)` (or `convnext.forward_cls(images)`) returns the global `[batch, embed_dim]` CLS embedding.
- `forward_features(images, masks)` (or `convnext.forward_features(images)`) splits normalized `cls_token`, `storage_tokens`, `patch_tokens`, unnormalized `prenorm` tokens (`[batch, 1 + num_storage_tokens + patch_height * patch_width, embed_dim]` for ViT; spatial patches only `[batch, patch_height * patch_width, embed_dim]` for ConvNeXt), and `patch_grid`, with `patch_tokens_2d()` returning `[batch, embed_dim, patch_rows, patch_cols]`.
- `get_intermediate_layers(images, selection, norm)` returns selected transformer blocks or ConvNeXt stages (`0..4`) via `LayerSelection::Last(n)` or `LayerSelection::Indices(&[...])`, optionally applying final normalization.
- `forward_local(images, masks)` applies `local_cls_norm` to prefix tokens during training when configured (used by ViT-L SAT493M and ViT-7B).
- On ViT backbones, the optional boolean patch mask broadcasts to `[batch, patch_rows * patch_cols]`, replacing each `true` patch with the learned mask token.

Apply the official [image transforms](https://github.com/facebookresearch/dinov3#image-transforms) before inference (`PretrainNormalization::{Lvd1689m, Sat493m}` implements the exact channel mean/std normalization while preserving tensor dtype).

## Backbone Presets & Configuration

Every ViT preset is available both as a `DinoVisionTransformerConfig::vit_*` constructor (for customizing `in_chans`, `rope_base`, `proj_drop`, `untie_cls_and_patch_norms`, `untie_global_and_local_cls_norm`, or opt-in `rope_rescale_coords`) and as a top-level `vit_*(patch_size, &device)` helper:

- **GELU MLP**: `vit_small`, `vit_base`, `vit_large`, `vit_large_sat` (sets `untie_global_and_local_cls_norm = true` for ViT-L/16 SAT493M), `vit_so400m`, `vit_huge2`, `vit_giant2`.
- **SwiGLU**: `vit_small_plus`, `vit_large_plus`, `vit_huge_plus`, `vit_7b` (`qkv_bias = false`, `untie_global_and_local_cls_norm = true`).

By default, `rope_rescale_coords` is `None` for deterministic training; opt into upstream random coordinate jitter with `.with_rope_rescale_coords(Some(2.0))`.

Every ConvNeXt preset is likewise available as a `ConvNeXtConfig::convnext_*` constructor (for customizing `in_chans`, `drop_path_rate`, or `layer_scale_init_value`) and as a top-level `convnext_*(&device)` helper:

- **ConvNeXt**: `convnext_tiny`, `convnext_small`, `convnext_base`, `convnext_large`.

```rust no_run
use burn::tensor::{Device, Tensor};
use burn_dinov3::{ConvNeXtConfig, LayerSelection, PretrainNormalization, convnext_tiny};

fn main() {
    let device = Device::default();
    let model = convnext_tiny(&device);
    let _custom = ConvNeXtConfig::convnext_base()
        .with_drop_path_rate(0.1)
        .init(&device);

    let images =
        PretrainNormalization::Lvd1689m.normalize(Tensor::zeros([1, 3, 256, 256], &device));
    let features = model.forward_features(images.clone());
    assert_eq!(features.cls_token.dims(), [1, 768]);
    assert_eq!(features.patch_tokens_2d().dims(), [1, 768, 8, 8]);

    // Multi-scale pyramid features across ConvNeXt stages 0..4 (strides 4, 8, 16, 32).
    let stages = model.get_intermediate_layers(images, LayerSelection::Last(4), true);
    assert_eq!(stages[0].patch_tokens_2d().dims(), [1, 96, 64, 64]);
    assert_eq!(stages[3].patch_tokens_2d().dims(), [1, 768, 8, 8]);
}
```

See the [upstream backbone configurations](https://github.com/facebookresearch/dinov3/blob/main/dinov3/hub/backbones.py) for architecture details.

## Fine-Tuning with LoRA, QLoRA, and `QkvLora`

`DinoVisionTransformer` and `ConvNeXt` integrate directly with Burn 0.22's parameter reparameterization API—no wrapper types or model generics required:

```rust no_run
use burn::{
    module::{Lora, Module},
    tensor::{Device, Tensor},
};
use burn_dinov3::{
    ConvNeXtConfig, DinoVisionTransformerConfig, QkvLora, all_linear_weights, attention_weights,
    convnext_pwconv_weights, mlp_weights,
};

fn main() {
    let device = Device::default().autodiff();
    let base = DinoVisionTransformerConfig::vit_small(16).init(&device);

    // 1. Q/V-only LoRA on fused QKV projections (key slice has zero delta):
    let qkv_adapted = base
        .clone()
        .freeze()
        .apply_reparameterization(QkvLora::new(8, 16.0));

    // 2. Burn's native LoRA (or `apply_qlora`) with DINOv3 `ParamGroup` presets:
    let _attn = base
        .clone()
        .freeze()
        .apply_lora(Lora::new(8, 16.0).set_param_group(attention_weights()));
    let _mlp = base
        .clone()
        .freeze()
        .apply_lora(Lora::new(8, 16.0).set_param_group(mlp_weights()));
    let _all = base
        .freeze()
        .apply_lora(Lora::new(8, 16.0).set_param_group(all_linear_weights()));
    let _convnext = ConvNeXtConfig::convnext_tiny()
        .init(&device)
        .freeze()
        .apply_lora(Lora::new(8, 16.0).set_param_group(convnext_pwconv_weights()));

    // Merge adapters into dense weights for zero-overhead inference:
    let merged = qkv_adapted.valid().materialize();
    let cls = merged.forward_cls(Tensor::zeros([1, 3, 256, 256], &Device::default()), None);
    assert_eq!(cls.dims(), [1, 384]);
}
```

Use `qkv_weights()`, `attention_weights()`, `mlp_weights()`, `all_linear_weights()`, or `convnext_pwconv_weights()` with `Lora::set_param_group` (and `QLora::new(lora, quantizer)` via `Module::apply_qlora`, scoping `Quantizer::set_param_group(...)` to the target linear weights so norms, `cls_token`, biases, and `rope_embed.periods` stay unquantized). All presets are `no_std`-compatible and match GELU `Mlp` (`fc1`/`fc2`), `SwiGlu` (`w1`/`w2`/`w3`), and `ConvNeXtBlock` pointwise (`pwconv1`/`pwconv2`) projections.

# Tests & Examples

Tests and examples use the Flex CPU backend by default:

```bash
cargo test --locked
cargo test --locked --features pytorch
cargo run --locked --features pytorch --example load
cargo run --locked --features pytorch --example load_lora
```

Add `--features pytorch,cuda` (or `--features pytorch,metal`) to run examples on GPU.

To compare every output token against the official PyTorch implementation, make the upstream `dinov3` Python package available (a checkout in `dinov3/` works); ViT checkpoint parity also requires the LVD-1689M S/16, S+/16, and B/16 checkpoints in `models/`, whereas ConvNeXt parity generates and cleans up temporary weights automatically:

```bash
cargo test --locked --features pytorch --test checkpoints -- --ignored --nocapture
cargo test --locked --features pytorch --test convnext -- --ignored --nocapture
```

Use `BURN_DEVICE=cuda` with `--features pytorch,cuda` to verify on CUDA, and set `PYTHON` if the Python executable with PyTorch and NumPy installed differs from `python3`.

# Contributing

Please open an issue before starting large changes so work stays coordinated and avoids conflicts.
