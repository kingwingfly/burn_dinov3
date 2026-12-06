use std::collections::BTreeSet;

use burn::{
    config::{Config, config_to_json},
    module::{Lora, Module, ModuleMapper, Param, ParamId, QLora, Quantizer},
    nn::Initializer,
    optim::{GradientsParams, SgdConfig},
    tensor::{
        Bool, DType, Device, FloatDType, Tensor, Tolerance,
        quantization::{Calibration, QuantValue},
    },
};
use burn_dinov3::{
    DinoVisionTransformer, DinoVisionTransformerConfig, FfnConfig, LVD1689M_MEAN, LVD1689M_STD,
    LayerSelection, META_QKV_KEY_REMAP, PretrainNormalization, QkvLora, QkvLoraAdapter,
    SAT493M_MEAN, SAT493M_STD, all_linear_weights, attention_weights, mlp_weights,
    model::{AttentionConfig, FeedForward},
    qkv_weights, vit_7b, vit_base, vit_giant2, vit_huge_plus, vit_huge2, vit_large, vit_large_plus,
    vit_large_sat, vit_small, vit_small_plus, vit_so400m,
};

#[test]
fn masks_replace_only_the_selected_patches_in_each_image() {
    let device = Device::flex().autodiff();
    let mut model = DinoVisionTransformerConfig::new(2, 8, 0, 0, 2, 2.0).init(&device);
    model.mask_token = Param::from_tensor(Tensor::arange(0..8, &device).float().reshape([1, 8]));
    let images = Tensor::arange(0..96, &device).float().reshape([2, 3, 4, 4]);
    let mask = [[false, true, true, false], [true, false, false, true]];
    let shared = Tensor::<2, Bool>::from_data([mask[0]], &device);
    let repeated = Tensor::<2, Bool>::from_data([mask[0], mask[0]], &device);
    assert_eq!(
        model.forward(images.clone(), Some(&shared)).into_data(),
        model.forward(images.clone(), Some(&repeated)).into_data(),
    );
    let plain = model.forward(images.clone(), None);
    let masked = model.forward(images, Some(&Tensor::<2, Bool>::from_data(mask, &device)));
    assert_eq!(masked.dims(), [2, 5, 8]);
    let expected_mask = model
        .norm
        .forward(model.mask_token.val())
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let plain = plain.into_data().try_into_vec::<f32>().unwrap();
    let data = masked.to_data().try_into_vec::<f32>().unwrap();
    for (b, row) in mask.iter().enumerate() {
        for token in 0..5 {
            let offset = (b * 5 + token) * 8;
            let expected = if token > 0 && row[token - 1] {
                &expected_mask[..]
            } else {
                &plain[offset..offset + 8]
            };
            assert_eq!(&data[offset..offset + 8], expected);
        }
    }
    let grads = masked.select_dim::<2>(2, 0).sum().backward();
    let grad = model
        .mask_token
        .grad(&grads)
        .unwrap()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    assert!(grad.iter().any(|g| g.abs() > 0.01));
}

#[test]
fn qkv_masks_only_the_key_bias() {
    let device = Device::flex().autodiff();
    let mut attn = AttentionConfig::new(4, 1).init(&device);
    attn.qkv.linear.bias = Some(Initializer::Ones.init([12], &device));
    let qkv = attn.qkv.forward(Tensor::zeros([1, 1, 4], &device));
    assert_eq!(
        qkv.to_data().try_into_vec::<f32>().unwrap(),
        [1., 1., 1., 1., 0., 0., 0., 0., 1., 1., 1., 1.]
    );
    let grads = qkv.sum().backward();
    assert!(attn.qkv.bias_mask.as_ref().unwrap().grad(&grads).is_none());
}

#[test]
fn swiglu_checkpoint_presets_have_the_released_shapes() {
    let device = Device::flex();
    for (builder, dim, depth, width, qkv_bias) in [
        (
            vit_small_plus as fn(usize, &Device) -> DinoVisionTransformer,
            384,
            12,
            1536,
            true,
        ),
        (vit_large_plus, 1024, 24, 4096, true),
        (vit_huge_plus, 1280, 32, 5120, true),
        (vit_7b, 4096, 40, 8192, false),
    ] {
        let model = builder(16, &device);
        assert_eq!(model.blocks.len(), depth);
        let block = &model.blocks[depth - 1];
        assert_eq!(block.attn.qkv.linear.bias.is_some(), qkv_bias);
        assert_eq!(block.attn.qkv.bias_mask.is_some(), qkv_bias);
        assert_eq!(model.local_cls_norm.is_some(), dim == 4096);
        assert!(model.cls_norm.is_none());
        let FeedForward::SwiGlu(mlp) = &block.mlp else {
            panic!("expected SwiGLU")
        };
        assert_eq!(mlp.w1.weight.lazy_shape().as_slice(), &[dim, width]);
        assert_eq!(mlp.w2.weight.lazy_shape().as_slice(), &[dim, width]);
        assert_eq!(mlp.w3.weight.lazy_shape().as_slice(), &[width, dim]);
    }
}

#[test]
fn config_presets_and_knobs_match_upstream_architectures() {
    let cases = [
        (
            DinoVisionTransformerConfig::vit_small(16),
            384,
            12,
            6,
            4.0,
            false,
            true,
            false,
        ),
        (
            DinoVisionTransformerConfig::vit_small_plus(16),
            384,
            12,
            6,
            6.0,
            true,
            true,
            false,
        ),
        (
            DinoVisionTransformerConfig::vit_base(16),
            768,
            12,
            12,
            4.0,
            false,
            true,
            false,
        ),
        (
            DinoVisionTransformerConfig::vit_large(16),
            1024,
            24,
            16,
            4.0,
            false,
            true,
            false,
        ),
        (
            DinoVisionTransformerConfig::vit_large_sat(16),
            1024,
            24,
            16,
            4.0,
            false,
            true,
            true,
        ),
        (
            DinoVisionTransformerConfig::vit_large_plus(16),
            1024,
            24,
            16,
            6.0,
            true,
            true,
            false,
        ),
        (
            DinoVisionTransformerConfig::vit_so400m(16),
            1152,
            27,
            18,
            3.777777778,
            false,
            true,
            false,
        ),
        (
            DinoVisionTransformerConfig::vit_huge2(16),
            1280,
            32,
            20,
            4.0,
            false,
            true,
            false,
        ),
        (
            DinoVisionTransformerConfig::vit_huge_plus(16),
            1280,
            32,
            20,
            6.0,
            true,
            true,
            false,
        ),
        (
            DinoVisionTransformerConfig::vit_giant2(16),
            1536,
            40,
            24,
            4.0,
            false,
            true,
            false,
        ),
        (
            DinoVisionTransformerConfig::vit_7b(16),
            4096,
            40,
            32,
            3.0,
            true,
            false,
            true,
        ),
    ];

    for (config, dim, depth, heads, ffn_ratio, is_swiglu, qkv_bias, local_norm) in cases {
        assert_eq!(config.patch_size, 16);
        assert_eq!(config.embed_dim, dim);
        assert_eq!(config.num_storage_tokens, 4);
        assert_eq!(config.depth, depth);
        assert_eq!(config.num_heads, heads);
        assert!((config.ffn_ratio - ffn_ratio).abs() < 1e-9);
        assert_eq!(
            matches!(config.ffn_layer, FfnConfig::SwiGlu { .. }),
            is_swiglu
        );
        assert_eq!(config.qkv_bias, qkv_bias);
        assert_eq!(config.untie_global_and_local_cls_norm, local_norm);
        assert!(!config.untie_cls_and_patch_norms);
        assert_eq!(config.in_chans, 3);
        assert_eq!(config.rope_base, 100.0);
        assert_eq!(config.proj_drop, 0.0);
        assert_eq!(config.rope_rescale_coords, None);
    }

    let device = Device::flex();
    // Ensure all non-SwiGLU top-level helpers instantiate with the expected shapes.
    for (builder, dim, depth, local_norm) in [
        (
            vit_small as fn(usize, &Device) -> DinoVisionTransformer,
            384,
            12,
            false,
        ),
        (vit_base, 768, 12, false),
        (vit_large, 1024, 24, false),
        (vit_large_sat, 1024, 24, true),
        (vit_so400m, 1152, 27, false),
        (vit_huge2, 1280, 32, false),
        (vit_giant2, 1536, 40, false),
    ] {
        let model = builder(16, &device);
        assert_eq!(model.blocks.len(), depth);
        assert_eq!(model.cls_token.lazy_shape().as_slice(), &[1, 1, dim]);
        assert_eq!(model.local_cls_norm.is_some(), local_norm);
        assert!(matches!(model.blocks[0].mlp, FeedForward::Mlp(_)));
    }

    // Verify custom `in_chans`, `rope_base`, and `proj_drop` knobs.
    let custom = DinoVisionTransformerConfig::new(2, 8, 1, 1, 1, 2.0)
        .with_in_chans(4)
        .with_rope_base(10_000.0)
        .with_proj_drop(0.25)
        .init(&device);
    assert_eq!(
        custom.patch_embed.proj.weight.lazy_shape().as_slice(),
        &[8, 4, 2, 2]
    );
    assert_eq!(custom.blocks[0].attn.drop_out.prob, 0.25);
    let periods = custom
        .rope_embed
        .periods
        .val()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    // d_head = 8 -> exponents [0, 4] / 8 = [0.0, 0.5] -> 10_000^[0, 0.5] = [1.0, 100.0].
    assert_eq!(periods.len(), 2);
    assert!((periods[0] - 1.0).abs() < 1e-5);
    assert!((periods[1] - 100.0).abs() < 1e-4);

    let out = custom.forward(Tensor::zeros([1, 4, 4, 4], &device), None);
    assert_eq!(out.dims(), [1, 6, 8]);
}

#[test]
fn untie_cls_and_patch_norms_applies_cls_norm_only_to_prefix_tokens() {
    let device = Device::flex();
    let mut model = DinoVisionTransformerConfig::new(2, 8, 2, 2, 2, 2.0)
        .with_untie_cls_and_patch_norms(true)
        .init(&device);
    assert!(model.cls_norm.is_some());
    let cls_norm = model.cls_norm.as_mut().unwrap();
    cls_norm.gamma = Initializer::Zeros.init([8], &device);
    cls_norm.beta = Some(Initializer::Ones.init([8], &device));

    let image = Tensor::arange(0..48, &device).float().reshape([1, 3, 4, 4]);
    let forward = model.forward(image.clone(), None);
    let cls = model.forward_cls(image.clone(), None);
    let features = model.forward_features(image.clone(), None);

    // Prefix (1 CLS + 2 storage = 3 tokens) comes from `cls_norm` -> all 1.0.
    assert_eq!(
        forward
            .clone()
            .narrow(1, 0, 3)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        [1.0_f32; 24]
    );
    assert_eq!(cls.into_data().try_into_vec::<f32>().unwrap(), [1.0_f32; 8]);
    assert_eq!(
        features
            .cls_token
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        [1.0_f32; 8]
    );
    assert_eq!(
        features
            .storage_tokens
            .as_ref()
            .unwrap()
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        [1.0_f32; 16]
    );

    // Patch tokens come from `norm`, NOT `cls_norm`.
    let expected_patches = model.norm.forward(features.prenorm.clone().narrow(1, 3, 4));
    assert_eq!(
        forward.clone().narrow(1, 3, 4).into_data(),
        expected_patches.clone().into_data()
    );
    assert_eq!(
        features.patch_tokens.clone().into_data(),
        expected_patches.clone().into_data()
    );
    let patch_vals = features
        .patch_tokens
        .clone()
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    assert!(patch_vals.iter().any(|v| (v - 1.0).abs() > 1e-3));

    // `get_intermediate_layers` with `norm = true` applies `cls_norm` to prefix and `norm` to patches.
    let normed = model.get_intermediate_layers(image.clone(), LayerSelection::Last(1), true);
    assert_eq!(normed.len(), 1);
    assert_eq!(
        normed[0].cls_token.clone().into_data(),
        features.cls_token.clone().into_data()
    );
    assert_eq!(
        normed[0].storage_tokens.as_ref().unwrap().clone().into_data(),
        features.storage_tokens.as_ref().unwrap().clone().into_data()
    );
    assert_eq!(
        normed[0].patch_tokens.clone().into_data(),
        expected_patches.into_data()
    );

    // `get_intermediate_layers` with `norm = false` skips both norms and matches `prenorm`.
    let raw = model.get_intermediate_layers(image, LayerSelection::Last(1), false);
    assert_eq!(
        raw[0].cls_token.clone().into_data(),
        features.prenorm.clone().select_dim::<2>(1, 0).into_data()
    );
    assert_eq!(
        raw[0].storage_tokens.as_ref().unwrap().clone().into_data(),
        features.prenorm.clone().narrow(1, 1, 2).into_data()
    );
    assert_eq!(
        raw[0].patch_tokens.clone().into_data(),
        features.prenorm.narrow(1, 3, 4).into_data()
    );
}

#[test]
fn local_norm_only_applies_to_prefix_tokens_during_training() {
    let device = Device::flex().autodiff();
    let mut model = DinoVisionTransformerConfig::new(2, 8, 2, 0, 1, 2.0)
        .with_untie_global_and_local_cls_norm(true)
        .init(&device);
    let local = model.local_cls_norm.as_mut().unwrap();
    local.gamma = Initializer::Zeros.init([8], &device);
    local.beta = Some(Initializer::Ones.init([8], &device));
    let image = Tensor::arange(0..48, &device).float().reshape([1, 3, 4, 4]);
    let global = model.forward(image.clone(), None);
    let local = model.forward_local(image.clone(), None);
    assert_eq!(
        local
            .clone()
            .narrow(1, 0, 3)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap(),
        [1.; 24]
    );
    assert_eq!(
        global.clone().narrow(1, 3, 4).into_data(),
        local.narrow(1, 3, 4).into_data()
    );
    let eval = model.valid();
    let image = image.without_autodiff();
    assert_eq!(
        eval.forward_local(image.clone(), None).into_data(),
        eval.forward(image, None).into_data()
    );
}

#[test]
fn rotary_grid_rescales_during_training_and_rotates_a_prefix_free_sequence() {
    let device = Device::flex().autodiff();

    // Default `rope_rescale_coords` is `None`, so training-mode RoPE is deterministic.
    let deterministic = DinoVisionTransformerConfig::new(2, 8, 0, 1, 1, 2.0).init(&device);
    assert_eq!(deterministic.rope_embed.rescale_coords, None);
    let (det_sin1, det_cos1) = deterministic.rope_embed.forward(2, 3);
    let (det_sin2, det_cos2) = deterministic.rope_embed.forward(2, 3);
    assert_eq!(det_sin1.into_data(), det_sin2.into_data());
    assert_eq!(det_cos1.into_data(), det_cos2.into_data());

    // Opting in with `Some(2.0)` rescales randomly during training on an autodiff device.
    let model = DinoVisionTransformerConfig::new(2, 8, 0, 1, 1, 2.0)
        .with_rope_rescale_coords(Some(2.0))
        .init(&device);
    let (sin1, _) = model.rope_embed.forward(2, 3);
    let (sin2, _) = model.rope_embed.forward(2, 3);
    assert_ne!(sin1.into_data(), sin2.into_data());

    // Eval mode is deterministic even when `rope_rescale_coords` is `Some(2.0)`.
    let eval = model.valid();
    let (sin, cos) = eval.rope_embed.forward(2, 3);
    let (sin2, _) = eval.rope_embed.forward(2, 3);
    assert_eq!(sin.to_data(), sin2.into_data());
    // First patch center (-1/2, -2/3), with periods 1 and 10 in each axis.
    let expected = [-0.5_f32, -0.05, -2.0 / 3.0, -2.0 / 30.0];
    let row = sin
        .clone()
        .select_dim::<1>(0, 0)
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    for (i, actual) in row.iter().enumerate() {
        assert!((actual - (expected[i % 4] * std::f32::consts::TAU).sin()).abs() < 1e-6);
    }
    let tokens = Tensor::ones([1, 6, 8], &Device::flex());
    let output = eval.blocks[0].attn.forward(tokens, Some(&(sin, cos)));
    assert_eq!(output.dims(), [1, 6, 8]);
}

#[test]
fn current_mlp_configs_preserve_upstream_widths_after_serialization() {
    for (ratio, width) in [(2.1, 16), (0.1, 8)] {
        let config = DinoVisionTransformerConfig::new(2, 8, 0, 1, 2, ratio);
        let json = config_to_json(&config);
        let config = DinoVisionTransformerConfig::load_binary(json.as_bytes()).unwrap();
        let model = config.init(&Device::flex());
        assert!(model.storage_tokens.is_none());
        let FeedForward::Mlp(mlp) = &model.blocks[0].mlp else {
            panic!("expected GELU MLP")
        };
        assert_eq!(mlp.fc1.weight.lazy_shape().as_slice(), &[8, width]);
        assert_eq!(mlp.fc2.weight.lazy_shape().as_slice(), &[width, 8]);
    }
}

#[test]
fn forward_features_splits_tokens_and_reshapes_patch_grid() {
    let device = Device::flex();
    let model = DinoVisionTransformerConfig::new(2, 8, 2, 2, 2, 2.0).init(&device);
    let images = Tensor::arange(0..2 * 3 * 4 * 6, &device)
        .float()
        .reshape([2, 3, 4, 6]);

    let forward = model.forward(images.clone(), None);
    let cls = model.forward_cls(images.clone(), None);
    let features = model.forward_features(images, None);

    assert_eq!(features.patch_grid, [2, 3]);
    assert_eq!(features.cls_token.dims(), [2, 8]);
    assert_eq!(
        features.storage_tokens.as_ref().map(Tensor::dims),
        Some([2, 2, 8])
    );
    assert_eq!(features.patch_tokens.dims(), [2, 6, 8]);
    assert_eq!(features.prenorm.dims(), [2, 9, 8]);

    assert_eq!(features.cls_token.clone().into_data(), cls.into_data());
    assert_eq!(
        features.cls_token.clone().into_data(),
        forward.clone().select_dim::<2>(1, 0).into_data()
    );
    assert_eq!(
        features.storage_tokens.as_ref().unwrap().clone().into_data(),
        forward.clone().narrow(1, 1, 2).into_data()
    );
    assert_eq!(
        features.patch_tokens.clone().into_data(),
        forward.clone().narrow(1, 3, 6).into_data()
    );
    assert_eq!(
        model.norm.forward(features.prenorm.clone()).into_data(),
        forward.into_data()
    );

    let grid = features.patch_tokens_2d();
    assert_eq!(grid.dims(), [2, 8, 2, 3]);
    let seq_data = features
        .patch_tokens
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    let grid_data = grid.into_data().try_into_vec::<f32>().unwrap();
    for b in 0..2 {
        for r in 0..2 {
            for c in 0..3 {
                let p = r * 3 + c;
                for d in 0..8 {
                    let seq_val = seq_data[(b * 6 + p) * 8 + d];
                    let grid_val = grid_data[((b * 8 + d) * 2 + r) * 3 + c];
                    assert_eq!(grid_val, seq_val);
                }
            }
        }
    }

    // Without storage tokens, `storage_tokens` is `None`.
    let no_storage = DinoVisionTransformerConfig::new(2, 8, 0, 1, 2, 2.0).init(&device);
    let features = no_storage.forward_features(Tensor::zeros([1, 3, 4, 4], &device), None);
    assert!(features.storage_tokens.is_none());
    assert_eq!(features.patch_grid, [2, 2]);
    assert_eq!(features.patch_tokens_2d().dims(), [1, 8, 2, 2]);
}

#[test]
fn get_intermediate_layers_supports_last_indices_norm_and_grid_reshape() {
    let device = Device::flex();
    let mut model = DinoVisionTransformerConfig::new(2, 8, 2, 4, 2, 2.0).init(&device);
    for block in &mut model.blocks {
        block.ls1.gamma = Initializer::Ones.init([8], &device);
        block.ls2.gamma = Initializer::Ones.init([8], &device);
    }
    let images = (Tensor::arange(0..2 * 3 * 4 * 6, &device).float() / 144.0).reshape([2, 3, 4, 6]);

    assert!(
        model
            .get_intermediate_layers(images.clone(), LayerSelection::Last(0), true)
            .is_empty()
    );
    assert!(
        model
            .get_intermediate_layers(images.clone(), LayerSelection::Indices(&[]), true)
            .is_empty()
    );

    let features = model.forward_features(images.clone(), None);
    let last_three = model.get_intermediate_layers(images.clone(), LayerSelection::Last(3), true);
    assert_eq!(last_three.len(), 3);

    // Final intermediate layer matches `forward_features`.
    let final_layer = &last_three[2];
    assert_eq!(final_layer.patch_grid, [2, 3]);
    assert_eq!(
        final_layer.cls_token.clone().into_data(),
        features.cls_token.clone().into_data()
    );
    assert_eq!(
        final_layer
            .storage_tokens
            .as_ref()
            .unwrap()
            .clone()
            .into_data(),
        features.storage_tokens.as_ref().unwrap().clone().into_data()
    );
    assert_eq!(
        final_layer.patch_tokens.clone().into_data(),
        features.patch_tokens.clone().into_data()
    );
    assert_eq!(
        final_layer.patch_tokens_2d().into_data(),
        features.patch_tokens_2d().into_data()
    );

    // Explicit indices `&[1, 3]` (and unsorted `&[3, 1]`) return blocks 1 and 3 in ascending order.
    let indexed =
        model.get_intermediate_layers(images.clone(), LayerSelection::Indices(&[1, 3]), true);
    let unsorted =
        model.get_intermediate_layers(images.clone(), LayerSelection::Indices(&[3, 1]), true);
    assert_eq!(indexed.len(), 2);
    assert_eq!(
        indexed[0].patch_tokens.clone().into_data(),
        last_three[0].patch_tokens.clone().into_data()
    );
    assert_eq!(
        indexed[1].patch_tokens.clone().into_data(),
        last_three[2].patch_tokens.clone().into_data()
    );
    assert_eq!(
        unsorted[0].patch_tokens.clone().into_data(),
        indexed[0].patch_tokens.clone().into_data()
    );
    assert_eq!(
        unsorted[1].patch_tokens.clone().into_data(),
        indexed[1].patch_tokens.clone().into_data()
    );
    assert_ne!(
        indexed[0].patch_tokens.clone().into_data(),
        indexed[1].patch_tokens.clone().into_data()
    );

    // `norm = false` returns raw unnormalized outputs matching `features.prenorm`.
    let raw = model.get_intermediate_layers(images, LayerSelection::Last(1), false);
    assert_eq!(raw.len(), 1);
    assert_eq!(
        raw[0].cls_token.clone().into_data(),
        features.prenorm.clone().select_dim::<2>(1, 0).into_data()
    );
    assert_eq!(
        raw[0].storage_tokens.as_ref().unwrap().clone().into_data(),
        features.prenorm.clone().narrow(1, 1, 2).into_data()
    );
    assert_eq!(
        raw[0].patch_tokens.clone().into_data(),
        features.prenorm.narrow(1, 3, 6).into_data()
    );
}

#[test]
#[should_panic]
fn get_intermediate_layers_panics_on_duplicate_index() {
    let device = Device::flex();
    let model = DinoVisionTransformerConfig::new(2, 8, 0, 2, 2, 2.0).init(&device);
    let images = Tensor::zeros([1, 3, 4, 4], &device);
    let _ = model.get_intermediate_layers(images, LayerSelection::Indices(&[1, 1]), true);
}

#[test]
#[should_panic]
fn get_intermediate_layers_panics_on_out_of_range_index() {
    let device = Device::flex();
    let model = DinoVisionTransformerConfig::new(2, 8, 0, 2, 2, 2.0).init(&device);
    let images = Tensor::zeros([1, 3, 4, 4], &device);
    let _ = model.get_intermediate_layers(images, LayerSelection::Indices(&[2]), true);
}

#[test]
#[should_panic]
fn get_intermediate_layers_panics_when_last_exceeds_depth() {
    let device = Device::flex();
    let model = DinoVisionTransformerConfig::new(2, 8, 0, 2, 2, 2.0).init(&device);
    let images = Tensor::zeros([1, 3, 4, 4], &device);
    let _ = model.get_intermediate_layers(images, LayerSelection::Last(3), true);
}

#[test]
fn qkv_lora_zero_init_k_slice_grads_distinct_ids_and_materialize() {
    let device = Device::flex().autodiff();

    // Exact adapter delta check: Q scaled, K identically zero, V scaled.
    let manual = QkvLoraAdapter {
        a_q: Param::from_tensor(Tensor::ones([4, 2], &device)),
        b_q: Param::from_tensor(Tensor::ones([2, 4], &device)),
        a_v: Param::from_tensor(Tensor::full([4, 2], 2.0, &device)),
        b_v: Param::from_tensor(Tensor::ones([2, 4], &device)),
        scale: 2.0,
    };
    let delta = manual.delta();
    assert_eq!(delta.dims(), [4, 12]);
    let delta_vec = delta.into_data().try_into_vec::<f32>().unwrap();
    for row in 0..4 {
        let base = row * 12;
        assert_eq!(&delta_vec[base..base + 4], &[4.0; 4]);
        assert_eq!(&delta_vec[base + 4..base + 8], &[0.0; 4]);
        assert_eq!(&delta_vec[base + 8..base + 12], &[8.0; 4]);
    }

    // End-to-end model check with `apply_reparameterization(QkvLora::new(2, 4.0))`.
    let mut base_model = DinoVisionTransformerConfig::new(2, 8, 1, 2, 2, 2.0).init(&device);
    for block in &mut base_model.blocks {
        block.ls1.gamma = Initializer::Ones.init([8], &device);
        block.ls2.gamma = Initializer::Ones.init([8], &device);
    }
    let x = (Tensor::arange(0..72, &device).float() / 72.0).reshape([1, 3, 4, 6]);
    let x_valid = x.clone().without_autodiff();
    let baseline = base_model.valid().forward(x_valid.clone(), None);

    let model = base_model
        .freeze()
        .apply_reparameterization(QkvLora::new(2, 4.0));

    // Initial delta is zero -> forward matches unadapted baseline exactly.
    model
        .valid()
        .forward(x_valid.clone(), None)
        .into_data()
        .assert_approx_eq::<f32>(&baseline.clone().into_data(), Tolerance::default());

    assert!(!model.mask_token.is_require_grad());
    let mut adapter_ids = BTreeSet::<ParamId>::new();
    let mut base_ids = BTreeSet::<ParamId>::new();
    for block in &model.blocks {
        let weight = &block.attn.qkv.linear.weight;
        assert!(!weight.base().is_require_grad());
        assert!(block.attn.proj.weight.reparameterization::<QkvLoraAdapter>().is_none());
        let adapter = weight
            .reparameterization::<QkvLoraAdapter>()
            .expect("QkvLoraAdapter should be attached to qkv weight");
        assert_eq!(adapter.scale, 2.0);
        assert_eq!(adapter.delta().dims(), [8, 24]);
        assert_eq!(
            adapter.delta().into_data().try_into_vec::<f32>().unwrap(),
            vec![0.0_f32; 8 * 24]
        );
        base_ids.insert(weight.id);
        for id in [adapter.a_q.id, adapter.b_q.id, adapter.a_v.id, adapter.b_v.id] {
            assert!(adapter_ids.insert(id), "duplicate QkvLora ParamId");
        }
    }
    assert_eq!(adapter_ids.len(), 8);
    assert!(adapter_ids.is_disjoint(&base_ids));

    // Backward produces gradients ONLY on QkvLora factors, not frozen bases.
    let grads = model
        .forward_cls(x.clone(), None)
        .select_dim::<1>(1, 0)
        .sum()
        .backward();
    assert!(model.mask_token.grad(&grads).is_none());
    for block in &model.blocks {
        assert!(block.attn.qkv.linear.weight.base().grad(&grads).is_none());
        assert!(block.attn.proj.weight.grad(&grads).is_none());
        let adapter = block
            .attn
            .qkv
            .linear
            .weight
            .reparameterization::<QkvLoraAdapter>()
            .unwrap();
        assert!(adapter.a_q.val().grad(&grads).is_some());
        assert!(adapter.b_q.val().grad(&grads).is_some());
        assert!(adapter.a_v.val().grad(&grads).is_some());
        assert!(adapter.b_v.val().grad(&grads).is_some());
    }

    // Take an SGD step so B becomes non-zero, then verify K slice remains 0 and materialize matches.
    let mut optim = SgdConfig::new().init();
    let grad_params = GradientsParams::from_grads(grads, &model);
    assert_eq!(grad_params.len(), 8);
    let model = optim.step(0.5, model, grad_params);

    let mut any_qv_nonzero = false;
    for block in &model.blocks {
        let adapter = block
            .attn
            .qkv
            .linear
            .weight
            .reparameterization::<QkvLoraAdapter>()
            .unwrap();
        let d = adapter.delta().into_data().try_into_vec::<f32>().unwrap();
        for row in 0..8 {
            let offset = row * 24;
            if d[offset..offset + 8].iter().any(|v| v.abs() > 1e-6)
                || d[offset + 16..offset + 24].iter().any(|v| v.abs() > 1e-6)
            {
                any_qv_nonzero = true;
            }
            assert!(
                d[offset + 8..offset + 16].iter().all(|v| *v == 0.0),
                "K slice in QkvLora delta must remain zero"
            );
        }
    }
    assert!(any_qv_nonzero, "expected Q/V delta to become non-zero after step");

    let before_merge = model.valid().forward(x_valid.clone(), None);
    assert_ne!(before_merge.clone().into_data(), baseline.into_data());

    let merged = model.valid().materialize();
    for block in &merged.blocks {
        assert!(
            block
                .attn
                .qkv
                .linear
                .weight
                .reparameterization::<QkvLoraAdapter>()
                .is_none()
        );
    }
    merged
        .forward(x_valid, None)
        .into_data()
        .assert_approx_eq::<f32>(&before_merge.into_data(), Tolerance::default());
}

#[test]
fn native_burn_lora_param_groups_target_mlp_and_swiglu_blocks() {
    let device = Device::flex().autodiff();
    let x = Tensor::arange(0..48, &device).float().reshape([1, 3, 4, 4]);
    let x_valid = x.clone().without_autodiff();

    for ffn_layer in [FfnConfig::Mlp, FfnConfig::SwiGlu { align_to: 8 }] {
        let mut base = DinoVisionTransformerConfig::new(2, 8, 1, 2, 2, 2.0)
            .with_ffn_layer(ffn_layer)
            .init(&device);
        for block in &mut base.blocks {
            block.ls1.gamma = Initializer::Ones.init([8], &device);
            block.ls2.gamma = Initializer::Ones.init([8], &device);
        }

        // `qkv_weights()` targets only `attn.qkv.linear.weight`.
        let qkv_only = base
            .clone()
            .freeze()
            .apply_lora(Lora::new(2, 4.0).set_param_group(qkv_weights()));
        assert!(qkv_only.patch_embed.proj.weight.adapter().is_none());
        for block in &qkv_only.blocks {
            assert!(block.attn.qkv.linear.weight.adapter().is_some());
            assert!(block.attn.proj.weight.adapter().is_none());
            match &block.mlp {
                FeedForward::Mlp(mlp) => {
                    assert!(mlp.fc1.weight.adapter().is_none());
                    assert!(mlp.fc2.weight.adapter().is_none());
                }
                FeedForward::SwiGlu(mlp) => {
                    assert!(mlp.w1.weight.adapter().is_none());
                    assert!(mlp.w2.weight.adapter().is_none());
                    assert!(mlp.w3.weight.adapter().is_none());
                }
            }
        }

        // `attention_weights()` targets `attn.qkv.linear.weight` and `attn.proj.weight`.
        let attn_only = base
            .clone()
            .freeze()
            .apply_lora(Lora::new(2, 4.0).set_param_group(attention_weights()));
        assert!(attn_only.patch_embed.proj.weight.adapter().is_none());
        for block in &attn_only.blocks {
            assert!(block.attn.qkv.linear.weight.adapter().is_some());
            assert!(block.attn.proj.weight.adapter().is_some());
            match &block.mlp {
                FeedForward::Mlp(mlp) => {
                    assert!(mlp.fc1.weight.adapter().is_none());
                    assert!(mlp.fc2.weight.adapter().is_none());
                }
                FeedForward::SwiGlu(mlp) => {
                    assert!(mlp.w1.weight.adapter().is_none());
                    assert!(mlp.w2.weight.adapter().is_none());
                    assert!(mlp.w3.weight.adapter().is_none());
                }
            }
        }

        // `mlp_weights()` targets all feed-forward linear weights for both Mlp and SwiGlu.
        let mlp_only = base
            .clone()
            .freeze()
            .apply_lora(Lora::new(2, 4.0).set_param_group(mlp_weights()));
        assert!(mlp_only.patch_embed.proj.weight.adapter().is_none());
        for block in &mlp_only.blocks {
            assert!(block.attn.qkv.linear.weight.adapter().is_none());
            assert!(block.attn.proj.weight.adapter().is_none());
            match &block.mlp {
                FeedForward::Mlp(mlp) => {
                    assert!(mlp.fc1.weight.adapter().is_some());
                    assert!(mlp.fc2.weight.adapter().is_some());
                }
                FeedForward::SwiGlu(mlp) => {
                    assert!(mlp.w1.weight.adapter().is_some());
                    assert!(mlp.w2.weight.adapter().is_some());
                    assert!(mlp.w3.weight.adapter().is_some());
                }
            }
        }

        // `all_linear_weights()` targets attention + MLP linear weights and trains cleanly.
        let baseline = base.valid().forward(x_valid.clone(), None);
        let all = base
            .freeze()
            .apply_lora(Lora::new(2, 4.0).set_param_group(all_linear_weights()));
        assert!(all.patch_embed.proj.weight.adapter().is_none());
        let grads = all
            .forward_cls(x.clone(), None)
            .select_dim::<1>(1, 0)
            .sum()
            .backward();
        for block in &all.blocks {
            let qkv_adapter = block.attn.qkv.linear.weight.adapter().unwrap();
            let proj_adapter = block.attn.proj.weight.adapter().unwrap();
            assert!(block.attn.qkv.linear.weight.base().grad(&grads).is_none());
            assert!(block.attn.proj.weight.base().grad(&grads).is_none());
            assert!(qkv_adapter.b.val().grad(&grads).is_some());
            assert!(proj_adapter.b.val().grad(&grads).is_some());
            match &block.mlp {
                FeedForward::Mlp(mlp) => {
                    assert!(mlp.fc1.weight.adapter().unwrap().b.val().grad(&grads).is_some());
                    assert!(mlp.fc2.weight.adapter().unwrap().b.val().grad(&grads).is_some());
                    assert!(mlp.fc1.weight.base().grad(&grads).is_none());
                }
                FeedForward::SwiGlu(mlp) => {
                    assert!(mlp.w1.weight.adapter().unwrap().b.val().grad(&grads).is_some());
                    assert!(mlp.w2.weight.adapter().unwrap().b.val().grad(&grads).is_some());
                    assert!(mlp.w3.weight.adapter().unwrap().b.val().grad(&grads).is_some());
                    assert!(mlp.w1.weight.base().grad(&grads).is_none());
                }
            }
        }

        let mut optim = SgdConfig::new().init();
        let grad_params = GradientsParams::from_grads(grads, &all);
        let all = optim.step(0.5, all, grad_params);

        let pre_merge = all.valid().forward(x_valid.clone(), None);
        assert_ne!(pre_merge.clone().into_data(), baseline.into_data());
        let merged = all.valid().materialize();
        assert!(merged.blocks[0].attn.qkv.linear.weight.adapter().is_none());
        merged
            .forward(x_valid.clone(), None)
            .into_data()
            .assert_approx_eq::<f32>(&pre_merge.into_data(), Tolerance::default());
    }
}

#[test]
#[should_panic(expected = "RoPE grid dimensions must be positive")]
fn rope_panics_on_zero_grid_dimension() {
    let device = Device::flex();
    let rope = burn_dinov3::model::RopePositionEmbedding::new(8, 2, 100.0, &device);
    let _ = rope.forward(0, 2);
}

#[test]
fn apply_qlora_works_with_default_and_scoped_quantizers() {
    let device = Device::flex().autodiff();
    let x = Tensor::arange(0..48, &device).float().reshape([1, 3, 4, 4]) / 48.0;
    let x_valid = x.clone().without_autodiff();
    let mask = Tensor::<2, Bool>::from_data([[false, true, false, true]], &device);
    let mask_valid = Tensor::<2, Bool>::from_data([[false, true, false, true]], &Device::flex());
    let scheme = device
        .settings()
        .quantization
        .scheme
        .with_value(QuantValue::Q8S);

    for scoped in [false, true] {
        let mut base = DinoVisionTransformerConfig::new(2, 8, 1, 1, 2, 2.0).init(&device);
        base.mask_token =
            Param::from_tensor(Tensor::arange(1..9, &device).float().reshape([1, 8]) / 8.0);
        let mut quantizer = Quantizer::new(Calibration::MinMax, scheme);
        if scoped {
            quantizer.set_param_group(attention_weights());
        }
        let lora = Lora::new(2, 4.0).set_param_group(attention_weights());
        let model = base.freeze().apply_qlora(QLora::new(lora, quantizer));

        assert!(matches!(
            model.blocks[0].attn.qkv.linear.weight.base().dtype(),
            DType::QFloat(_)
        ));
        if scoped {
            assert_eq!(model.rope_embed.periods.val().dtype(), DType::F32);
            assert_eq!(model.mask_token.val().dtype(), DType::F32);
            assert_eq!(
                model.blocks[0]
                    .attn
                    .qkv
                    .linear
                    .bias
                    .as_ref()
                    .unwrap()
                    .val()
                    .dtype(),
                DType::F32
            );
        } else {
            assert!(matches!(model.mask_token.val().dtype(), DType::QFloat(_)));
            assert!(matches!(
                model.blocks[0]
                    .attn
                    .qkv
                    .linear
                    .bias
                    .as_ref()
                    .unwrap()
                    .val()
                    .dtype(),
                DType::QFloat(_)
            ));
        }

        let masked_train = model.forward(x.clone(), Some(&mask));
        assert_eq!(masked_train.dims(), [1, 6, 8]);
        assert_eq!(masked_train.dtype(), DType::F32);

        let grads = model
            .forward_cls(x.clone(), None)
            .select_dim::<1>(1, 0)
            .sum()
            .backward();
        let qkv_adapter = model.blocks[0].attn.qkv.linear.weight.adapter().unwrap();
        assert!(qkv_adapter.a.val().grad(&grads).is_some());
        assert!(qkv_adapter.b.val().grad(&grads).is_some());

        let mut optim = SgdConfig::new().init();
        let grad_params = GradientsParams::from_grads(grads, &model);
        let model = optim.step(0.5, model, grad_params);

        let before_merge = model.valid().forward(x_valid.clone(), None);
        assert_eq!(before_merge.dtype(), DType::F32);
        let before_merge_masked = model.valid().forward(x_valid.clone(), Some(&mask_valid));
        assert_eq!(before_merge_masked.dims(), [1, 6, 8]);
        assert_eq!(before_merge_masked.dtype(), DType::F32);
        assert_ne!(
            before_merge_masked.clone().into_data(),
            before_merge.clone().into_data()
        );
        let merged = model.valid().materialize();
        assert!(merged.blocks[0].attn.qkv.linear.weight.adapter().is_none());
        merged
            .forward(x_valid.clone(), None)
            .into_data()
            .assert_approx_eq::<f32>(&before_merge.into_data(), Tolerance::absolute(1e-4));
        merged
            .forward(x_valid.clone(), Some(&mask_valid))
            .into_data()
            .assert_approx_eq::<f32>(&before_merge_masked.into_data(), Tolerance::absolute(1e-4));
    }
}

#[test]
fn qkv_lora_f16_adapter_on_f32_base_preserves_base_dtype() {
    let device = Device::flex().autodiff();
    let mut base = DinoVisionTransformerConfig::new(2, 8, 1, 1, 2, 2.0).init(&device);
    for block in &mut base.blocks {
        block.ls1.gamma = Initializer::Ones.init([8], &device);
        block.ls2.gamma = Initializer::Ones.init([8], &device);
    }
    let x = Tensor::arange(0..48, &device).float().reshape([1, 3, 4, 4]) / 48.0;
    let x_valid = x.clone().without_autodiff();
    let baseline = base.valid().forward(x_valid.clone(), None);

    let model = base
        .freeze()
        .apply_reparameterization(QkvLora::new(2, 4.0).set_dtype(FloatDType::F16));

    assert_eq!(model.blocks[0].attn.qkv.linear.weight.base().dtype(), DType::F32);
    let adapter = model.blocks[0]
        .attn
        .qkv
        .linear
        .weight
        .reparameterization::<QkvLoraAdapter>()
        .unwrap();
    assert_eq!(adapter.a_q.val().dtype(), DType::F16);
    assert_eq!(adapter.b_q.val().dtype(), DType::F16);
    assert_eq!(adapter.a_v.val().dtype(), DType::F16);
    assert_eq!(adapter.b_v.val().dtype(), DType::F16);

    let out = model.forward_cls(x.clone(), None);
    assert_eq!(out.dtype(), DType::F32);

    let grads = out.select_dim::<1>(1, 0).sum().backward();
    assert!(model.blocks[0].attn.qkv.linear.weight.base().grad(&grads).is_none());
    assert!(adapter.a_q.val().grad(&grads).is_some());
    assert!(adapter.b_q.val().grad(&grads).is_some());
    assert!(adapter.a_v.val().grad(&grads).is_some());
    assert!(adapter.b_v.val().grad(&grads).is_some());

    let mut optim = SgdConfig::new().init();
    let grad_params = GradientsParams::from_grads(grads, &model);
    let model = optim.step(0.5, model, grad_params);

    let before_merge = model.valid().forward(x_valid.clone(), None);
    assert_eq!(before_merge.dtype(), DType::F32);
    assert_ne!(before_merge.clone().into_data(), baseline.into_data());

    let merged = model.valid().materialize();
    assert_eq!(
        merged.blocks[0].attn.qkv.linear.weight.val().dtype(),
        DType::F32
    );
    let after_merge = merged.forward(x_valid, None);
    assert_eq!(after_merge.dtype(), DType::F32);
    after_merge
        .into_data()
        .assert_approx_eq::<f32>(&before_merge.into_data(), Tolerance::absolute(1e-4));
}

#[test]
fn qkv_lora_adapter_round_trips_across_record_and_stores() {
    use burn::store::{BurnpackStore, ModuleSnapshot, SafetensorsStore};

    let device = Device::flex().autodiff();
    let x = Tensor::arange(0..48, &device).float().reshape([1, 3, 4, 4]) / 48.0;
    let x_valid = x.clone().without_autodiff();
    let config = DinoVisionTransformerConfig::new(2, 8, 1, 2, 2, 2.0);
    let mut base = config.init(&device);
    for block in &mut base.blocks {
        block.ls1.gamma = Initializer::Ones.init([8], &device);
        block.ls2.gamma = Initializer::Ones.init([8], &device);
    }
    let baseline = base.valid().forward(x_valid.clone(), None);

    let trained = {
        let model = base
            .clone()
            .freeze()
            .apply_reparameterization(QkvLora::new(2, 4.0));
        let grads = model
            .forward_cls(x.clone(), None)
            .select_dim::<1>(1, 0)
            .sum()
            .backward();
        let mut optim = SgdConfig::new().init();
        let grad_params = GradientsParams::from_grads(grads, &model);
        optim.step(0.5, model, grad_params).valid()
    };

    let expected = trained.forward(x_valid.clone(), None);
    assert_ne!(expected.clone().into_data(), baseline.into_data());

    let eval_device = Device::flex();
    let fresh_adapted = || {
        config
            .init(&eval_device)
            .freeze()
            .apply_reparameterization(QkvLora::new(2, 4.0))
    };

    // 1. ModuleRecord round-trip
    let via_record = fresh_adapted().load_record(trained.clone().into_record());
    via_record
        .forward(x_valid.clone(), None)
        .into_data()
        .assert_approx_eq::<f32>(&expected.clone().into_data(), Tolerance::default());

    // 2. BurnpackStore round-trip
    let mut bpk_save = BurnpackStore::from_bytes(None);
    trained.save_into(&mut bpk_save).unwrap();
    let bpk_bytes = bpk_save.get_bytes().unwrap();
    let mut bpk_load = BurnpackStore::from_bytes(Some(bpk_bytes));
    let mut via_bpk = fresh_adapted();
    let bpk_res = via_bpk.load_from(&mut bpk_load).unwrap();
    assert!(
        bpk_res.missing.is_empty() && bpk_res.unused.is_empty() && bpk_res.errors.is_empty(),
        "{bpk_res}"
    );
    via_bpk
        .forward(x_valid.clone(), None)
        .into_data()
        .assert_approx_eq::<f32>(&expected.clone().into_data(), Tolerance::default());

    // 3. SafetensorsStore round-trip
    let mut st_save = SafetensorsStore::from_bytes(None);
    trained.save_into(&mut st_save).unwrap();
    let st_bytes = st_save.get_bytes().unwrap();
    let mut st_load = SafetensorsStore::from_bytes(Some(st_bytes));
    let mut via_st = fresh_adapted();
    let st_res = via_st.load_from(&mut st_load).unwrap();
    assert!(
        st_res.missing.is_empty() && st_res.unused.is_empty() && st_res.errors.is_empty(),
        "{st_res}"
    );
    via_st
        .forward(x_valid, None)
        .into_data()
        .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::default());
}

#[test]
fn mixed_precision_f16_forward_and_qkv_lora_backward_keeps_rope_f32() {
    struct CastNonRope {
        dtype: FloatDType,
        path: Vec<String>,
    }

    impl ModuleMapper for CastNonRope {
        fn enter_module(&mut self, name: &str, _container_type: &str) {
            self.path.push(name.to_string());
        }

        fn exit_module(&mut self, _name: &str, _container_type: &str) {
            self.path.pop();
        }

        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            if self.path.join(".") == "rope_embed.periods" {
                return param;
            }
            let dtype = self.dtype;
            param.map(|tensor| tensor.detach().cast(dtype))
        }
    }

    let device = Device::flex().autodiff();
    let model = DinoVisionTransformerConfig::new(2, 8, 1, 2, 2, 2.0)
        .init(&device)
        .map(&mut CastNonRope {
            dtype: FloatDType::F16,
            path: Vec::new(),
        })
        .freeze()
        .apply_reparameterization(QkvLora::new(2, 4.0));

    assert_eq!(model.rope_embed.periods.val().dtype(), DType::F32);
    for block in &model.blocks {
        assert_eq!(block.attn.qkv.linear.weight.base().dtype(), DType::F16);
        let adapter = block
            .attn
            .qkv
            .linear
            .weight
            .reparameterization::<QkvLoraAdapter>()
            .unwrap();
        assert_eq!(adapter.a_q.val().dtype(), DType::F16);
        assert_eq!(adapter.b_q.val().dtype(), DType::F16);
        assert_eq!(adapter.a_v.val().dtype(), DType::F16);
        assert_eq!(adapter.b_v.val().dtype(), DType::F16);
    }

    let x = (Tensor::arange(0..72, &device).float() / 72.0)
        .reshape([1, 3, 4, 6])
        .cast(FloatDType::F16);
    let tokens = model.forward(x.clone(), None);
    assert_eq!(tokens.dims(), [1, 8, 8]);
    assert_eq!(tokens.dtype(), DType::F16);
    assert_eq!(model.rope_embed.periods.val().dtype(), DType::F32);

    let grads = tokens.cast(FloatDType::F32).sum().backward();
    for block in &model.blocks {
        assert!(block.attn.qkv.linear.weight.base().grad(&grads).is_none());
        let adapter = block
            .attn
            .qkv
            .linear
            .weight
            .reparameterization::<QkvLoraAdapter>()
            .unwrap();
        assert!(adapter.a_q.val().grad(&grads).is_some());
        assert!(adapter.b_q.val().grad(&grads).is_some());
        assert!(adapter.a_v.val().grad(&grads).is_some());
        assert!(adapter.b_v.val().grad(&grads).is_some());
    }

    let x_valid = x.without_autodiff();
    let expected = model.valid().forward(x_valid.clone(), None);
    let merged = model.valid().materialize();
    assert_eq!(merged.blocks[0].attn.qkv.linear.weight.val().dtype(), DType::F16);
    let actual = merged.forward(x_valid, None);
    assert_eq!(actual.dtype(), DType::F16);
    actual
        .cast(FloatDType::F32)
        .into_data()
        .assert_approx_eq::<f32>(
            &expected.cast(FloatDType::F32).into_data(),
            Tolerance::absolute(1e-2),
        );
}

#[test]
fn pretrain_normalization_exact_math_and_dtype_preservation() {
    assert_eq!(PretrainNormalization::Lvd1689m.mean(), LVD1689M_MEAN);
    assert_eq!(PretrainNormalization::Lvd1689m.std(), LVD1689M_STD);
    assert_eq!(PretrainNormalization::Sat493m.mean(), SAT493M_MEAN);
    assert_eq!(PretrainNormalization::Sat493m.std(), SAT493M_STD);

    let device = Device::flex();
    let raw = Tensor::arange(0..2 * 3 * 2 * 2, &device)
        .float()
        .reshape([2, 3, 2, 2])
        / 24.0;
    let raw_vals = raw.clone().into_data().try_into_vec::<f32>().unwrap();

    for norm in [
        PretrainNormalization::Lvd1689m,
        PretrainNormalization::Sat493m,
    ] {
        let out_f32 = norm.normalize(raw.clone());
        assert_eq!(out_f32.dims(), [2, 3, 2, 2]);
        assert_eq!(out_f32.dtype(), DType::F32);
        let actual = out_f32.into_data().try_into_vec::<f32>().unwrap();
        let mean = norm.mean();
        let std = norm.std();
        for b in 0..2 {
            for c in 0..3 {
                for hw in 0..4 {
                    let idx = (b * 3 + c) * 4 + hw;
                    let expected = (raw_vals[idx] - mean[c]) / std[c];
                    assert!(
                        (actual[idx] - expected).abs() < 1e-5,
                        "mismatch at {idx}: {} vs {expected}",
                        actual[idx]
                    );
                }
            }
        }

        // Dtype preservation for F16 input.
        let out_f16 = norm.normalize(raw.clone().cast(FloatDType::F16));
        assert_eq!(out_f16.dtype(), DType::F16);
        let actual_f16 = out_f16
            .cast(FloatDType::F32)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        for (a, b) in actual_f16.iter().zip(&actual) {
            assert!((a - b).abs() < 2e-2, "f16 mismatch: {a} vs {b}");
        }
    }
}

#[test]
#[should_panic]
fn pretrain_normalization_panics_on_non_rgb_channels() {
    let device = Device::flex();
    let _ = PretrainNormalization::Lvd1689m.normalize(Tensor::zeros([1, 4, 2, 2], &device));
}

#[test]
fn meta_qkv_key_remap_matches_upstream_qkv_keys() {
    assert_eq!(
        META_QKV_KEY_REMAP,
        (r"\.attn\.qkv\.(weight|bias)$", ".attn.qkv.linear.$1")
    );
}

#[cfg(feature = "pytorch")]
mod pytorch_tests {
    use std::{
        fs,
        path::{Path, PathBuf},
        sync::atomic::{AtomicUsize, Ordering},
    };

    use burn::{
        module::Param,
        store::{ApplyResult, BurnToPyTorchAdapter, ModuleSnapshot, bridge},
        tensor::{DType, Device, Tensor, Tolerance},
    };
    use burn_dinov3::{DinoVisionTransformerConfig, MetaLoadError, meta_pytorch_store};

    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str) -> Self {
            let dir = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(Path::to_path_buf))
                .expect("test binary parent directory");
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("burn_dinov3_test_{}_{}_{name}", std::process::id(), id));
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    fn write_stored_zip(path: &Path, entries: &[(&str, &[u8])]) {
        let mut buf = Vec::new();
        let mut central = Vec::new();

        for (name, data) in entries {
            let offset = buf.len() as u32;
            let name_bytes = name.as_bytes();
            let crc = crc32(data);
            let size = data.len() as u32;

            // Local file header
            buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            buf.extend_from_slice(&20u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes()); // stored
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&crc.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(name_bytes);
            buf.extend_from_slice(data);

            // Central directory entry
            central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&size.to_le_bytes());
            central.extend_from_slice(&size.to_le_bytes());
            central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name_bytes);
        }

        let central_offset = buf.len() as u32;
        let central_size = central.len() as u32;
        buf.extend_from_slice(&central);

        // End of central directory
        let count = entries.len() as u16;
        buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        buf.extend_from_slice(&central_size.to_le_bytes());
        buf.extend_from_slice(&central_offset.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());

        fs::write(path, buf).unwrap();
    }

    fn push_binunicode(pkl: &mut Vec<u8>, s: &str) {
        pkl.push(b'X');
        pkl.extend_from_slice(&(s.len() as u32).to_le_bytes());
        pkl.extend_from_slice(s.as_bytes());
    }

    fn push_binint(pkl: &mut Vec<u8>, val: usize) {
        pkl.push(b'J');
        pkl.extend_from_slice(&(val as i32).to_le_bytes());
    }

    fn write_pytorch_pth(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
        let mut pkl = Vec::new();
        pkl.extend_from_slice(&[0x80, 0x02]); // PROTO 2
        pkl.push(b'}'); // EMPTY_DICT
        pkl.push(b'('); // MARK

        let mut storage_entries: Vec<(String, &[u8])> = Vec::with_capacity(tensors.len());
        for (idx, (name, storage_type, shape, bytes)) in tensors.iter().enumerate() {
            let numel: usize = shape.iter().product();
            let mut strides = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
            let key = idx.to_string();

            push_binunicode(&mut pkl, name);
            pkl.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n");
            pkl.push(b'(');
            // Persistent storage ID tuple
            pkl.push(b'(');
            push_binunicode(&mut pkl, "storage");
            pkl.extend_from_slice(format!("ctorch\n{storage_type}\n").as_bytes());
            push_binunicode(&mut pkl, &key);
            push_binunicode(&mut pkl, "cpu");
            push_binint(&mut pkl, numel);
            pkl.push(b't');
            pkl.push(b'Q'); // BINPERSID
            // storage_offset = 0
            pkl.extend_from_slice(&[b'K', 0]);
            // size tuple
            pkl.push(b'(');
            for &dim in shape {
                push_binint(&mut pkl, dim);
            }
            pkl.push(b't');
            // stride tuple
            pkl.push(b'(');
            for &stride in &strides {
                push_binint(&mut pkl, stride);
            }
            pkl.push(b't');
            // requires_grad = False
            pkl.push(0x89);
            // backward_hooks = OrderedDict()
            pkl.extend_from_slice(b"ccollections\nOrderedDict\n)R");
            pkl.push(b't');
            pkl.push(b'R');

            storage_entries.push((format!("archive/data/{key}"), bytes.as_slice()));
        }

        pkl.push(b'u'); // SETITEMS
        pkl.push(b'.'); // STOP

        let mut zip_entries: Vec<(&str, &[u8])> = Vec::with_capacity(storage_entries.len() + 2);
        zip_entries.push(("archive/data.pkl", pkl.as_slice()));
        zip_entries.push(("archive/version", b"3\n"));
        for (name, bytes) in &storage_entries {
            zip_entries.push((name.as_str(), *bytes));
        }
        write_stored_zip(path, &zip_entries);
    }

    fn export_meta_vit_tensors(
        model: &burn_dinov3::DinoVisionTransformer,
        bf16_rope_periods: bool,
    ) -> Vec<(String, &'static str, Vec<usize>, Vec<u8>)> {
        let collected = model.collect(None, Some(Box::new(BurnToPyTorchAdapter)), true);
        collected
            .into_iter()
            .map(|tensor| {
                let mut name = tensor.name.clone();
                if let Some(prefix) = name.strip_suffix(".attn.qkv.linear.weight") {
                    name = format!("{prefix}.attn.qkv.weight");
                } else if let Some(prefix) = name.strip_suffix(".attn.qkv.linear.bias") {
                    name = format!("{prefix}.attn.qkv.bias");
                }
                let data = bridge::into_data(tensor).unwrap();
                let shape = data.shape().to_vec();
                if bf16_rope_periods && name == "rope_embed.periods" {
                    let bf16 = data.convert_dtype(DType::BF16);
                    (name, "BFloat16Storage", shape, bf16.as_bytes().to_vec())
                } else {
                    (name, "FloatStorage", shape, data.as_bytes().to_vec())
                }
            })
            .collect()
    }

    #[test]
    fn meta_pytorch_load_error_reports_missing_file_and_incomplete_result() {
        let device = Device::flex();
        let mut model = DinoVisionTransformerConfig::new(2, 8, 0, 1, 2, 2.0).init(&device);
        let _store = meta_pytorch_store("/nonexistent/dinov3_checkpoint.pth");

        let err = model
            .load_meta_pytorch("/nonexistent/dinov3_checkpoint.pth")
            .unwrap_err();
        assert!(matches!(err, MetaLoadError::Store(_)));
        assert!(!err.to_string().is_empty());
        let _: &dyn std::error::Error = &err;

        let incomplete = MetaLoadError::Incomplete(ApplyResult {
            applied: Vec::new(),
            skipped: Vec::new(),
            missing: vec![("norm.gamma".to_string(), "Struct:LayerNorm".to_string())],
            unused: vec!["extra.weight".to_string()],
            errors: Vec::new(),
        });
        assert!(!incomplete.to_string().is_empty());
        let _: &dyn std::error::Error = &incomplete;
    }

    #[test]
    fn load_meta_pytorch_converts_bf16_rope_periods_to_f32_on_host() {
        let device = Device::flex();
        // `embed_dim = 8, num_heads = 1` -> `head_dim = 8` -> 2 RoPE periods (defaults `[1.0, 10.0]`).
        let config = DinoVisionTransformerConfig::new(2, 8, 1, 1, 1, 2.0);
        let mut source = config.init(&device);
        source.rope_embed.periods =
            Param::from_tensor(Tensor::<1>::from_data([3.25_f32, 12.5_f32], &device))
                .set_require_grad(false);
        let expected_periods_f32 = source
            .rope_embed
            .periods
            .val()
            .into_data()
            .convert_dtype(DType::BF16)
            .convert_dtype(DType::F32);
        assert_eq!(
            expected_periods_f32.clone().try_into_vec::<f32>().unwrap(),
            vec![3.25_f32, 12.5_f32]
        );

        let pth = TempFile::new("vit_bf16_rope.pth");
        let tensors = export_meta_vit_tensors(&source, true);
        write_pytorch_pth(pth.path(), &tensors);

        let mut loaded = config.init(&device);
        assert_ne!(
            loaded.rope_embed.periods.val().into_data(),
            expected_periods_f32
        );
        let result = loaded.load_meta_pytorch(pth.path()).unwrap();
        assert!(
            result.missing.is_empty() && result.unused.is_empty() && result.errors.is_empty(),
            "{result}"
        );
        assert_eq!(loaded.rope_embed.periods.val().dtype(), DType::F32);
        assert_eq!(
            loaded.rope_embed.periods.val().into_data(),
            expected_periods_f32
        );
        assert_eq!(
            loaded
                .rope_embed
                .periods
                .val()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            vec![3.25_f32, 12.5_f32]
        );

        let x = Tensor::arange(0..48, &device).float().reshape([1, 3, 4, 4]) / 48.0;
        let out = loaded.forward(x.clone(), None);
        assert_eq!(out.dims(), [1, 6, 8]);
        assert_eq!(out.dtype(), DType::F32);
        out.into_data()
            .assert_approx_eq::<f32>(&source.forward(x, None).into_data(), Tolerance::absolute(1e-2));
    }

    #[test]
    fn load_meta_pytorch_rejects_incomplete_or_mismatched_without_mutating_self() {
        let device = Device::flex();
        let config = DinoVisionTransformerConfig::new(2, 8, 1, 2, 2, 2.0);
        let source = config.init(&device);
        let base_tensors = export_meta_vit_tensors(&source, true);

        let mut target = config.init(&device);
        let original_cls = target.cls_token.val().into_data();
        let original_proj = target.patch_embed.proj.weight.val().into_data();
        let original_qkv = target.blocks[0].attn.qkv.linear.weight.val().into_data();
        let original_periods = target.rope_embed.periods.val().into_data();

        // 1. Missing tensor -> MetaLoadError::Incomplete with non-empty `missing`, self untouched.
        let mut missing_tensors = base_tensors.clone();
        missing_tensors.retain(|(name, ..)| name != "norm.weight");
        let pth_missing = TempFile::new("vit_missing.pth");
        write_pytorch_pth(pth_missing.path(), &missing_tensors);
        let err = target.load_meta_pytorch(pth_missing.path()).unwrap_err();
        match err {
            MetaLoadError::Incomplete(res) => assert!(!res.missing.is_empty(), "{res}"),
            other => panic!("expected MetaLoadError::Incomplete for missing tensor, got {other:?}"),
        }
        assert_eq!(target.cls_token.val().into_data(), original_cls);
        assert_eq!(target.patch_embed.proj.weight.val().into_data(), original_proj);
        assert_eq!(
            target.blocks[0].attn.qkv.linear.weight.val().into_data(),
            original_qkv
        );
        assert_eq!(target.rope_embed.periods.val().into_data(), original_periods);

        // 2. Shape mismatch -> MetaLoadError::Incomplete with non-empty `errors`, self untouched.
        let mut bad_shape_tensors = base_tensors.clone();
        for (name, _, shape, bytes) in &mut bad_shape_tensors {
            if name == "cls_token" {
                *shape = vec![1, 1, 4];
                *bytes = vec![0u8; 4 * 4];
            }
        }
        let pth_shape = TempFile::new("vit_bad_shape.pth");
        write_pytorch_pth(pth_shape.path(), &bad_shape_tensors);
        let err = target.load_meta_pytorch(pth_shape.path()).unwrap_err();
        match err {
            MetaLoadError::Incomplete(res) => assert!(!res.errors.is_empty(), "{res}"),
            other => panic!("expected MetaLoadError::Incomplete for shape mismatch, got {other:?}"),
        }
        assert_eq!(target.cls_token.val().into_data(), original_cls);
        assert_eq!(target.patch_embed.proj.weight.val().into_data(), original_proj);
        assert_eq!(
            target.blocks[0].attn.qkv.linear.weight.val().into_data(),
            original_qkv
        );

        // 3. Unused extra tensor -> MetaLoadError::Incomplete with non-empty `unused`, self untouched.
        let mut extra_tensors = base_tensors.clone();
        extra_tensors.push((
            "unexpected.weight".to_string(),
            "FloatStorage",
            vec![2],
            vec![0u8; 8],
        ));
        let pth_extra = TempFile::new("vit_extra.pth");
        write_pytorch_pth(pth_extra.path(), &extra_tensors);
        let err = target.load_meta_pytorch(pth_extra.path()).unwrap_err();
        match err {
            MetaLoadError::Incomplete(res) => assert!(!res.unused.is_empty(), "{res}"),
            other => panic!("expected MetaLoadError::Incomplete for extra tensor, got {other:?}"),
        }
        assert_eq!(target.cls_token.val().into_data(), original_cls);
        assert_eq!(target.patch_embed.proj.weight.val().into_data(), original_proj);

        // 4. Non-contiguous block indices (`blocks.2.*` instead of `blocks.1.*`) are NOT silently
        //    renumbered because `meta_pytorch_store` disables `map_indices_contiguous`.
        let mut gap_tensors = base_tensors;
        for (name, ..) in &mut gap_tensors {
            if let Some(rest) = name.strip_prefix("blocks.1.") {
                *name = format!("blocks.2.{rest}");
            }
        }
        let pth_gap = TempFile::new("vit_gap.pth");
        write_pytorch_pth(pth_gap.path(), &gap_tensors);
        let err = target.load_meta_pytorch(pth_gap.path()).unwrap_err();
        match err {
            MetaLoadError::Incomplete(res) => {
                assert!(!res.missing.is_empty() && !res.unused.is_empty(), "{res}");
            }
            other => panic!("expected MetaLoadError::Incomplete for block gap, got {other:?}"),
        }
        assert_eq!(target.cls_token.val().into_data(), original_cls);
    }
}
