use burn::{
    config::{Config, config_to_json},
    module::{Lora, Module, ModuleMapper, Param, QLora, Quantizer},
    nn::{LayerNorm, PaddingConfig2d},
    optim::{GradientsParams, SgdConfig},
    store::{BurnpackStore, ModuleSnapshot, SafetensorsStore},
    tensor::{
        DType, Device, FloatDType, Tensor, Tolerance,
        quantization::{Calibration, QuantValue},
    },
};
use burn_dinov3::{
    ConvNeXt, ConvNeXtConfig, DownsampleLayer, DropPath, LayerSelection,
    META_CONVNEXT_NORM_KEY_REMAP, convnext_base, convnext_large, convnext_pwconv_weights,
    convnext_small, convnext_tiny,
};

fn assert_layer_norm_eps_1e6(norm: &LayerNorm, dim: usize, device: &Device) {
    assert_eq!(norm.gamma.lazy_shape().as_slice(), &[dim]);
    assert!(dim.is_multiple_of(2));
    let data: Vec<f32> = (0..dim)
        .map(|i| if i % 2 == 0 { 1e-3 } else { -1e-3 })
        .collect();
    let x = Tensor::<1>::from_floats(data.as_slice(), device).reshape([1, dim]);
    let y = norm.forward(x).into_data().try_into_vec::<f32>().unwrap();
    // With mean=0 and var=1e-6, eps=1e-6 yields ±1/sqrt(2) ≈ ±0.7071068
    // (whereas Burn's default eps=1e-5 would yield ±1/sqrt(11) ≈ ±0.3015113).
    let expected = std::f32::consts::FRAC_1_SQRT_2;
    assert!(
        (y[0] - expected).abs() < 1e-4 && (y[1] + expected).abs() < 1e-4,
        "expected LayerNorm eps=1e-6 output ±{expected}, got [{}, {}]",
        y[0],
        y[1]
    );
}

fn assert_preset_architecture(
    model: &ConvNeXt,
    expected_depths: [usize; 4],
    expected_dims: [usize; 4],
    device: &Device,
) {
    assert_eq!(model.downsample_layers.len(), 4);
    assert_eq!(model.stages.len(), 4);

    match &model.downsample_layers[0] {
        DownsampleLayer::Stem((conv, norm)) => {
            assert_eq!(
                conv.weight.lazy_shape().as_slice(),
                &[expected_dims[0], 3, 4, 4]
            );
            assert_eq!(
                conv.bias.as_ref().unwrap().lazy_shape().as_slice(),
                &[expected_dims[0]]
            );
            assert_eq!(conv.stride, [4, 4]);
            assert_eq!(conv.groups, 1);
            assert_layer_norm_eps_1e6(norm, expected_dims[0], device);
        }
        other => panic!("expected stem downsample layer, got {other:?}"),
    }

    for stage in 1..4 {
        match &model.downsample_layers[stage] {
            DownsampleLayer::Downsample((norm, conv)) => {
                assert_layer_norm_eps_1e6(norm, expected_dims[stage - 1], device);
                assert_eq!(
                    conv.weight.lazy_shape().as_slice(),
                    &[expected_dims[stage], expected_dims[stage - 1], 2, 2]
                );
                assert_eq!(
                    conv.bias.as_ref().unwrap().lazy_shape().as_slice(),
                    &[expected_dims[stage]]
                );
                assert_eq!(conv.stride, [2, 2]);
                assert_eq!(conv.groups, 1);
            }
            other => panic!("expected inter-stage downsample layer at {stage}, got {other:?}"),
        }
    }

    for (stage, (&depth, &dim)) in expected_depths.iter().zip(&expected_dims).enumerate() {
        assert_eq!(model.stages[stage].len(), depth);
        for (block_idx, block) in model.stages[stage].iter().enumerate() {
            assert_eq!(block.dwconv.weight.lazy_shape().as_slice(), &[dim, 1, 7, 7]);
            assert_eq!(
                block.dwconv.bias.as_ref().unwrap().lazy_shape().as_slice(),
                &[dim]
            );
            assert_eq!(block.dwconv.groups, dim);
            assert_eq!(block.dwconv.stride, [1, 1]);
            assert_eq!(block.dwconv.padding, PaddingConfig2d::Explicit(3, 3, 3, 3));

            assert_eq!(block.norm.gamma.lazy_shape().as_slice(), &[dim]);

            assert_eq!(
                block.pwconv1.weight.lazy_shape().as_slice(),
                &[dim, 4 * dim]
            );
            assert_eq!(
                block.pwconv1.bias.as_ref().unwrap().lazy_shape().as_slice(),
                &[4 * dim]
            );
            assert_eq!(
                block.pwconv2.weight.lazy_shape().as_slice(),
                &[4 * dim, dim]
            );
            assert_eq!(
                block.pwconv2.bias.as_ref().unwrap().lazy_shape().as_slice(),
                &[dim]
            );
            assert_eq!(block.drop_path.prob, 0.0);

            let gamma = block
                .gamma
                .as_ref()
                .expect("default ConvNeXt presets enable LayerScale");
            assert_eq!(gamma.lazy_shape().as_slice(), &[dim]);
            if block_idx == 0 || block_idx + 1 == depth {
                assert_layer_norm_eps_1e6(&block.norm, dim, device);
                let values = gamma.val().into_data().try_into_vec::<f32>().unwrap();
                assert_eq!(values.len(), dim);
                assert!(values.iter().all(|&v| (v - 1e-6).abs() < 1e-12));
            }
        }
    }

    assert_layer_norm_eps_1e6(&model.norm, expected_dims[3], device);
}

#[test]
fn presets_match_upstream_convnext_architectures() {
    let device = Device::flex();
    let cases = [
        (
            ConvNeXtConfig::convnext_tiny(),
            convnext_tiny as fn(&Device) -> ConvNeXt,
            [3, 3, 9, 3],
            [96, 192, 384, 768],
        ),
        (
            ConvNeXtConfig::convnext_small(),
            convnext_small,
            [3, 3, 27, 3],
            [96, 192, 384, 768],
        ),
        (
            ConvNeXtConfig::convnext_base(),
            convnext_base,
            [3, 3, 27, 3],
            [128, 256, 512, 1024],
        ),
        (
            ConvNeXtConfig::convnext_large(),
            convnext_large,
            [3, 3, 27, 3],
            [192, 384, 768, 1536],
        ),
    ];

    for (config, builder, depths, dims) in cases {
        assert_eq!(config.depths, depths);
        assert_eq!(config.dims, dims);
        assert_eq!(config.in_chans, 3);
        assert_eq!(config.drop_path_rate, 0.0);
        assert_eq!(config.layer_scale_init_value, 1e-6);

        let json = config_to_json(&config);
        let roundtripped = ConvNeXtConfig::load_binary(json.as_bytes()).unwrap();
        assert_eq!(roundtripped.depths, depths);
        assert_eq!(roundtripped.dims, dims);
        assert_eq!(roundtripped.in_chans, 3);
        assert_eq!(roundtripped.drop_path_rate, 0.0);
        assert_eq!(roundtripped.layer_scale_init_value, 1e-6);

        let from_config = roundtripped.init(&device);
        assert_preset_architecture(&from_config, depths, dims, &device);

        let from_helper = builder(&device);
        assert_preset_architecture(&from_helper, depths, dims, &device);
    }
}

#[test]
fn custom_in_chans_disabled_layer_scale_and_drop_path_modes() {
    let flex = Device::flex();
    let custom = ConvNeXtConfig::new([1, 1, 2, 1], [4, 8, 16, 24])
        .with_in_chans(4)
        .with_layer_scale_init_value(0.0)
        .init(&flex);

    match &custom.downsample_layers[0] {
        DownsampleLayer::Stem((conv, _)) => {
            assert_eq!(conv.weight.lazy_shape().as_slice(), &[4, 4, 4, 4]);
        }
        other => panic!("expected stem layer, got {other:?}"),
    }
    for stage in &custom.stages {
        for block in stage {
            assert!(block.gamma.is_none());
        }
    }
    let out = custom.forward(Tensor::zeros([1, 4, 64, 64], &flex));
    assert_eq!(out.dims(), [1, 5, 24]);

    // Single-block model handles `total_blocks <= 1` cleanly without division by zero.
    let single = ConvNeXtConfig::new([1, 0, 0, 0], [4, 8, 16, 24])
        .with_drop_path_rate(0.4)
        .init(&flex);
    assert_eq!(single.stages[0][0].drop_path.prob, 0.0);

    // Linear drop-path schedule across blocks + stochastic training vs deterministic eval/freeze.
    let autodiff = Device::flex().autodiff();
    let dp_model = ConvNeXtConfig::new([2, 2, 2, 2], [4, 8, 12, 16])
        .with_drop_path_rate(0.5)
        .with_layer_scale_init_value(1.0)
        .init(&autodiff);
    let probs: Vec<f64> = dp_model
        .stages
        .iter()
        .flat_map(|stage| stage.iter().map(|block| block.drop_path.prob))
        .collect();
    assert_eq!(probs.len(), 8);
    for (idx, &prob) in probs.iter().enumerate() {
        let expected = 0.5 * (idx as f64) / 7.0;
        assert!((prob - expected).abs() < 1e-12, "{prob} vs {expected}");
    }

    let images =
        (Tensor::arange(0..16 * 3 * 32 * 32, &autodiff).float() / 1000.0).reshape([16, 3, 32, 32]);
    let train_a = dp_model.forward_cls(images.clone()).into_data();
    let train_b = dp_model.forward_cls(images.clone()).into_data();
    assert_ne!(
        train_a, train_b,
        "drop path must be stochastic during autodiff training"
    );

    // `.valid()` disables autodiff so DropPath becomes deterministic identity.
    let valid_model = dp_model.valid();
    let valid_images = images.clone().without_autodiff();
    let valid_a = valid_model.forward_cls(valid_images.clone()).into_data();
    let valid_b = valid_model.forward_cls(valid_images).into_data();
    assert_eq!(valid_a, valid_b);

    // `.freeze()` clears the `training` flag so DropPath is deterministic even on autodiff devices.
    let frozen_model = dp_model.freeze();
    assert!(!frozen_model.stages[3][1].drop_path.training.is_enabled());
    let frozen_a = frozen_model.forward_cls(images.clone()).into_data();
    let frozen_b = frozen_model.forward_cls(images).into_data();
    assert_eq!(frozen_a, frozen_b);
    frozen_a.assert_approx_eq::<f32>(&valid_a, Tolerance::default());

    // Direct `DropPath` module check with `prob = 0.0` stays identity during training.
    let identity_dp = DropPath::new(0.0);
    let probe = Tensor::arange(0..16, &autodiff)
        .float()
        .reshape([4, 2, 2, 1]);
    assert_eq!(
        identity_dp.forward(probe.clone()).into_data(),
        probe.into_data()
    );
}

#[test]
fn forward_forward_cls_and_forward_features_match_on_non_square_input() {
    let device = Device::flex();
    let model = ConvNeXtConfig::new([1, 1, 2, 1], [4, 8, 16, 32])
        .with_layer_scale_init_value(1.0)
        .init(&device);
    let images = (Tensor::arange(0..2 * 3 * 64 * 96, &device)
        .remainder_scalar(251)
        .float()
        / 125.0
        - 1.0)
        .reshape([2, 3, 64, 96]);

    let forward = model.forward(images.clone());
    let cls = model.forward_cls(images.clone());
    let features = model.forward_features(images);

    assert_eq!(forward.dims(), [2, 7, 32]);
    assert_eq!(cls.dims(), [2, 32]);
    assert_eq!(features.cls_token.dims(), [2, 32]);
    assert!(features.storage_tokens.is_none());
    assert_eq!(features.patch_tokens.dims(), [2, 6, 32]);
    assert_eq!(features.prenorm.dims(), [2, 6, 32]);
    assert_eq!(features.patch_grid, [2, 3]);

    assert_eq!(
        features.cls_token.clone().into_data(),
        forward.clone().select_dim::<2>(1, 0).into_data()
    );
    assert_eq!(
        features.patch_tokens.clone().into_data(),
        forward.clone().narrow(1, 1, 6).into_data()
    );
    cls.into_data().assert_approx_eq::<f32>(
        &features.cls_token.clone().into_data(),
        Tolerance::default(),
    );
    model
        .norm
        .forward(features.prenorm.clone())
        .into_data()
        .assert_approx_eq::<f32>(
            &features.patch_tokens.clone().into_data(),
            Tolerance::default(),
        );
    model
        .norm
        .forward(features.prenorm.clone().mean_dim(1).squeeze_dim::<2>(1))
        .into_data()
        .assert_approx_eq::<f32>(
            &features.cls_token.clone().into_data(),
            Tolerance::default(),
        );

    let grid = features.patch_tokens_2d();
    assert_eq!(grid.dims(), [2, 32, 2, 3]);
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
                for d in 0..32 {
                    let seq_val = seq_data[(b * 6 + p) * 32 + d];
                    let grid_val = grid_data[((b * 32 + d) * 2 + r) * 3 + c];
                    assert_eq!(grid_val, seq_val);
                }
            }
        }
    }
}

#[test]
fn get_intermediate_layers_matches_stage_strides_and_final_stage_only_norm() {
    let device = Device::flex();
    let model = ConvNeXtConfig::new([1, 1, 2, 1], [4, 8, 16, 32])
        .with_layer_scale_init_value(1.0)
        .init(&device);
    let images = (Tensor::arange(0..2 * 3 * 64 * 96, &device)
        .remainder_scalar(251)
        .float()
        / 125.0
        - 1.0)
        .reshape([2, 3, 64, 96]);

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

    let features = model.forward_features(images.clone());
    let all_normed = model.get_intermediate_layers(images.clone(), LayerSelection::Last(4), true);
    let all_raw = model.get_intermediate_layers(images.clone(), LayerSelection::Last(4), false);
    assert_eq!(all_normed.len(), 4);
    assert_eq!(all_raw.len(), 4);

    let expected_grids = [[16, 24], [8, 12], [4, 6], [2, 3]];
    let expected_dims = [4, 8, 16, 32];
    for stage in 0..4 {
        let [h, w] = expected_grids[stage];
        let c = expected_dims[stage];
        assert!(all_normed[stage].storage_tokens.is_none());
        assert!(all_raw[stage].storage_tokens.is_none());
        assert_eq!(all_normed[stage].patch_grid, [h, w]);
        assert_eq!(all_normed[stage].cls_token.dims(), [2, c]);
        assert_eq!(all_normed[stage].patch_tokens.dims(), [2, h * w, c]);
        assert_eq!(all_normed[stage].patch_tokens_2d().dims(), [2, c, h, w]);
        assert_eq!(all_raw[stage].patch_tokens_2d().dims(), [2, c, h, w]);
    }

    // Stages 0..3 have identity normalization in upstream `convnext.py`, so `norm = true` and
    // `norm = false` produce identical outputs for stages 0, 1, and 2.
    for stage in 0..3 {
        assert_eq!(
            all_normed[stage].cls_token.clone().into_data(),
            all_raw[stage].cls_token.clone().into_data()
        );
        assert_eq!(
            all_normed[stage].patch_tokens.clone().into_data(),
            all_raw[stage].patch_tokens.clone().into_data()
        );
    }

    // Stage 3 applies `self.norm` when `norm = true` (matching `forward_features`) and leaves
    // outputs unnormalized when `norm = false` (matching `features.prenorm`).
    assert_ne!(
        all_normed[3].patch_tokens.clone().into_data(),
        all_raw[3].patch_tokens.clone().into_data()
    );
    all_normed[3]
        .cls_token
        .clone()
        .into_data()
        .assert_approx_eq::<f32>(
            &features.cls_token.clone().into_data(),
            Tolerance::default(),
        );
    all_normed[3]
        .patch_tokens
        .clone()
        .into_data()
        .assert_approx_eq::<f32>(
            &features.patch_tokens.clone().into_data(),
            Tolerance::default(),
        );
    all_normed[3]
        .patch_tokens_2d()
        .into_data()
        .assert_approx_eq::<f32>(
            &features.patch_tokens_2d().into_data(),
            Tolerance::default(),
        );

    assert_eq!(
        all_raw[3].patch_tokens.clone().into_data(),
        features.prenorm.clone().into_data()
    );
    assert_eq!(
        all_raw[3].cls_token.clone().into_data(),
        features.prenorm.mean_dim(1).squeeze_dim::<2>(1).into_data()
    );

    // Explicit `Indices(&[0, 2, 3])` and unsorted `Indices(&[3, 0, 2])` return stages in
    // ascending order and match `Last(4)`.
    let indexed =
        model.get_intermediate_layers(images.clone(), LayerSelection::Indices(&[0, 2, 3]), true);
    let unsorted =
        model.get_intermediate_layers(images.clone(), LayerSelection::Indices(&[3, 0, 2]), true);
    assert_eq!(indexed.len(), 3);
    assert_eq!(unsorted.len(), 3);
    for (out_idx, stage) in [0, 2, 3].into_iter().enumerate() {
        assert_eq!(
            indexed[out_idx].cls_token.clone().into_data(),
            all_normed[stage].cls_token.clone().into_data()
        );
        assert_eq!(
            indexed[out_idx].patch_tokens.clone().into_data(),
            all_normed[stage].patch_tokens.clone().into_data()
        );
        assert_eq!(
            unsorted[out_idx].patch_tokens.clone().into_data(),
            indexed[out_idx].patch_tokens.clone().into_data()
        );
    }

    // `Last(2)` returns stages 2 and 3.
    let last_two = model.get_intermediate_layers(images, LayerSelection::Last(2), true);
    assert_eq!(last_two.len(), 2);
    assert_eq!(
        last_two[0].patch_tokens.clone().into_data(),
        all_normed[2].patch_tokens.clone().into_data()
    );
    assert_eq!(
        last_two[1].patch_tokens.clone().into_data(),
        all_normed[3].patch_tokens.clone().into_data()
    );
}

#[test]
#[should_panic]
fn get_intermediate_layers_panics_on_out_of_range_index() {
    let device = Device::flex();
    let model = ConvNeXtConfig::new([1, 1, 1, 1], [4, 8, 16, 32]).init(&device);
    let images = Tensor::zeros([1, 3, 32, 32], &device);
    let _ = model.get_intermediate_layers(images, LayerSelection::Indices(&[4]), true);
}

#[test]
#[should_panic]
fn get_intermediate_layers_panics_on_duplicate_index() {
    let device = Device::flex();
    let model = ConvNeXtConfig::new([1, 1, 1, 1], [4, 8, 16, 32]).init(&device);
    let images = Tensor::zeros([1, 3, 32, 32], &device);
    let _ = model.get_intermediate_layers(images, LayerSelection::Indices(&[2, 2]), true);
}

#[test]
#[should_panic]
fn get_intermediate_layers_panics_when_last_exceeds_stage_count() {
    let device = Device::flex();
    let model = ConvNeXtConfig::new([1, 1, 1, 1], [4, 8, 16, 32]).init(&device);
    let images = Tensor::zeros([1, 3, 32, 32], &device);
    let _ = model.get_intermediate_layers(images, LayerSelection::Last(5), true);
}

#[test]
fn native_burn_lora_targets_only_pwconv_weights_and_materializes() {
    let device = Device::flex().autodiff();
    let base = ConvNeXtConfig::new([1, 1, 2, 1], [4, 8, 16, 24])
        .with_layer_scale_init_value(1.0)
        .init(&device);
    let x = (Tensor::arange(0..3 * 64 * 96, &device)
        .remainder_scalar(251)
        .float()
        / 125.0
        - 1.0)
        .reshape([1, 3, 64, 96]);
    let x_valid = x.clone().without_autodiff();
    let baseline = base.valid().forward(x_valid.clone());

    let model = base
        .freeze()
        .apply_lora(Lora::new(2, 4.0).set_param_group(convnext_pwconv_weights()));

    // Zero-initialized `B` means initial adapted outputs match the unadapted baseline.
    model
        .valid()
        .forward(x_valid.clone())
        .into_data()
        .assert_approx_eq::<f32>(&baseline.clone().into_data(), Tolerance::default());

    assert!(!model.norm.gamma.is_require_grad());
    for layer in &model.downsample_layers {
        match layer {
            DownsampleLayer::Stem((conv, norm)) | DownsampleLayer::Downsample((norm, conv)) => {
                assert!(conv.weight.adapter().is_none());
                assert!(!conv.weight.is_require_grad());
                assert!(!norm.gamma.is_require_grad());
            }
        }
    }

    let mut total_blocks = 0usize;
    for stage in &model.stages {
        for block in stage {
            total_blocks += 1;
            assert!(block.dwconv.weight.adapter().is_none());
            assert!(!block.dwconv.weight.is_require_grad());
            assert!(!block.norm.gamma.is_require_grad());
            assert!(!block.gamma.as_ref().unwrap().is_require_grad());
            assert!(block.pwconv1.weight.adapter().is_some());
            assert!(block.pwconv2.weight.adapter().is_some());
            assert!(!block.pwconv1.weight.base().is_require_grad());
            assert!(!block.pwconv2.weight.base().is_require_grad());
            assert!(!block.pwconv1.bias.as_ref().unwrap().is_require_grad());
            assert!(!block.pwconv2.bias.as_ref().unwrap().is_require_grad());
        }
    }
    assert_eq!(total_blocks, 5);

    // Backward produces gradients only on LoRA adapter factors for `pwconv1`/`pwconv2`.
    let grads = model
        .forward_cls(x.clone())
        .select_dim::<1>(1, 0)
        .sum()
        .backward();
    assert!(model.norm.gamma.grad(&grads).is_none());
    for layer in &model.downsample_layers {
        match layer {
            DownsampleLayer::Stem((conv, norm)) | DownsampleLayer::Downsample((norm, conv)) => {
                assert!(conv.weight.grad(&grads).is_none());
                assert!(norm.gamma.grad(&grads).is_none());
            }
        }
    }
    for stage in &model.stages {
        for block in stage {
            assert!(block.dwconv.weight.grad(&grads).is_none());
            assert!(block.norm.gamma.grad(&grads).is_none());
            assert!(block.gamma.as_ref().unwrap().grad(&grads).is_none());
            assert!(block.pwconv1.weight.base().grad(&grads).is_none());
            assert!(block.pwconv2.weight.base().grad(&grads).is_none());
            let a1 = block.pwconv1.weight.adapter().unwrap();
            let a2 = block.pwconv2.weight.adapter().unwrap();
            assert!(a1.a.val().grad(&grads).is_some());
            assert!(a1.b.val().grad(&grads).is_some());
            assert!(a2.a.val().grad(&grads).is_some());
            assert!(a2.b.val().grad(&grads).is_some());
        }
    }

    let mut optim = SgdConfig::new().init();
    let grad_params = GradientsParams::from_grads(grads, &model);
    assert_eq!(grad_params.len(), total_blocks * 4);
    let model = optim.step(0.5, model, grad_params);

    let pre_merge = model.valid().forward(x_valid.clone());
    assert_ne!(pre_merge.clone().into_data(), baseline.into_data());

    let merged = model.valid().materialize();
    for stage in &merged.stages {
        for block in stage {
            assert!(block.pwconv1.weight.adapter().is_none());
            assert!(block.pwconv2.weight.adapter().is_none());
        }
    }
    merged
        .forward(x_valid)
        .into_data()
        .assert_approx_eq::<f32>(&pre_merge.into_data(), Tolerance::default());
}

#[test]
fn mixed_precision_f16_forward_and_pwconv_lora_backward() {
    struct CastFloats {
        dtype: FloatDType,
    }

    impl ModuleMapper for CastFloats {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let dtype = self.dtype;
            param.map(|tensor| {
                let req = tensor.is_require_grad();
                tensor.detach().cast(dtype).detach().set_require_grad(req)
            })
        }
    }

    let device = Device::flex().autodiff();
    let base = ConvNeXtConfig::new([1, 1, 1, 1], [4, 8, 16, 24])
        .with_layer_scale_init_value(1.0)
        .init(&device)
        .map(&mut CastFloats {
            dtype: FloatDType::F16,
        });
    let x = (Tensor::arange(0..3 * 64 * 96, &device)
        .remainder_scalar(251)
        .float()
        / 125.0
        - 1.0)
        .reshape([1, 3, 64, 96])
        .cast(FloatDType::F16);
    let x_valid = x.clone().without_autodiff();
    let baseline = base.valid().forward(x_valid.clone());

    let model = base
        .freeze()
        .apply_lora(Lora::new(2, 4.0).set_param_group(convnext_pwconv_weights()));

    for stage in &model.stages {
        for block in stage {
            assert_eq!(block.pwconv1.weight.base().dtype(), DType::F16);
            assert_eq!(block.pwconv2.weight.base().dtype(), DType::F16);
            let a1 = block.pwconv1.weight.adapter().unwrap();
            let a2 = block.pwconv2.weight.adapter().unwrap();
            assert_eq!(a1.a.val().dtype(), DType::F16);
            assert_eq!(a1.b.val().dtype(), DType::F16);
            assert_eq!(a2.a.val().dtype(), DType::F16);
            assert_eq!(a2.b.val().dtype(), DType::F16);
        }
    }

    let tokens = model.forward(x.clone());
    assert_eq!(tokens.dims(), [1, 7, 24]);
    assert_eq!(tokens.dtype(), DType::F16);

    let features = model.forward_features(x.clone());
    assert_eq!(features.cls_token.dtype(), DType::F16);
    assert_eq!(features.patch_tokens.dtype(), DType::F16);
    assert_eq!(features.patch_tokens_2d().dims(), [1, 24, 2, 3]);

    let grads = model
        .forward_cls(x.clone())
        .cast(FloatDType::F32)
        .select_dim::<1>(1, 0)
        .sum()
        .backward();
    for stage in &model.stages {
        for block in stage {
            assert!(block.pwconv1.weight.base().grad(&grads).is_none());
            assert!(block.pwconv2.weight.base().grad(&grads).is_none());
            assert!(block.dwconv.weight.grad(&grads).is_none());
            let a1 = block.pwconv1.weight.adapter().unwrap();
            let a2 = block.pwconv2.weight.adapter().unwrap();
            assert!(a1.a.val().grad(&grads).is_some());
            assert!(a1.b.val().grad(&grads).is_some());
            assert!(a2.a.val().grad(&grads).is_some());
            assert!(a2.b.val().grad(&grads).is_some());
        }
    }

    let mut optim = SgdConfig::new().init();
    let grad_params = GradientsParams::from_grads(grads, &model);
    let model = optim.step(0.5, model, grad_params);

    let expected = model.valid().forward(x_valid.clone());
    assert_ne!(
        expected.clone().cast(FloatDType::F32).into_data(),
        baseline.cast(FloatDType::F32).into_data()
    );
    let merged = model.valid().materialize();
    assert_eq!(merged.stages[0][0].pwconv1.weight.val().dtype(), DType::F16);
    let actual = merged.forward(x_valid);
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
fn active_f16_drop_path_computes_scale_without_nan_and_propagates_grads() {
    struct CastFloats {
        dtype: FloatDType,
    }

    impl ModuleMapper for CastFloats {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let dtype = self.dtype;
            param.map(|tensor| {
                let req = tensor.is_require_grad();
                tensor.detach().cast(dtype).detach().set_require_grad(req)
            })
        }
    }

    let device = Device::flex().autodiff();

    // Extreme drop_path_rate where `keep_prob` underflows F16 to 0.0 must not produce 0/0 = NaN.
    let extreme_dp = DropPath::new(1.0 - 1e-10);
    let probe = Tensor::<4>::ones([8, 4, 2, 2], &device).cast(FloatDType::F16);
    let dropped = extreme_dp.forward(probe);
    assert_eq!(dropped.dtype(), DType::F16);
    let dropped_vals = dropped
        .cast(FloatDType::F32)
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    assert!(
        dropped_vals.iter().all(|v| !v.is_nan()),
        "F16 DropPath produced NaN: {dropped_vals:?}"
    );

    // End-to-end active F16 ConvNeXt with stochastic DropPath in autodiff training mode.
    let model = ConvNeXtConfig::new([2, 1, 1, 1], [4, 8, 12, 16])
        .with_drop_path_rate(0.5)
        .with_layer_scale_init_value(1.0)
        .init(&device)
        .map(&mut CastFloats {
            dtype: FloatDType::F16,
        });
    assert!(model.stages[3][0].drop_path.training.is_enabled());

    let x = (Tensor::arange(0..4 * 3 * 32 * 32, &device)
        .remainder_scalar(251)
        .float()
        / 125.0
        - 1.0)
        .reshape([4, 3, 32, 32])
        .cast(FloatDType::F16);
    let cls = model.forward_cls(x);
    assert_eq!(cls.dims(), [4, 16]);
    assert_eq!(cls.dtype(), DType::F16);
    let cls_vals = cls
        .clone()
        .cast(FloatDType::F32)
        .into_data()
        .try_into_vec::<f32>()
        .unwrap();
    assert!(cls_vals.iter().all(|v| v.is_finite()));

    let grads = cls.cast(FloatDType::F32).select_dim::<1>(1, 0).sum().backward();
    assert!(model.stages[3][0].pwconv2.weight.grad(&grads).is_some());
}

#[test]
fn round_trips_across_record_burnpack_and_safetensors() {
    let device = Device::flex();
    let config = ConvNeXtConfig::new([1, 1, 2, 1], [4, 8, 16, 24]).with_layer_scale_init_value(1.0);
    let trained = config.init(&device);
    let x = (Tensor::arange(0..3 * 64 * 64, &device)
        .remainder_scalar(251)
        .float()
        / 125.0
        - 1.0)
        .reshape([1, 3, 64, 64]);
    let expected = trained.forward(x.clone());

    // 1. ModuleRecord round-trip
    let via_record = config.init(&device).load_record(trained.clone().into_record());
    via_record
        .forward(x.clone())
        .into_data()
        .assert_approx_eq::<f32>(&expected.clone().into_data(), Tolerance::default());

    // 2. BurnpackStore round-trip (preserves `DownsampleLayer::Stem`/`Downsample` enum-tuple paths)
    let mut bpk_save = BurnpackStore::from_bytes(None);
    trained.save_into(&mut bpk_save).unwrap();
    let bpk_bytes = bpk_save.get_bytes().unwrap();
    let mut bpk_load = BurnpackStore::from_bytes(Some(bpk_bytes));
    let mut via_bpk = config.init(&device);
    let bpk_res = via_bpk.load_from(&mut bpk_load).unwrap();
    assert!(
        bpk_res.missing.is_empty() && bpk_res.unused.is_empty() && bpk_res.errors.is_empty(),
        "{bpk_res}"
    );
    via_bpk
        .forward(x.clone())
        .into_data()
        .assert_approx_eq::<f32>(&expected.clone().into_data(), Tolerance::default());

    // 3. SafetensorsStore round-trip (both default enum paths and `skip_enum_variants(true)`)
    for skip_enum_variants in [false, true] {
        let mut st_save = SafetensorsStore::from_bytes(None).skip_enum_variants(skip_enum_variants);
        trained.save_into(&mut st_save).unwrap();
        let st_bytes = st_save.get_bytes().unwrap();
        let mut st_load =
            SafetensorsStore::from_bytes(Some(st_bytes)).skip_enum_variants(skip_enum_variants);
        let mut via_st = config.init(&device);
        let st_res = via_st.load_from(&mut st_load).unwrap();
        assert!(
            st_res.missing.is_empty() && st_res.unused.is_empty() && st_res.errors.is_empty(),
            "skip_enum_variants={skip_enum_variants}: {st_res}"
        );
        via_st
            .forward(x.clone())
            .into_data()
            .assert_approx_eq::<f32>(&expected.clone().into_data(), Tolerance::default());
    }
}

#[test]
fn apply_qlora_with_convnext_pwconv_weights_trains_and_materializes() {
    let device = Device::flex().autodiff();
    let x = (Tensor::arange(0..3 * 32 * 32, &device)
        .remainder_scalar(251)
        .float()
        / 125.0
        - 1.0)
        .reshape([1, 3, 32, 32]);
    let x_valid = x.clone().without_autodiff();
    let scheme = device
        .settings()
        .quantization
        .scheme
        .with_value(QuantValue::Q8S);

    for scoped in [false, true] {
        let base = ConvNeXtConfig::new([1, 1, 1, 1], [4, 8, 16, 24])
            .with_layer_scale_init_value(1.0)
            .init(&device);
        let mut quantizer = Quantizer::new(Calibration::MinMax, scheme);
        if scoped {
            quantizer.set_param_group(convnext_pwconv_weights());
        }
        let lora = Lora::new(2, 4.0).set_param_group(convnext_pwconv_weights());
        let model = base.freeze().apply_qlora(QLora::new(lora, quantizer));

        assert!(matches!(
            model.stages[0][0].pwconv1.weight.base().dtype(),
            DType::QFloat(_)
        ));
        if scoped {
            assert_eq!(model.norm.gamma.val().dtype(), DType::F32);
        }

        let grads = model
            .forward_cls(x.clone())
            .select_dim::<1>(1, 0)
            .sum()
            .backward();
        let adapter = model.stages[3][0].pwconv2.weight.adapter().unwrap();
        assert!(adapter.a.val().grad(&grads).is_some());
        assert!(adapter.b.val().grad(&grads).is_some());

        let mut optim = SgdConfig::new().init();
        let grad_params = GradientsParams::from_grads(grads, &model);
        let model = optim.step(0.5, model, grad_params);

        let before_merge = model.valid().forward(x_valid.clone());
        let merged = model.valid().materialize();
        assert!(merged.stages[0][0].pwconv1.weight.adapter().is_none());
        merged
            .forward(x_valid.clone())
            .into_data()
            .assert_approx_eq::<f32>(&before_merge.into_data(), Tolerance::absolute(1e-4));
    }
}

#[test]
#[should_panic(expected = "ConvNeXt stem requires spatial dimensions >= 4x4")]
fn stem_panics_on_spatial_dim_below_4() {
    let device = Device::flex();
    let model = ConvNeXtConfig::new([1, 1, 1, 1], [4, 8, 16, 24]).init(&device);
    let _ = model.forward(Tensor::zeros([1, 3, 3, 32], &device));
}

#[test]
#[should_panic(expected = "ConvNeXt downsample requires spatial dimensions >= 2x2")]
fn full_forward_panics_on_spatial_dim_below_32() {
    let device = Device::flex();
    let model = ConvNeXtConfig::new([1, 1, 1, 1], [4, 8, 16, 24]).init(&device);
    let _ = model.forward(Tensor::zeros([1, 3, 31, 31], &device));
}

#[test]
fn stage_0_intermediate_extraction_succeeds_on_4x4_input() {
    let device = Device::flex();
    let model = ConvNeXtConfig::new([1, 1, 1, 1], [4, 8, 16, 24]).init(&device);
    let layers =
        model.get_intermediate_layers(Tensor::zeros([1, 3, 4, 4], &device), LayerSelection::Indices(&[0]), false);
    assert_eq!(layers.len(), 1);
    assert_eq!(layers[0].patch_grid, [1, 1]);
    assert_eq!(layers[0].patch_tokens.dims(), [1, 1, 4]);
    assert_eq!(layers[0].cls_token.dims(), [1, 4]);
}

#[test]
fn meta_convnext_norm_key_remap_matches_upstream_alias() {
    assert_eq!(
        META_CONVNEXT_NORM_KEY_REMAP,
        (r"^norms\.3\.(weight|bias)$", "norm.$1")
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
        store::{BurnToPyTorchAdapter, ModuleSnapshot, bridge},
        tensor::{Device, Tensor, Tolerance},
    };
    use burn_dinov3::{ConvNeXt, ConvNeXtConfig, MetaLoadError, meta_convnext_pytorch_store};

    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(name: &str) -> Self {
            let dir = std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(Path::to_path_buf))
                .expect("test binary parent directory");
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("burn_dinov3_convnext_{}_{}_{name}", std::process::id(), id));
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

            buf.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            buf.extend_from_slice(&20u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&crc.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(name_bytes);
            buf.extend_from_slice(data);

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

    fn write_pytorch_pth(path: &Path, tensors: &[(String, Vec<usize>, Vec<u8>)]) {
        let mut pkl = Vec::new();
        pkl.extend_from_slice(&[0x80, 0x02]);
        pkl.push(b'}');
        pkl.push(b'(');

        let mut storage_entries: Vec<(String, &[u8])> = Vec::with_capacity(tensors.len());
        for (idx, (name, shape, bytes)) in tensors.iter().enumerate() {
            let numel: usize = shape.iter().product();
            let mut strides = vec![1usize; shape.len()];
            for i in (0..shape.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
            let key = idx.to_string();

            push_binunicode(&mut pkl, name);
            pkl.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\n");
            pkl.push(b'(');
            pkl.push(b'(');
            push_binunicode(&mut pkl, "storage");
            pkl.extend_from_slice(b"ctorch\nFloatStorage\n");
            push_binunicode(&mut pkl, &key);
            push_binunicode(&mut pkl, "cpu");
            push_binint(&mut pkl, numel);
            pkl.push(b't');
            pkl.push(b'Q');
            pkl.extend_from_slice(&[b'K', 0]);
            pkl.push(b'(');
            for &dim in shape {
                push_binint(&mut pkl, dim);
            }
            pkl.push(b't');
            pkl.push(b'(');
            for &stride in &strides {
                push_binint(&mut pkl, stride);
            }
            pkl.push(b't');
            pkl.push(0x89);
            pkl.extend_from_slice(b"ccollections\nOrderedDict\n)R");
            pkl.push(b't');
            pkl.push(b'R');

            storage_entries.push((format!("archive/data/{key}"), bytes.as_slice()));
        }

        pkl.push(b'u');
        pkl.push(b'.');

        let mut zip_entries: Vec<(&str, &[u8])> = Vec::with_capacity(storage_entries.len() + 2);
        zip_entries.push(("archive/data.pkl", pkl.as_slice()));
        zip_entries.push(("archive/version", b"3\n"));
        for (name, bytes) in &storage_entries {
            zip_entries.push((name.as_str(), *bytes));
        }
        write_stored_zip(path, &zip_entries);
    }

    fn export_meta_convnext_tensors(model: &ConvNeXt) -> Vec<(String, Vec<usize>, Vec<u8>)> {
        let collected = model.collect(None, Some(Box::new(BurnToPyTorchAdapter)), true);
        let mut tensors = Vec::with_capacity(collected.len() + 2);
        for tensor in collected {
            let name = tensor.name.clone();
            let data = bridge::into_data(tensor).unwrap();
            let shape = data.shape().to_vec();
            let bytes = data.as_bytes().to_vec();
            if name == "norm.weight" {
                tensors.push(("norms.3.weight".to_string(), shape.clone(), bytes.clone()));
            } else if name == "norm.bias" {
                tensors.push(("norms.3.bias".to_string(), shape.clone(), bytes.clone()));
            }
            tensors.push((name, shape, bytes));
        }
        tensors
    }

    #[test]
    fn meta_convnext_pytorch_load_reports_missing_file() {
        let device = Device::flex();
        let mut model = ConvNeXtConfig::new([1, 1, 1, 1], [4, 8, 16, 24]).init(&device);
        let _store = meta_convnext_pytorch_store("/nonexistent/dinov3_convnext.pth");

        let err = model
            .load_meta_pytorch("/nonexistent/dinov3_convnext.pth")
            .unwrap_err();
        assert!(matches!(err, MetaLoadError::Store(_)));
        assert!(!err.to_string().is_empty());
    }

    #[test]
    fn load_meta_pytorch_deduplicates_norms3_and_rejects_incomplete_without_mutating_self() {
        let device = Device::flex();
        let config =
            ConvNeXtConfig::new([1, 1, 1, 1], [4, 8, 16, 24]).with_layer_scale_init_value(1.0);
        let source = config.init(&device);
        let base_tensors = export_meta_convnext_tensors(&source);

        // 1. Valid checkpoint with duplicate `norms.3.{weight,bias}` alias loads cleanly.
        let pth_ok = TempFile::new("ok.pth");
        write_pytorch_pth(pth_ok.path(), &base_tensors);
        let mut loaded = config.init(&device);
        let res = loaded.load_meta_pytorch(pth_ok.path()).unwrap();
        assert!(
            res.missing.is_empty() && res.unused.is_empty() && res.errors.is_empty(),
            "{res}"
        );
        let x = Tensor::arange(0..3 * 32 * 32, &device)
            .float()
            .reshape([1, 3, 32, 32])
            / 1000.0;
        loaded
            .forward(x.clone())
            .into_data()
            .assert_approx_eq::<f32>(&source.forward(x).into_data(), Tolerance::default());

        // 2. Reject missing tensor, shape mismatch, and extra unused tensor WITHOUT mutating `self`.
        let mut target = ConvNeXtConfig::new([2, 1, 1, 1], [4, 8, 16, 24])
            .with_layer_scale_init_value(1.0)
            .init(&device);
        let orig_pw = target.stages[0][0].pwconv1.weight.val().into_data();
        let orig_norm = target.norm.gamma.val().into_data();

        // Depth mismatch ([1,1,1,1] into [2,1,1,1]) -> missing tensors
        let err = target.load_meta_pytorch(pth_ok.path()).unwrap_err();
        match err {
            MetaLoadError::Incomplete(res) => assert!(!res.missing.is_empty(), "{res}"),
            other => panic!("expected MetaLoadError::Incomplete for missing tensors, got {other:?}"),
        }
        assert_eq!(target.stages[0][0].pwconv1.weight.val().into_data(), orig_pw);
        assert_eq!(target.norm.gamma.val().into_data(), orig_norm);

        // Shape mismatch on `norm.weight`
        let mut target_same = config.init(&device);
        let same_pw = target_same.stages[0][0].pwconv1.weight.val().into_data();
        let same_norm = target_same.norm.gamma.val().into_data();
        let mut bad_shape = base_tensors.clone();
        for (name, shape, bytes) in &mut bad_shape {
            if name == "norm.weight" || name == "norms.3.weight" {
                *shape = vec![12];
                *bytes = vec![0u8; 12 * 4];
            }
        }
        let pth_shape = TempFile::new("bad_shape.pth");
        write_pytorch_pth(pth_shape.path(), &bad_shape);
        let err = target_same.load_meta_pytorch(pth_shape.path()).unwrap_err();
        match err {
            MetaLoadError::Incomplete(res) => assert!(!res.errors.is_empty(), "{res}"),
            other => panic!("expected MetaLoadError::Incomplete for shape mismatch, got {other:?}"),
        }
        assert_eq!(
            target_same.stages[0][0].pwconv1.weight.val().into_data(),
            same_pw
        );
        assert_eq!(target_same.norm.gamma.val().into_data(), same_norm);

        // Extra unused tensor
        let mut extra = base_tensors;
        extra.push(("unexpected.weight".to_string(), vec![2], vec![0u8; 8]));
        let pth_extra = TempFile::new("extra.pth");
        write_pytorch_pth(pth_extra.path(), &extra);
        let err = target_same.load_meta_pytorch(pth_extra.path()).unwrap_err();
        match err {
            MetaLoadError::Incomplete(res) => assert!(!res.unused.is_empty(), "{res}"),
            other => panic!("expected MetaLoadError::Incomplete for unused tensor, got {other:?}"),
        }
        assert_eq!(
            target_same.stages[0][0].pwconv1.weight.val().into_data(),
            same_pw
        );
        assert_eq!(target_same.norm.gamma.val().into_data(), same_norm);
    }
}

#[cfg(feature = "pytorch")]
#[test]
#[ignore = "requires Python with PyTorch and the dinov3 Python package"]
fn pytorch_cpu_parity_for_convnext_tiny_and_small() {
    use std::{
        env, fs,
        path::{Path, PathBuf},
        process::{self, Command},
    };

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct TempFileGuard(PathBuf);

    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn compare_f32_slice(label: &str, actual: &[f32], remaining: &mut &[[u8; 4]]) -> f32 {
        assert!(
            remaining.len() >= actual.len(),
            "{label}: reference truncated ({} < {})",
            remaining.len(),
            actual.len()
        );
        let (expected, rest) = remaining.split_at(actual.len());
        *remaining = rest;
        let mut max_error = 0.0_f32;
        for (i, (&a, bytes)) in actual.iter().zip(expected).enumerate() {
            let b = f32::from_le_bytes(*bytes);
            let error = (a - b).abs();
            assert!(
                error <= 2e-4 + 1e-5 * b.abs(),
                "{label} element {i}: {a} vs {b} (err {error})"
            );
            max_error = max_error.max(error);
        }
        max_error
    }

    const PY_SCRIPT: &str = r#"
import sys
from pathlib import Path
import torch

arch, ckpt_path = sys.argv[1], sys.argv[2]
repo_dinov3 = Path.cwd() / "dinov3"
if repo_dinov3.is_dir():
    sys.path.insert(0, str(repo_dinov3))
from dinov3.hub import backbones

torch.set_num_threads(2)
torch.manual_seed(0)
model = getattr(backbones, f"dinov3_{arch}")(pretrained=False).eval()

# Populate non-trivial deterministic values for LayerNorms, biases, and LayerScale gamma
# so every ConvNeXt block and the deduplicated `norms.3` / `norm` alias affect outputs strongly.
with torch.no_grad():
    for name, param in model.named_parameters():
        if name.endswith(".gamma"):
            param.normal_(0.0, 0.1)
        elif name.endswith(".bias"):
            param.normal_(0.0, 0.05)
        elif name.endswith(".weight") and param.ndim == 1:
            param.normal_(1.0, 0.1)

assert model.norms[3] is model.norm
sd = model.state_dict()
assert "norm.weight" in sd and "norms.3.weight" in sd
torch.save(sd, ckpt_path)

with torch.inference_mode():
    image = ((torch.arange(2 * 3 * 68 * 100) % 251).float() / 125.0 - 1.0).reshape(2, 3, 68, 100)
    features = model.forward_features(image)
    for key in ("x_norm_clstoken", "x_norm_patchtokens", "x_prenorm"):
        sys.stdout.buffer.write(features[key].contiguous().numpy().astype("<f4").tobytes())

    layers = model.get_intermediate_layers(
        image,
        n=[0, 1, 2, 3],
        reshape=True,
        return_class_token=True,
        norm=True,
    )
    for patches_2d, cls_token in layers:
        sys.stdout.buffer.write(patches_2d.contiguous().numpy().astype("<f4").tobytes())
        sys.stdout.buffer.write(cls_token.contiguous().numpy().astype("<f4").tobytes())
"#;

    let device = env::var_os("BURN_DEVICE").map_or_else(Device::flex, |_| Device::default());
    let python = env::var_os("PYTHON").unwrap_or_else(|| "python3".into());
    let target_root = env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
    let temp_dir = target_root
        .join("tmp-builds")
        .join(format!("convnext-parity-{}", process::id()));
    fs::create_dir_all(&temp_dir).unwrap();
    let _dir_guard = TempDirGuard(temp_dir.clone());

    let image = (Tensor::arange(0..2 * 3 * 68 * 100, &device)
        .remainder_scalar(251)
        .float()
        / 125.0
        - 1.0)
        .reshape([2, 3, 68, 100]);

    for (name, builder, expected_applied) in [
        (
            "convnext_tiny",
            convnext_tiny as fn(&Device) -> ConvNeXt,
            180usize,
        ),
        ("convnext_small", convnext_small, 342usize),
    ] {
        let ckpt_path = temp_dir.join(format!("{name}.pth"));
        let _file_guard = TempFileGuard(ckpt_path.clone());

        let reference = Command::new(&python)
            .args(["-B", "-c", PY_SCRIPT, name])
            .arg(&ckpt_path)
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .unwrap();
        assert!(
            reference.status.success(),
            "Python reference failed for {name}:\n{}",
            String::from_utf8_lossy(&reference.stderr)
        );
        let (mut remaining, trailing_bytes) = reference.stdout.as_chunks::<4>();
        assert!(
            trailing_bytes.is_empty(),
            "incomplete float bytes in {name} reference"
        );

        let mut model = builder(&device);
        let loaded = model.load_meta_pytorch(&ckpt_path).unwrap();
        assert!(loaded.unused.is_empty(), "{name} unused tensors: {loaded}");
        assert!(
            loaded.missing.is_empty(),
            "{name} missing tensors: {loaded}"
        );
        assert!(loaded.errors.is_empty(), "{name} load errors: {loaded}");
        assert_eq!(loaded.applied.len(), expected_applied, "{name}: {loaded}");

        let features = model.forward_features(image.clone());
        assert_eq!(features.patch_grid, [2, 3]);
        assert!(features.storage_tokens.is_none());

        let cls_err = compare_f32_slice(
            &format!("{name} x_norm_clstoken"),
            &features
                .cls_token
                .clone()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            &mut remaining,
        );
        let patch_err = compare_f32_slice(
            &format!("{name} x_norm_patchtokens"),
            &features
                .patch_tokens
                .clone()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            &mut remaining,
        );
        let prenorm_err = compare_f32_slice(
            &format!("{name} x_prenorm"),
            &features
                .prenorm
                .clone()
                .into_data()
                .try_into_vec::<f32>()
                .unwrap(),
            &mut remaining,
        );

        let layers = model.get_intermediate_layers(
            image.clone(),
            LayerSelection::Indices(&[0, 1, 2, 3]),
            true,
        );
        assert_eq!(layers.len(), 4);
        let expected_grids = [[17, 25], [8, 12], [4, 6], [2, 3]];
        let mut inter_max_err = 0.0_f32;
        for (stage, layer) in layers.iter().enumerate() {
            assert_eq!(layer.patch_grid, expected_grids[stage]);
            let p2d = layer.patch_tokens_2d();
            let err_p = compare_f32_slice(
                &format!("{name} stage {stage} patch_tokens_2d"),
                &p2d.into_data().try_into_vec::<f32>().unwrap(),
                &mut remaining,
            );
            let err_c = compare_f32_slice(
                &format!("{name} stage {stage} cls_token"),
                &layer
                    .cls_token
                    .clone()
                    .into_data()
                    .try_into_vec::<f32>()
                    .unwrap(),
                &mut remaining,
            );
            inter_max_err = inter_max_err.max(err_p).max(err_c);
        }
        assert!(
            remaining.is_empty(),
            "{name}: {} unconsumed float values",
            remaining.len()
        );

        // Also confirm `forward` and `forward_cls` agree with `forward_features`.
        let forward = model.forward(image.clone());
        let forward_cls = model.forward_cls(image.clone());
        assert_eq!(
            forward.clone().select_dim::<2>(1, 0).into_data(),
            features.cls_token.clone().into_data()
        );
        assert_eq!(
            forward.narrow(1, 1, 6).into_data(),
            features.patch_tokens.into_data()
        );
        forward_cls
            .into_data()
            .assert_approx_eq::<f32>(&features.cls_token.into_data(), Tolerance::default());

        eprintln!(
            "{name} PyTorch CPU parity max errors: cls={cls_err:.7}, patches={patch_err:.7}, prenorm={prenorm_err:.7}, intermediate={inter_max_err:.7}"
        );
    }
}
