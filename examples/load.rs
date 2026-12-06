use burn::tensor::{Device, Tensor};
use burn_dinov3::{LayerSelection, PretrainNormalization, vit_small};

fn main() {
    let device = Device::default();

    let mut dino = vit_small(16, &device);
    let result = dino
        .load_meta_pytorch("models/dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
        .unwrap();
    println!("{result}");

    let image = PretrainNormalization::Lvd1689m.normalize(Tensor::zeros([1, 3, 256, 256], &device));
    let features = dino.forward_features(image.clone(), None);
    println!(
        "CLS {:?}, storage {:?}, patches {:?}, 2D patches {:?}",
        features.cls_token.dims(),
        features.storage_tokens.as_ref().map(Tensor::dims),
        features.patch_tokens.dims(),
        features.patch_tokens_2d().dims(),
    );

    let layers = dino.get_intermediate_layers(image, LayerSelection::Last(4), true);
    println!(
        "Extracted {} intermediate layers, last 2D map {:?}",
        layers.len(),
        layers.last().unwrap().patch_tokens_2d().dims(),
    );
}
