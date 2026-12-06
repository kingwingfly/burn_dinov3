use burn::{
    module::Module,
    tensor::{Device, Tensor},
};
use burn_dinov3::{PretrainNormalization, QkvLora, vit_small};

fn main() {
    let device = Device::default().autodiff();

    let mut dino = vit_small(16, &device);
    let result = dino
        .load_meta_pytorch("models/dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
        .unwrap();
    println!("{result}");

    // Attach Q/V-only LoRA adapters to every fused QKV projection while keeping base weights
    // and training flags frozen.
    let dino = dino
        .freeze()
        .apply_reparameterization(QkvLora::new(8, 16.0));

    // Alternatively, adapt standard linear layers with Burn's built-in LoRA:
    //   use burn::module::Lora;
    //   use burn_dinov3::{all_linear_weights, attention_weights, mlp_weights};
    //   let dino = dino
    //       .freeze()
    //       .apply_lora(Lora::new(8, 16.0).set_param_group(attention_weights()));
    //   // Or target MLP blocks with `mlp_weights()` or all linear projections with `all_linear_weights()`.

    let image = PretrainNormalization::Lvd1689m.normalize(Tensor::zeros([1, 3, 256, 256], &device));
    let tokens = dino.forward(image.clone(), None);
    println!("LoRA training token shape {:?}", tokens.dims());

    // After fine-tuning, fold adapters back into dense weights for zero-overhead inference.
    let merged = dino.valid().materialize();
    let eval_tokens = merged.forward(image.without_autodiff(), None);
    println!("Merged inference token shape {:?}", eval_tokens.dims());
}
