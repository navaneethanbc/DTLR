#!/bin/bash
# Recovery fine-tune: 5 epochs on synthetic data starting from recovered checkpoint
# Purpose: re-learn the ~12 zeroed model weights (decoder cross-attn, encoder FFN layer 5)
# Cost: ~$4-5, ~10 hours on A10

python3 main_synthetic.py \
    --output_dir logs/trilingual_recovery \
    -c config/Trilingual.py \
    --dataset_file trilingual \
    --pretrain_model_path logs/checkpoint_recovered.pth \
    --save_results \
    --options dn_scalar=100 embed_init_tgt=TRUE \
    dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False \
    dn_box_noise_scale=1.0 epochs=5 batch_size=8 random_erasing=True