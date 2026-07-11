#!/bin/bash
# Fine-tune Step 2: CTC end-to-end, all layers unfrozen
# Resumes from Step 1 checkpoint
# --resume_finetuning loads checkpoint.pth from output_dir
# No --new_class_embedding needed (already done in Step 1)

python finetuning.py \
	--device cuda:0 \
	--resume_finetuning \
	--random_erasing \
	--output_dir logs/trilingual_finetune_step1 \
	-c config/Trilingual_CTC.py \
	--dataset_file trilingual_real \
	--save_results \
	--num_workers 4 \
	--options dn_scalar=100 embed_init_tgt=TRUE \
	dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False \
	dn_box_noise_scale=1.0 \
	lr=1e-5 lr_backbone=1e-5 max_iterations=1200000 \
	batch_size=8 epochs=140