#!/bin/bash
# Fine-tune Step 1: freeze backbone + encoder + decoder, train ONLY classification head
# Uses CTC loss, optimizer only updates class_embed + label_enc
# 20K iterations on real trilingual data
#
# CRITICAL: --new_class_embedding --smart_mapping are REQUIRED even with same charset.
# They trigger the code path that:
#   1. Rebuilds optimizer to only update class head params
#   2. Keeps bbox regression frozen (prevents CTC collapse)
#
# --path_old_charset must point to the SAME trilingual charset used in pre-training.

python finetuning.py \
	--device cuda:0 \
	--resume logs/checkpoint_recovery.pth \
	--new_class_embedding --smart_mapping \
	--path_old_charset util/datasets/charset_trilingual.json \
	--random_erasing \
	--output_dir logs/trilingual_finetune_step1 \
	-c config/Trilingual_CTC.py \
	--dataset_file trilingual_real \
	--save_results \
	--num_workers 4 \
	--options dn_scalar=100 embed_init_tgt=TRUE \
	dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False \
	dn_box_noise_scale=1.0 \
	lr=1e-5 lr_backbone=1e-10 max_iterations=20000 \
	batch_size=8 epochs=10