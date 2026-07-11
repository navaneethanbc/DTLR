python3.14 main_synthetic.py \
	--device mps \
	--output_dir logs/trilingual_local_test \
	-c config/Trilingual.py \
	--dataset_file trilingual \
	--save_results \
	--options dn_scalar=100 embed_init_tgt=TRUE \
	dn_label_coef=1.0 dn_bbox_coef=1.0 use_ema=False \
	dn_box_noise_scale=1.0 epochs=5 batch_size=2 \
	max_samples=2000
