"""
Evaluate the synthetic pre-trained checkpoint on 10% of real trilingual data.
Computes CER overall and per-language (English / Tamil / Sinhala).

Usage:
    cd /Users/hjanarthanan-m16pro/Documents/FYP/DTLR
    python eval_pretrained_real.py \
        --weights logs/checkpoint_synthetic_pretrain.pth \
        --config config/Trilingual.py \
        --data_dir util/datasets/real_images_trilingual/train \
        --sample_frac 0.1 \
        --seed 42
"""

import os, sys, json, random, argparse
import numpy as np
import torch
import editdistance
from PIL import Image

# ── path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "util", "datasets"))

from util.slconfig import SLConfig
from finetuning import build_model_main
import datasets.transforms as T

# ── charset language ranges ────────────────────────────────────────────────────
# English/symbols: 0–94 | Tamil: 95–406 | Sinhala: 407–1205
ENGLISH_RANGE = (0, 94)
TAMIL_RANGE   = (95, 406)
SINHALA_RANGE = (407, 1205)

def lang_of(label_id):
    if label_id <= ENGLISH_RANGE[1]:
        return "english"
    elif label_id <= TAMIL_RANGE[1]:
        return "tamil"
    else:
        return "sinhala"

# ── image transform (same as val in training) ─────────────────────────────────
def get_transform():
    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return T.Compose([T.RandomResize([800], max_size=1333), normalize])

# ── model output → predicted label list ──────────────────────────────────────
@torch.no_grad()
def decode_output(outputs, charset):
    pred_logits = outputs["pred_logits"]   # [1, num_queries, num_classes]
    pred_boxes  = outputs["pred_boxes"]    # [1, num_queries, 4]

    # sort queries by x-centre
    __, idx = torch.sort(pred_boxes[:, :, 0])
    sorted_logits = torch.gather(
        pred_logits, 1,
        idx.unsqueeze(-1).expand(-1, -1, pred_logits.shape[-1])
    ).sigmoid()   # [1, Q, C]

    C = sorted_logits.shape[-1]
    new_logits = torch.zeros(1, sorted_logits.shape[1], C + 1).to(sorted_logits.device)
    new_logits[:, :, 1:] = sorted_logits

    eps = 0.03 / C
    mask_bg = sorted_logits.sum(-1) < 1 - eps
    new_logits[:, :, 0][mask_bg]  = 1 - sorted_logits[mask_bg].sum(-1)
    new_logits[:, :, 0][~mask_bg] = eps
    new_logits[:, :, 1:][~mask_bg] = (
        (1 - eps) * sorted_logits[~mask_bg]
        / sorted_logits[~mask_bg].sum(-1).unsqueeze(-1)
    )

    pred = new_logits.max(-1)[1]   # [1, Q]
    mask = pred[0] != 0
    label_ids = [i.item() - 1 for i in pred[0][mask]]
    return label_ids


def cer(gt_ids, pred_ids):
    if len(gt_ids) == 0:
        return 1.0
    return editdistance.eval(gt_ids, pred_ids) / len(gt_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",     default="logs/checkpoint_synthetic_pretrain.pth")
    parser.add_argument("--config",      default="config/Trilingual.py")
    parser.add_argument("--data_dir",    default="util/datasets/real_images_trilingual/train")
    parser.add_argument("--sample_frac", type=float, default=0.1)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--device",      default=None,
                        help="cpu | cuda | mps (auto-detected if omitted)")
    args = parser.parse_args()

    # auto-detect best device
    if args.device is None:
        if torch.cuda.is_available():
            args.device = "cuda"
        elif torch.backends.mps.is_available():
            args.device = "mps"
        else:
            args.device = "cpu"
    print(f"Using device: {args.device}")

    # ── load charset ──────────────────────────────────────────────────────────
    charset_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "util", "datasets", "charset_trilingual.json"
    )
    with open(charset_path, encoding="utf-8") as f:
        charset = json.load(f)

    # ── build model ───────────────────────────────────────────────────────────
    model_args = SLConfig.fromfile(args.config)
    model_args.device    = args.device
    model_args.coco_path = ""
    model_args.fix_size  = False

    model, criterion, postprocessors = build_model_main(model_args)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    model.to(args.device)
    print(f"Loaded checkpoint: {args.weights}")

    # ── collect & sample ──────────────────────────────────────────────────────
    all_ids = sorted(
        int(fn[:-4]) for fn in os.listdir(args.data_dir) if fn.endswith(".jpg")
    )
    random.seed(args.seed)
    n = max(1, int(len(all_ids) * args.sample_frac))
    sample_ids = random.sample(all_ids, n)
    print(f"Evaluating {n}/{len(all_ids)} samples (frac={args.sample_frac})\n")

    transform = get_transform()

    # ── eval loop ─────────────────────────────────────────────────────────────
    cer_all  = []
    cer_lang = {"english": [], "tamil": [], "sinhala": []}
    skipped  = 0

    for idx, sid in enumerate(sample_ids):
        img_path  = os.path.join(args.data_dir, f"{sid}.jpg")
        json_path = os.path.join(args.data_dir, f"{sid}.json")

        image = Image.open(img_path).convert("RGB")
        with open(json_path, encoding="utf-8") as f:
            lj = json.load(f)

        gt_labels = lj["labels"]
        orig_size  = lj["orig_size"]   # [H, W]

        targets = {
            "boxes":     torch.tensor(lj["boxes"], dtype=torch.float32),
            "labels":    torch.tensor(gt_labels,   dtype=torch.int64),
            "orig_size": torch.tensor(orig_size,   dtype=torch.int64),
            "size":      torch.tensor(orig_size,   dtype=torch.int64),
            "image_id":  torch.tensor(sid,         dtype=torch.int64),
            "idx":       torch.tensor(sid,         dtype=torch.int64),
        }

        try:
            image_t, _ = transform(image, targets)
        except Exception:
            skipped += 1
            continue

        with torch.no_grad():
            try:
                output = model(image_t.unsqueeze(0).to(args.device))
            except Exception:
                skipped += 1
                continue

        pred_ids = decode_output(output, charset)
        c = cer(gt_labels, pred_ids)
        cer_all.append(c)

        # dominant language in GT
        lang_counts = {"english": 0, "tamil": 0, "sinhala": 0}
        for lbl in gt_labels:
            lang_counts[lang_of(lbl)] += 1
        dominant = max(lang_counts, key=lang_counts.get)
        cer_lang[dominant].append(c)

        if (idx + 1) % 50 == 0 or (idx + 1) == n:
            print(f"  [{idx+1:>4}/{n}]  CER so far: {np.mean(cer_all):.4f}")

    # ── print results ─────────────────────────────────────────────────────────
    print("\n" + "="*50)
    print(f"Overall CER : {np.mean(cer_all):.4f}  (n={len(cer_all)}, skipped={skipped})")
    for lang, cers in cer_lang.items():
        if cers:
            print(f"  {lang:10s} CER: {np.mean(cers):.4f}  (n={len(cers)})")
    print("="*50)

    # ── save results ──────────────────────────────────────────────────────────
    out = {
        "checkpoint":  args.weights,
        "data_dir":    args.data_dir,
        "sample_frac": args.sample_frac,
        "n_samples":   len(cer_all),
        "skipped":     skipped,
        "overall_cer": float(np.mean(cer_all)),
        "per_language": {k: float(np.mean(v)) if v else None for k, v in cer_lang.items()}
    }
    os.makedirs("logs", exist_ok=True)
    out_path = "logs/eval_pretrained_real.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()