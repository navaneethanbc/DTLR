import os, sys

if __name__ == "__main__":
    sys.path.append(os.path.dirname(sys.path[0]))
import torch
import json
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import datasets.transforms as T

current_dir = os.path.dirname(os.path.abspath(__file__))

if "dataset" not in current_dir:
    current_dir = os.path.join(current_dir, "dataset")
else:
    current_dir = os.path.join(current_dir, ".")

with open(os.path.join(current_dir, "charset_trilingual.json"), "r", encoding="utf-8") as f:
    charset_trilingual = json.load(f)


class TrilingualReal(Dataset):
    def __init__(
        self,
        mode,
        transform=transforms.ToTensor(),
        target_transform=None,
    ):
        """
        mode: train, val
        Loads pre-generated .jpg + .json pairs from
          DTLR/util/datasets/real_images_trilingual/{mode}/
        """
        self.mode = mode
        self._transforms = transform
        self.charset = charset_trilingual

        self.data_dir = os.path.join(
            current_dir, "real_images_trilingual", mode
        )

        # Count available samples by listing .jpg files, skip empty annotations
        self.sample_ids = []
        for fn in os.listdir(self.data_dir):
            if not fn.endswith(".jpg"):
                continue
            sid = int(fn[:-4])
            jpath = os.path.join(self.data_dir, f"{sid}.json")
            if os.path.exists(jpath):
                with open(jpath, "r", encoding="utf-8") as fj:
                    lj = json.load(fj)
                if len(lj.get("labels", [])) > 0:
                    self.sample_ids.append(sid)
        self.sample_ids.sort()
        self.num_samples = len(self.sample_ids)
        self.prop = 1

    def __len__(self):
        return self.num_samples * self.prop

    def __getitem__(self, idx):
        real_idx = self.sample_ids[idx % len(self.sample_ids)]

        image = Image.open(
            os.path.join(self.data_dir, f"{real_idx}.jpg")
        ).convert("RGB")

        with open(
            os.path.join(self.data_dir, f"{real_idx}.json"),
            "r",
            encoding="utf-8",
        ) as f:
            lj = json.load(f)

        labels = {}
        labels["labels"]    = torch.tensor(lj["labels"],    dtype=torch.int64)
        labels["boxes"]     = torch.tensor(lj["boxes"],     dtype=torch.float32)
        labels["orig_size"] = torch.tensor(lj["orig_size"], dtype=torch.int64)
        labels["size"]      = labels["orig_size"]
        labels["image_id"]  = torch.tensor(lj["idx"],       dtype=torch.int64)
        labels["img_idx"]   = torch.tensor([lj["idx"]],     dtype=torch.int64)
        labels["idx"]       = torch.tensor(lj["idx"],       dtype=torch.int64)

        image, labels = self._transforms(image, labels)
        return image, labels


def make_coco_transforms(image_set, fix_size=False, args=None):
    normalize = T.Compose(
        [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )

    scales         = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]
    max_size       = 1333
    scales2_resize = [400, 500, 600]
    scales2_crop   = [384, 600]

    scales         = getattr(args, "data_aug_scales",        scales)
    max_size       = getattr(args, "data_aug_max_size",      max_size)
    scales2_resize = getattr(args, "data_aug_scales2_resize", scales2_resize)
    scales2_crop   = getattr(args, "data_aug_scales2_crop",  scales2_crop)
    random_erasing = getattr(args, "random_erasing",         False)

    data_aug_scale_overlap = getattr(args, "data_aug_scale_overlap", None)
    if data_aug_scale_overlap is not None and data_aug_scale_overlap > 0:
        data_aug_scale_overlap = float(data_aug_scale_overlap)
        scales         = [int(i * data_aug_scale_overlap) for i in scales]
        max_size       = int(max_size * data_aug_scale_overlap)
        scales2_resize = [int(i * data_aug_scale_overlap) for i in scales2_resize]
        scales2_crop   = [int(i * data_aug_scale_overlap) for i in scales2_crop]

    if fix_size:
        return T.Compose(
            [T.RandomResize([(max_size, max(scales))]), normalize]
        )

    if image_set == "train":
        if random_erasing:
            return T.Compose(
                [
                    T.RandomSelect(
                        T.RandomResize(scales, max_size=max_size),
                        T.Compose([T.RandomResize(scales, max_size=max_size)]),
                    ),
                    normalize,
                    T.RandomErasingFullVertical(p=0.5, scale=(0.02, 0.05), ratio=(3, 6)),
                    T.RandomErasingFullVertical(p=0.5, scale=(0.02, 0.05), ratio=(3, 6)),
                    T.RandomErasingFullVertical(p=0.5, scale=(0.02, 0.05), ratio=(3, 6)),
                    T.RandomErasingFullVertical(p=0.5, scale=(0.02, 0.05), ratio=(3, 6)),
                    T.RandomErasingFullVertical(p=0.5, scale=(0.02, 0.05), ratio=(3, 6)),
                    T.RandomErasing(p=0.5, scale=(0.01, 0.02), ratio=(0.1, 1)),
                    T.RandomErasing(p=0.5, scale=(0.01, 0.02), ratio=(0.1, 1)),
                    T.RandomErasing(p=0.5, scale=(0.01, 0.02), ratio=(0.1, 1)),
                    T.RandomErasing(p=0.5, scale=(0.01, 0.02), ratio=(0.1, 1)),
                ]
            )
        else:
            return T.Compose(
                [
                    T.RandomSelect(
                        T.RandomResize(scales, max_size=max_size),
                        T.Compose([T.RandomResize(scales, max_size=max_size)]),
                    ),
                    normalize,
                ]
            )
    elif image_set in ("val", "valid"):
        return T.Compose(
            [T.RandomResize(scales[-1:], max_size=max_size), normalize]
        )


def build_trilingual_real(image_set, args):
    transform = make_coco_transforms(image_set, args=args)
    return TrilingualReal(image_set, transform)