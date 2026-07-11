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


class TrilingualSynthetic(Dataset):
    def __init__(
        self,
        mode,
        transform=transforms.ToTensor(),
        target_transform=None,
        max_samples=None,
    ):
        """
        mode: train, valid / val
        Loads pre-generated .jpg + .json pairs from
          DTLR/util/datasets/synthetic_images_trilingual/{mode}/
        """
        if mode == "val":
            mode = "valid"
        self.mode = mode
        self._transforms = transform
        self.charset = charset_trilingual

        self.data_dir = os.path.join(
            current_dir, "synthetic_images_trilingual", mode
        )

        # Count available samples by listing .jpg files
        self.sample_ids = sorted(
            int(fn[:-4])
            for fn in os.listdir(self.data_dir)
            if fn.endswith(".jpg")
        )
        if max_samples is not None:
            self.sample_ids = self.sample_ids[:max_samples]
        self.num_samples = len(self.sample_ids)

        # prop=1: we already have 90K unique pre-generated samples (vs ~5K in
        # other DTLR datasets that use prop=10 to inflate a small set).
        self.prop = 1

    def generates_synthetic_data(self):
        pass  # pre-generated; nothing to regenerate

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
                    T.GaussianBlur(kernel=(3, 3), sigma=(1, 1)),
                    normalize,
                ]
            )
    elif image_set in ("val", "valid"):
        return T.Compose(
            [T.RandomResize(scales[-1:], max_size=max_size), normalize]
        )


def build_synthetic_trilingual(image_set, args):
    transform = make_coco_transforms(image_set, args=args)
    max_samples = getattr(args, "max_samples", None)
    return TrilingualSynthetic(image_set, transform, max_samples=max_samples)
