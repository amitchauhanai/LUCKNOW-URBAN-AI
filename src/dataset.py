import re
import os
import cv2
import torch
import numpy as np
from datetime import datetime
from pathlib import Path
from torch.utils.data import Dataset


def _parse_date_from_filename(name):
    # Try to find date patterns like mm:dd:yyyy or mm-dd-yyyy or yyyy-mm-dd
    patterns = [r"(\d{1,2}[:\-]\d{1,2}[:\-]\d{4})",
                r"(\d{4}[:\-]\d{1,2}[:\-]\d{1,2})",
                r"(\d{8})"]

    fmts = ["%m:%d:%Y", "%m-%d-%Y", "%Y-%m-%d", "%Y%m%d", "%m%d%Y"]

    for pat in patterns:
        m = re.search(pat, name)
        if m:
            s = m.group(1)
            for fmt in fmts:
                try:
                    return datetime.strptime(s, fmt)
                except Exception:
                    continue

    return None


class LucknowDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        image_size=(512, 512),
        extensions=(".png", ".jpg", ".jpeg", ".tif", ".tiff"),
        sort_by_date=False,
        transform=None,
        files=None,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = tuple(image_size)
        self.extensions = extensions
        self.transform = transform

        if files is None:
            files = [f for f in os.listdir(image_dir) if os.path.splitext(f)[1].lower() in extensions]
            # keep only files that have a corresponding mask file
            existing = []
            for f in files:
                mask_path = os.path.join(mask_dir, f)
                if os.path.exists(mask_path):
                    existing.append(f)
                else:
                    # try common alternate extensions for mask (png/jpg)
                    name_wo_ext = os.path.splitext(f)[0]
                    found = False
                    for ext in extensions:
                        alt = os.path.join(mask_dir, name_wo_ext + ext)
                        if os.path.exists(alt):
                            existing.append(f)
                            found = True
                            break
                    if not found:
                        print(f"Warning: mask not found for image {f}, skipping")
            files = existing

        if sort_by_date:
            def keyfn(f):
                dt = _parse_date_from_filename(f)
                if dt:
                    return dt
                try:
                    return datetime.fromtimestamp((self.image_dir / f).stat().st_mtime)
                except Exception:
                    return datetime.min

            self.images = sorted(files, key=keyfn)
        else:
            self.images = sorted(files)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = self.image_dir / img_name
        mask_path = self.mask_dir / img_name
        if not mask_path.exists():
            matches = list(self.mask_dir.glob(f"{Path(img_name).stem}.*"))
            if matches:
                mask_path = matches[0]

        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), 0)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        # Ensure image and mask have the same spatial size before augmentation
        if (image.shape[0], image.shape[1]) != (self.image_size[0], self.image_size[1]):
            image = cv2.resize(image, (self.image_size[1], self.image_size[0]))

        if mask.shape[:2] != (self.image_size[0], self.image_size[1]):
            mask = cv2.resize(mask, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_NEAREST)

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        image = image.astype(np.float32) / 255.0

        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)
        mask = torch.tensor(mask, dtype=torch.long)

        return image, mask


def build_transforms(image_size=(512, 512), train=True):
    import albumentations as A

    height, width = image_size
    # common normalization for models pretrained on ImageNet
    normalize = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=1.0)

    if train:
        return A.Compose([
            A.Resize(height, width, interpolation=cv2.INTER_LINEAR),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=25, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=10, p=0.25),
            A.GaussNoise(var_limit=(5.0, 30.0), p=0.2),
            normalize,
        ])

    return A.Compose([A.Resize(height, width, interpolation=cv2.INTER_LINEAR), normalize])


def make_file_splits(image_dir, val_ratio=0.2, seed=42, extensions=(".png", ".jpg", ".jpeg", ".tif", ".tiff")):
    files = sorted([f.name for f in Path(image_dir).iterdir() if f.suffix.lower() in extensions])
    rng = np.random.default_rng(seed)
    shuffled = files.copy()
    rng.shuffle(shuffled)
    val_count = max(1, int(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0
    return shuffled[val_count:], shuffled[:val_count]
