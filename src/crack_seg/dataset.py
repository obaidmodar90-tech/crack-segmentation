from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def list_pairs(img_dir, lab_dir):
    img_dir, lab_dir = Path(img_dir), Path(lab_dir)
    pairs = []
    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        lab_path = lab_dir / (img_path.stem + ".png")
        if not lab_path.exists():
            raise FileNotFoundError(f"No mask for {img_path.name}: {lab_path}")
        pairs.append((img_path, lab_path))
    return pairs


def split_pairs(pairs, val_fraction=0.2, seed=42):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    n_val = int(len(pairs) * val_fraction)
    val = [pairs[i] for i in order[:n_val]]
    train = [pairs[i] for i in order[n_val:]]
    return train, val


def _pad(img, mask, height, width):
    ph = max(height - img.shape[0], 0)
    pw = max(width - img.shape[1], 0)
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    return img, mask


class CrackDataset(Dataset):
    def __init__(self, pairs, train=False, crop_size=384):
        self.pairs = pairs
        self.train = train
        self.crop_size = crop_size
        self.augment = A.Compose([
            A.RandomCrop(height=crop_size, width=crop_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.5),
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, lab_path = self.pairs[idx]

        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(lab_path), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8)

        if self.train:
            img, mask = _pad(img, mask, self.crop_size, self.crop_size)
            out = self.augment(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        else:
            h, w = mask.shape
            img, mask = _pad(img, mask, h + (-h) % 32, w + (-w) % 32)

        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD

        img = torch.from_numpy(img.transpose(2, 0, 1))
        mask = torch.from_numpy(mask).unsqueeze(0).float()
        return img, mask