"""PyTorch datasets and transforms for fixed IRIS partitions."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode


def evaluation_transform(cfg):
    prep = cfg["preprocessing"]
    return T.Compose([T.Resize(prep["resize"]), T.CenterCrop(prep["crop"]),
                      T.ToTensor(), T.Normalize(prep["mean"], prep["std"])])


class GradingDataset(Dataset):
    def __init__(self, rows, cfg, domain_map, training=False, mask_paths=None, record=None):
        self.rows = rows
        self.domain_map = domain_map
        self.training = training
        self.gdrnet = cfg["model"]["algorithm"] == "GDRNet"
        self.mask_paths = mask_paths or {}
        self.record = record
        prep = cfg["preprocessing"]
        if not training:
            self.transform = evaluation_transform(cfg)
        elif self.gdrnet:
            self.transform = T.Compose([T.Resize(prep["resize"]),
                T.ColorJitter(brightness=1, contrast=1, saturation=1, hue=0.05), T.ToTensor()])
        else:
            self.transform = T.Compose([T.RandomResizedCrop(prep["crop"], scale=(0.7, 1.0)),
                T.RandomHorizontalFlip(), T.ColorJitter(0.3, 0.3, 0.3, 0.3), T.RandomGrayscale(),
                T.ToTensor(), T.Normalize(prep["mean"], prep["std"])])
        self.mask_transform = T.Compose([T.Resize(prep["resize"], interpolation=InterpolationMode.NEAREST), T.ToTensor()])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["_image_path"]) as opened:
            image = self.transform(opened.convert("RGB"))
        item = {"image": image, "label": row["label"], "domain": self.domain_map[row["domain"]],
                "dataset": row["domain"], "id": row["id"]}
        if self.training and self.gdrnet:
            mask_path = Path(self.record) / self.mask_paths[row["id"]]
            with Image.open(mask_path) as opened:
                item["mask"] = self.mask_transform(opened.convert("L"))
        return item


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(rows, cfg, domain_map, device, training=False, mask_paths=None, record=None, generator=None):
    dataset = GradingDataset(rows, cfg, domain_map, training, mask_paths, record)
    return DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=training,
                      num_workers=cfg["training"]["num_workers"], pin_memory=device.type == "cuda",
                      worker_init_fn=seed_worker, generator=generator, drop_last=False)
