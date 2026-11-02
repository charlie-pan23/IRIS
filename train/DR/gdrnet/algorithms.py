"""Selected ERM/GDRNet paths adapted from chehx/DGDR/algorithms.py."""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T

from . import resnet
from .fundusaug import Compose, Sharpness, Halo, Hole, Spot, Blur
from .losses import DahLoss


class GradingModel(nn.Module):
    def __init__(self, cfg, initialize=True):
        super().__init__()
        factory = getattr(resnet, cfg["model"]["backbone"])
        pretrained = initialize and cfg["model"]["initialization"] == "imagenet"
        self.network = factory(pretrained=pretrained)
        self.classifier = nn.Linear(self.network.out_features(), 5)

    def forward(self, images):
        return self.classifier(self.network(images))


class TrainingMethod(nn.Module):
    def __init__(self, cfg, model, rows, source_domains):
        super().__init__()
        self.cfg = cfg
        self.model = model
        self.is_gdrnet = cfg["model"]["algorithm"] == "GDRNet"
        domain_counts = Counter(row["domain"] for row in rows)
        labels = Counter(row["label"] for row in rows)
        self.training_statistics = {"domain_counts": {domain: domain_counts[domain] for domain in source_domains},
                                    "label_counts": [labels[i] for i in range(5)]}
        if self.is_gdrnet:
            self.criterion = DahLoss([domain_counts[domain] for domain in source_domains],
                                     [labels[i] for i in range(5)], cfg["gdrnet"])
            probability = cfg["gdrnet"]["augmentation_probability"]
            self.artifacts = Compose([Sharpness(prob=probability), Halo(256, prob=probability),
                                      Hole(256, prob=probability), Spot(256, prob=probability),
                                      Blur(prob=probability)])
            prep = cfg["preprocessing"]
            self.post = T.Compose([T.RandomCrop(prep["crop"]), T.RandomHorizontalFlip(),
                                   T.RandomVerticalFlip(), T.Normalize(prep["mean"], prep["std"])])

    def loss(self, batch, epoch):
        images, labels = batch["image"], batch["label"]
        if not self.is_gdrnet:
            loss = F.cross_entropy(self.model(images), labels)
            return loss, {"loss": loss.detach().item(), "loss_supervised": loss.detach().item(),
                          "loss_contrastive": 0.0, "alpha": 0.0}
        augmented, masks = self.artifacts(images.clone(), batch["mask"].clone())
        augmented = self.post(augmented * masks)
        original = self.post(images)
        original_features = self.model.network(original)
        augmented_features = self.model.network(augmented)
        logits = self.model.classifier(augmented_features)
        alpha = max(0.0, 1.0 - (epoch - 1) / self.cfg["training"]["epochs"])
        return self.criterion(logits, original_features, augmented_features, labels, batch["domain"], alpha)
