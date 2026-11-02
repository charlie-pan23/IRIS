"""DGDR DahLoss with domain/class statistics computed from training rows only."""

import torch
from torch import nn
from torch.nn import functional as F

from .contrastive import SupConLoss


class DahLoss(nn.Module):
    def __init__(self, domain_counts, label_counts, settings):
        super().__init__()
        beta = settings["beta"]
        domains = torch.as_tensor(domain_counts, dtype=torch.float32)
        labels = torch.as_tensor(label_counts, dtype=torch.float32)
        if torch.any(domains <= 0) or domains.sum() <= 0 or labels.sum() <= 0:
            raise ValueError("DCR requires nonempty training domains and training labels.")
        domain_prob = (domains / domains.sum()).pow(beta)
        label_prob = (labels / labels.sum()).pow(beta)
        self.register_buffer("domain_prob", domain_prob / domain_prob.sum())
        self.register_buffer("label_prob", label_prob / label_prob.sum())
        self.scaling_factor = settings["scaling_factor"]
        self.contrastive = SupConLoss(temperature=settings["temperature"], reduction="none")

    def forward(self, logits, original_features, augmented_features, labels, domains, alpha):
        domain_weight = self.domain_prob[domains].clamp_min(1e-12).reciprocal()
        class_weight = self.label_prob[labels].clamp_min(1e-12).reciprocal()
        supervised = F.cross_entropy(logits, labels, reduction="none")
        supervised = (supervised * class_weight * domain_weight).mean()
        supervised = supervised / (domain_weight.mean() * class_weight.mean())
        features = F.normalize(torch.stack([original_features, augmented_features], dim=1), p=2, dim=2)
        unsupervised = self.contrastive(features).mean()
        loss = (1 - alpha) * supervised + alpha * unsupervised / self.scaling_factor
        return loss, {"loss": loss.detach().item(), "loss_supervised": supervised.detach().item(),
                      "loss_contrastive": unsupervised.detach().item(), "alpha": alpha}
