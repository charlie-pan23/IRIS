"""Offline RETFound features and complete APTOS2019 DR classification.

Adapted from rmaphoh/RETFound; see UPSTREAM.md for sources and changes.
"""

from argparse import Namespace
from collections.abc import Mapping
from functools import partial
from pathlib import Path
import math
import pickle

import timm
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode


ARCHITECTURE = "vit_large_patch14_dinov2.lvd142m"
APTOS_ARCHITECTURE = "vit_large_patch16_224"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def evaluation_transform(image_size=224):
    """Follow RETFound util/datasets.py, including bicubic centre cropping."""
    crop_pct = 224 / 256 if image_size <= 224 else 1.0
    resize_size = int(image_size / crop_pct)
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def interpolate_position_embedding(model, state):
    """Use the bicubic position interpolation from RETFound util/pos_embed.py."""
    position = state["pos_embed"]
    extra = model.pos_embed.shape[1] - model.patch_embed.num_patches
    original_grid = math.isqrt(position.shape[1] - extra)
    target_grid = math.isqrt(model.patch_embed.num_patches)
    if original_grid ** 2 != position.shape[1] - extra:
        raise ValueError("Checkpoint position embeddings do not form a square patch grid.")
    if original_grid != target_grid:
        prefix = position[:, :extra]
        patches = position[:, extra:].reshape(-1, original_grid, original_grid, position.shape[-1])
        patches = patches.permute(0, 3, 1, 2)
        patches = F.interpolate(patches, size=(target_grid, target_grid), mode="bicubic", align_corners=False)
        state["pos_embed"] = torch.cat((prefix, patches.permute(0, 2, 3, 1).flatten(1, 2)), dim=1)
    return {"source_grid": original_grid, "target_grid": target_grid,
            "interpolated": original_grid != target_grid, "mode": "bicubic", "align_corners": False}


class ProjectionHead(nn.Module):
    """Rebuild a saved DINO/iBOT projection head, without adding disease labels.

    This follows the DINOv2 DINOHead MLP, L2 normalisation and weight-normalised
    final layer. Dimensions are read from the supplied checkpoint tensors.
    Meta's source is licensed under Apache-2.0; see UPSTREAM.md.
    """

    def __init__(self, state):
        super().__init__()
        indices = sorted(int(key.split(".")[1]) for key in state if key.startswith("mlp.") and key.endswith(".weight"))
        layers = []
        for offset, index in enumerate(indices):
            if index != len(layers):
                raise ValueError("Unsupported projection-head layout; expected Linear/GELU layers.")
            output_dim, input_dim = state[f"mlp.{index}.weight"].shape
            layers.append(nn.Linear(input_dim, output_dim, bias=f"mlp.{index}.bias" in state))
            if offset < len(indices) - 1:
                layers.append(nn.GELU())
        self.mlp = nn.Sequential(*layers)
        output_dim, bottleneck_dim = state["last_layer.weight_v"].shape
        # Keep the checkpoint's original weight_g / weight_v parameter names.
        self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck_dim, output_dim, bias=False))
        self.load_state_dict(state, strict=True)

    def forward(self, features):
        projection = self.mlp(features)
        epsilon = 1e-6 if projection.dtype == torch.float16 else 1e-12
        return self.last_layer(F.normalize(projection, p=2, dim=-1, eps=epsilon))


def load_model(weights, image_size=224, include_pretraining_heads=False, model_type="auto"):
    """Select a complete checkpoint layout, without mixing the two encoders."""
    if model_type not in ("auto", "dinov2", "aptos2019"):
        raise ValueError(f"Unsupported model selection: {model_type}")
    try:
        # Official task checkpoints also save their argparse configuration.
        # Keep restricted loading; Namespace is a scoped, explicit allowlist.
        with torch.serialization.safe_globals([Namespace]):
            checkpoint = torch.load(Path(weights), map_location="cpu", weights_only=True, mmap=True)
    except pickle.UnpicklingError as error:
        raise ValueError("Checkpoint contains unsupported objects; restricted loading was retained.") from error
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected an official checkpoint dictionary.")
    detected = ("dinov2" if isinstance(checkpoint.get("teacher"), Mapping) else
                "aptos2019" if isinstance(checkpoint.get("model"), Mapping) else None)
    if detected is None:
        raise ValueError("Expected a DINOv2 'teacher' or APTOS2019 task 'model' state.")
    if model_type != "auto" and model_type != detected:
        raise ValueError(f"--model {model_type} does not match the checkpoint layout ({detected}).")
    if detected == "aptos2019":
        return _load_aptos(checkpoint, image_size, include_pretraining_heads)
    return _load_dinov2(checkpoint, image_size, include_pretraining_heads)


def _load_aptos(checkpoint, image_size, include_pretraining_heads):
    """Restore the task-trained ViT-L/16 and its own five-class linear head."""
    if include_pretraining_heads:
        raise ValueError("APTOS2019 has a DR classifier, not DINO/iBOT heads; omit --include-pretraining-heads.")
    if image_size != 224:
        raise ValueError("APTOS2019 inference requires its trained --image-size 224.")
    state = checkpoint["model"]
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()):
        raise ValueError("The task model state must contain named tensors only.")
    required_shapes = {"patch_embed.proj.weight": (1024, 3, 16, 16),
                       "head.weight": (5, 1024), "head.bias": (5,)}
    for key, shape in required_shapes.items():
        if key not in state or tuple(state[key].shape) != shape:
            raise ValueError(f"APTOS2019 requires {key} with shape {shape}.")
    saved_args = checkpoint.get("args")
    saved_args = vars(saved_args) if isinstance(saved_args, Namespace) else saved_args
    if not isinstance(saved_args, Mapping):
        raise ValueError("The official APTOS2019 checkpoint must include training arguments.")
    if (saved_args.get("model") != "vit_large_patch16" or saved_args.get("nb_classes") != 5
            or saved_args.get("input_size") != 224 or saved_args.get("global_pool") is not True):
        raise ValueError("Training arguments do not match the supported APTOS2019 ViT-L/16 configuration.")
    task_identity = f"{saved_args.get('task', '')} {saved_args.get('data_path', '')}".casefold()
    if "aptos2019" not in task_identity:
        raise ValueError("The task checkpoint does not identify APTOS2019 in its training task or data path.")
    # Original MAE: raw patch tokens -> mean -> fc_norm ONCE -> trained head.
    # timm's native avg pooling follows this path; the old custom forward_features
    # must not be combined with a new forward_head that applies fc_norm again.
    model = timm.create_model(APTOS_ARCHITECTURE, pretrained=False, img_size=224,
                              num_classes=5, global_pool="avg", drop_path_rate=0.0,
                              drop_rate=0.0, norm_layer=partial(nn.LayerNorm, eps=1e-6))
    incompatible = model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval()
    report = {
        "backend": "aptos2019", "model_name": "RETFound_APTOS2019",
        "checkpoint_key": "model", "architecture": APTOS_ARCHITECTURE,
        "loaded_model_tensors": len(state), "strict_model_loading": True,
        "missing_keys": list(incompatible.missing_keys), "unexpected_keys": list(incompatible.unexpected_keys),
        "patch_size": 16, "image_size": 224, "feature_dimension": 1024,
        "transformer_blocks": len(model.blocks), "classifier": "Trained Linear(1024, 5)",
        "pooling": "Mean of patch tokens, followed by fc_norm exactly once",
        "token_semantics": "Raw final-block tokens; pooled_features alone receives fc_norm",
        "checkpoint_epoch": checkpoint.get("epoch"),
        "training_args": {key: saved_args.get(key) for key in
                          ("model", "task", "nb_classes", "global_pool", "input_size", "batch_size",
                           "epochs", "seed", "lr", "weight_decay", "layer_decay", "warmup_epochs")},
        "optimizer_restored": False, "checkpoint_class_mapping": None,
    }
    return model, {}, report


def _load_dinov2(checkpoint, image_size, include_pretraining_heads):
    """Load every inference-backbone tensor, failing on any missing parameter."""
    if image_size < 14 or image_size % 14:
        raise ValueError("DINOv2 --image-size must be a positive multiple of 14.")
    teacher = checkpoint["teacher"]
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in teacher.items()):
        raise ValueError("The teacher state must contain named tensors only.")
    unknown = [key for key in teacher if not key.startswith(("backbone.", "dino_head.", "ibot_head."))]
    if unknown:
        raise ValueError(f"Unexpected checkpoint namespaces: {unknown[:10]}")

    # The official entry point first downloads generic weights, then overwrites
    # them. Full strict loading here makes that extra download unnecessary.
    model = timm.create_model(ARCHITECTURE, pretrained=False, img_size=image_size,
                              num_classes=0, drop_path_rate=0.0)
    backbone = {key.removeprefix("backbone.").replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2."): value
                for key, value in teacher.items() if key.startswith("backbone.")}
    excluded = []
    if "mask_token" in backbone:
        backbone.pop("mask_token")
        excluded.append("backbone.mask_token")
    patch_shape = list(backbone["patch_embed.proj.weight"].shape)
    if patch_shape != [1024, 3, 14, 14]:
        raise ValueError(f"Expected a ViT-L/14 RGB patch embedding, got {patch_shape}.")
    interpolation = interpolate_position_embedding(model, backbone)
    incompatible = model.load_state_dict(backbone, strict=True)
    model.requires_grad_(False).eval()

    heads = {}
    head_inventory = {}
    for name in ("dino_head", "ibot_head"):
        state = {key[len(name) + 1:]: value for key, value in teacher.items() if key.startswith(name + ".")}
        head_inventory[name] = {"tensor_count": len(state), "used": include_pretraining_heads,
                                "meaning": "self-supervised prototype scores, not DR classes"}
        if include_pretraining_heads:
            if not state:
                raise ValueError(f"Checkpoint does not contain {name}.")
            heads[name] = ProjectionHead(state).requires_grad_(False).eval()
    report = {
        "backend": "dinov2", "model_name": "RETFound_dinov2_meh",
        "checkpoint_key": "teacher", "architecture": ARCHITECTURE,
        "loaded_backbone_tensors": len(backbone), "strict_backbone_loading": True,
        "missing_keys": list(incompatible.missing_keys), "unexpected_keys": list(incompatible.unexpected_keys),
        "excluded_backbone_tensors": excluded, "pretraining_heads": head_inventory,
        "position_embedding": interpolation, "patch_size": 14, "image_size": image_size,
        "feature_dimension": model.num_features, "transformer_blocks": len(model.blocks),
        "classifier": "Identity; no DR classifier is constructed",
        "token_semantics": "Tokens after the final backbone LayerNorm",
    }
    return model, heads, report


def collect_outputs(model, image_tensor, heads=None, save_blocks=False, head_chunk_size=32):
    """Return complete public backbone outputs and optionally internal blocks.

    No attention matrices are requested or reconstructed. The timm forward path
    and its attention implementation remain unchanged.
    """
    outputs = {}
    handles = []

    def save_norm_input(_module, inputs):
        outputs["pre_norm_tokens"] = inputs[0].detach().float().cpu()

    def save_block(index):
        def hook(_module, _inputs, output):
            outputs[f"block_{index + 1:02d}"] = output.detach().float().cpu()
        return hook

    handles.append(model.norm.register_forward_pre_hook(save_norm_input))
    if save_blocks:
        handles.extend(block.register_forward_hook(save_block(index)) for index, block in enumerate(model.blocks))
    try:
        tokens = model.forward_features(image_tensor)
        pooled = model.forward_head(tokens, pre_logits=True)
        # forward_head(pre_logits=True) already pooled, normalised and applied
        # head_drop. Apply only the last layer, so fc_norm executes exactly once.
        forward_output = model.head(pooled)
        outputs.update({"tokens": tokens.detach().float().cpu(),
                        "pooled_features": pooled.detach().float().cpu(),
                        "model_output": forward_output.detach().float().cpu(),
                        "cls_token": tokens[:, 0].detach().float().cpu(),
                        "patch_tokens": tokens[:, model.num_prefix_tokens:].detach().float().cpu()})
        if isinstance(model.head, nn.Linear) and model.head.out_features == 5:
            probabilities = forward_output.float().softmax(dim=-1)
            outputs["logits"] = forward_output.detach().float().cpu()
            outputs["probabilities"] = probabilities.detach().cpu()
            outputs["predicted_class_index"] = probabilities.argmax(dim=-1).detach().cpu()
        if heads:
            outputs["dino_head_scores"] = heads["dino_head"](tokens[:, 0]).detach().float().cpu()
            patches = tokens[:, model.num_prefix_tokens:]
            flattened = patches.reshape(-1, patches.shape[-1])
            chunks = [heads["ibot_head"](chunk).detach().float().cpu()
                      for chunk in flattened.split(head_chunk_size)]
            outputs["ibot_head_scores"] = torch.cat(chunks).reshape(patches.shape[0], patches.shape[1], -1)
    finally:
        for handle in handles:
            handle.remove()
    if outputs["pooled_features"].shape != (image_tensor.shape[0], 1024):
        raise RuntimeError("The loaded model did not return the expected 1024-D features.")
    for name, tensor in outputs.items():
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"Nonfinite values in model output '{name}'.")
    return outputs
