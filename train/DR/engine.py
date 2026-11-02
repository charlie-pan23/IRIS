"""Train, resume and evaluate an independently recorded DR experiment."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import random
import shutil
import time
import traceback

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .config import PROJECT_ROOT, project_path
from .dataset import make_loader
from .gdrnet.algorithms import GradingModel, TrainingMethod
from .metrics import evaluate_model, plot_history
from .prepare import prepare_record
from .recording import DeviceMonitor, RunRecord, append_jsonl, environment_info, utc_now, write_csv, write_json


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Only CPU and CUDA devices are supported.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable. Check the PyTorch build and GPU driver.")
        index = device.index if device.index is not None else 0
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is unavailable: {index}")
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    return device


def setup_randomness(cfg):
    seed = cfg["seed"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    deterministic = cfg["training"]["deterministic"]
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def capture_rng(generator):
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": generator.get_state()}


def restore_rng(state, generator):
    random.setstate(state["python"])
    values = state["numpy"]
    np.random.set_state((values[0], np.asarray(values[1], dtype=np.uint32), *values[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
    generator.set_state(state["loader"].cpu())


def document_hash(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _checkpoint_values(value):
    """Normalize NumPy scalar metadata while preserving tensors and state dicts."""
    if isinstance(value, np.generic):
        result = value.item()
        if isinstance(result, np.generic):
            raise TypeError(f"Unsupported NumPy scalar metadata: {type(value).__name__}")
        return result
    if isinstance(value, dict):
        result = copy.copy(value)
        result.clear()
        result.update((_checkpoint_values(key), _checkpoint_values(item)) for key, item in value.items())
        if hasattr(value, "_metadata"):
            result._metadata = _checkpoint_values(value._metadata)
        return result
    if isinstance(value, list):
        return [_checkpoint_values(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_checkpoint_values(item) for item in value)
    return value


def save_checkpoint(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(_checkpoint_values(state), temporary)
    os.replace(temporary, path)


def load_checkpoint(path):
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        # Older IRIS records stored sklearn metrics as NumPy scalars.
        expected = {"numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar", "numpy.dtype"}
        unsupported = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
        if not unsupported or not unsupported.issubset(expected):
            raise
        scalar = np.core.multiarray.scalar
        allowed = [(scalar, name) for name in ("numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar")]
        allowed.append(np.dtype)
        allowed.extend(type(np.dtype(name)) for name in ("float32", "float64", "int32", "int64", "bool"))
        with torch.serialization.safe_globals(allowed):
            state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("schema_version") != 1:
        raise ValueError("This is not an IRIS DR checkpoint.")
    return _checkpoint_values(state)


def checkpoint_path(value):
    path = project_path(value)
    if path.is_dir():
        path = path / "checkpoints" / "last.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def parent_record(path):
    directory = path.parent.parent
    if not (directory / "data" / "splits.json").is_file():
        raise ValueError("The checkpoint must remain inside its original experiment record.")
    return directory


def class_names(document):
    return [name for name, _ in sorted(document["class_to_label"].items(), key=lambda item: item[1])]


def train_experiment(cfg, resume=None, prepared=None):
    run = RunRecord(cfg, parent=str(resume) if resume else str(prepared) if prepared else None)
    monitor, writer = None, None
    try:
        run.snapshot_code()
        write_json(run.path / "environment.json", environment_info())
        setup_randomness(cfg)
        device = select_device(cfg["training"]["device"])
        write_json(run.path / "environment.json", environment_info(device))
        run.logger.info("Device: %s; CUDA build: %s", device, torch.version.cuda)
        monitor = DeviceMonitor(run.path, device, cfg["training"]["monitor_interval_seconds"])
        monitor.start()
        run.update(status="preparing")
        parent = parent_record(resume) if resume else prepared
        document, partitions, masks = prepare_record(cfg, run, parent)
        if not partitions["train"]:
            raise ValueError("The selected data produced an empty training partition.")
        run.update(status="initializing_model", partition_counts=document["counts"],
                   split_sha256=document_hash(document))
        model = GradingModel(cfg, initialize=resume is None).to(device)
        method = TrainingMethod(cfg, model, partitions["train"], document["source_domains"]).to(device)
        write_json(run.path / "data" / "training_statistics.json", method.training_statistics)
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg["training"]["learning_rate"],
                                    momentum=cfg["training"]["momentum"],
                                    weight_decay=cfg["training"]["weight_decay"], nesterov=True)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                        milestones=[max(1, cfg["training"]["epochs"] // 2)], gamma=0.1)
        generator = torch.Generator().manual_seed(cfg["seed"])
        train_loader = make_loader(partitions["train"], cfg, document["domain_to_index"], device,
                                   training=True, mask_paths=masks, record=run.path, generator=generator)
        val_loader = make_loader(partitions["val"], cfg, document["domain_to_index"], device) if partitions["val"] else None
        start_epoch, global_step, best_score, history = 1, 0, -math.inf, []
        if resume:
            state = load_checkpoint(resume)
            if state["split_sha256"] != document_hash(document):
                raise ValueError("Checkpoint split fingerprint does not match the frozen split.")
            model.load_state_dict(state["model_state_dict"])
            method.load_state_dict(state["method_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])
            start_epoch = state["epoch"] + 1
            global_step, best_score, history = state["global_step"], state["best_score"], state["history"]
            restore_rng(state["rng"], generator)
            if start_epoch > cfg["training"]["epochs"]:
                raise ValueError("This checkpoint has already completed the configured epochs; use evaluate.py instead.")
            previous_best = parent / "checkpoints" / "best.pt"
            if previous_best.is_file() and load_checkpoint(previous_best)["epoch"] <= state["epoch"]:
                (run.path / "checkpoints").mkdir(exist_ok=True)
                shutil.copy2(previous_best, run.path / "checkpoints" / "best.pt")
            else:
                best_score = -math.inf
                run.logger.warning("A compatible previous best checkpoint is unavailable; selecting among resumed epochs.")
            run.logger.info("Resuming after epoch %d from %s", state["epoch"], resume)
        writer = SummaryWriter(str(run.path / "tensorboard"))
        writer.add_text("configuration", json.dumps(cfg, indent=2))
        if not val_loader:
            run.logger.warning("No validation samples: best.pt will track the latest epoch; no validation-based selection is claimed.")
        run.update(status="training", selection_metric="macro_f1" if val_loader else "last_epoch_no_validation")
        for epoch in range(start_epoch, cfg["training"]["epochs"] + 1):
            method.train()
            started = time.perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            totals = CounterLike()
            seen = 0
            progress = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['training']['epochs']}", unit="batch")
            for batch_index, batch in enumerate(progress, 1):
                step_started = time.perf_counter()
                tensor_batch = {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                                for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss, values = method.loss(tensor_batch, epoch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Training produced a nonfinite loss.")
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), math.inf, error_if_nonfinite=True)
                optimizer.step()
                count = len(batch["id"])
                seen += count
                global_step += 1
                for key, value in values.items():
                    totals.add(key, value * count)
                event = {"timestamp": utc_now(), "epoch": epoch, "batch": batch_index,
                         "global_step": global_step, "batch_size": count,
                         "step_seconds": time.perf_counter() - step_started,
                         "gradient_norm": float(gradient_norm), "learning_rate": learning_rate, **values}
                if device.type == "cuda":
                    event["cuda_allocated_bytes"] = torch.cuda.memory_allocated(device)
                    event["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                append_jsonl(run.path / "logs" / "steps.jsonl", event)
                for key, value in values.items():
                    writer.add_scalar(f"train_step/{key}", value, global_step)
                if batch_index % cfg["training"]["log_every_steps"] == 0:
                    run.logger.info("epoch=%d batch=%d/%d loss=%.6f grad_norm=%.6f", epoch,
                                    batch_index, len(train_loader), values["loss"], float(gradient_norm))
                progress.set_postfix(loss=f"{values['loss']:.4f}")
            scheduler.step()
            train_seconds = time.perf_counter() - started
            row = {"epoch": epoch, "train_loss": totals.get("loss") / seen,
                   "train_loss_supervised": totals.get("loss_supervised") / seen,
                   "train_loss_contrastive": totals.get("loss_contrastive") / seen,
                   "alpha": totals.get("alpha") / seen, "learning_rate": learning_rate,
                   "images_seen": seen, "train_seconds": train_seconds,
                   "images_per_second": seen / train_seconds, "val_macro_f1": None,
                   "val_accuracy": None, "val_auc_ovo": None}
            validate = val_loader and (epoch % cfg["training"]["validation_interval"] == 0 or epoch == cfg["training"]["epochs"])
            improved = not val_loader
            if validate:
                results = evaluate_model(model, val_loader, device,
                                         run.path / "evaluation" / f"val_epoch_{epoch:03d}", class_names(document))
                scores = results["overall"]
                row.update(val_macro_f1=scores["macro_f1"], val_accuracy=scores["accuracy"], val_auc_ovo=scores["auc_ovo"])
                improved = scores["macro_f1"] > best_score
                if improved:
                    best_score = scores["macro_f1"]
            history.append(row)
            write_csv(run.path / "history.csv", history)
            write_json(run.path / "history.json", history)
            plot_history(history, run.path / "figures" / "training_curves.png")
            for key, value in row.items():
                if isinstance(value, (float, int)):
                    writer.add_scalar(f"epoch/{key}", value, epoch)
            writer.flush()
            state = {"schema_version": 1, "epoch": epoch, "global_step": global_step,
                     "best_score": best_score, "history": history, "config": cfg,
                     "class_to_label": document["class_to_label"], "source_domains": document["source_domains"],
                     "domain_to_index": document["domain_to_index"], "preprocessing": cfg["preprocessing"],
                     "model_state_dict": model.state_dict(),
                     "method_state_dict": method.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                     "scheduler_state_dict": scheduler.state_dict(), "rng": capture_rng(generator),
                     "split_sha256": document_hash(document),
                     "next_alpha": max(0.0, 1 - epoch / cfg["training"]["epochs"])}
            save_checkpoint(run.path / "checkpoints" / "last.pt", state)
            if improved:
                save_checkpoint(run.path / "checkpoints" / "best.pt", state)
                run.update(best_epoch=epoch, best_val_macro_f1=best_score if val_loader else None)
            monitor.sample(event="epoch_end", epoch=epoch)
            run.update(last_completed_epoch=epoch, global_step=global_step)
            run.logger.info("Epoch %d complete: %s", epoch, row)
        run.update(status="evaluating")
        best = load_checkpoint(run.path / "checkpoints" / "best.pt")
        model.load_state_dict(best["model_state_dict"])
        final_results = {}
        for key in ("train", "val", "test", "ood_test"):
            if not partitions[key]:
                continue
            loader = make_loader(partitions[key], cfg, document["domain_to_index"], device)
            final_results[key] = evaluate_model(model, loader, device,
                                               run.path / "evaluation" / f"{key}_best", class_names(document))
        write_json(run.path / "evaluation" / "summary.json", final_results)
        save_checkpoint(run.path / "checkpoints" / "best_model.pth", model.network.state_dict())
        save_checkpoint(run.path / "checkpoints" / "best_classifier.pth", model.classifier.state_dict())
        run.update(status="completed", finished_at=utc_now(), selected_epoch=best["epoch"],
                   final_metrics={key: item["overall"] for key, item in final_results.items()})
        run.logger.info("Training completed. All results: %s", run.path)
        return run.path
    except BaseException as exc:
        run.logger.error("Experiment stopped: %s", exc)
        (run.path / "logs" / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
        run.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   finished_at=utc_now(), error=repr(exc))
        raise
    finally:
        if writer:
            writer.close()
        if monitor:
            try:
                monitor.stop()
            except Exception as exc:
                run.logger.warning("Could not finalize device monitoring: %s", exc)
        run.close()


class CounterLike:
    def __init__(self):
        self.values = {}

    def add(self, key, value):
        self.values[key] = self.values.get(key, 0.0) + value

    def get(self, key):
        return self.values.get(key, 0.0)
