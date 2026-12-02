"""Command-line interface. No stage can auto-advance past a review boundary."""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

from .pipeline import Pipeline, STAGES, STAGE_LABELS, create_run, discover_images, validate_source
from .project import PROJECT_ROOT, output_parent, project_path
from .weights import resolve_weights_root


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AutoMorph 分阶段推理与检查；每个环节完成后由用户确认是否继续。")
    p.add_argument("--source", type=Path, help="原始 AutoMorph 源码仓库；相对路径从 IRIS 解析")
    p.add_argument("--weights-root", type=Path, help="IRIS 下的权重目录；默认 weights/，按 Mx_name 分组")
    p.add_argument("--images", "--input", type=Path, help="单张图像或目录；相对 IRIS 根目录，默认 datasets/AutoMorph_samples")
    p.add_argument("--output", "--output-dir", type=Path, help="父输出目录；默认 output/，自定义位置也必须位于 IRIS/output 内")
    p.add_argument("--resolution-csv", type=Path, help="原图 mm/pixel 表，包含 fundus,res 两列")
    p.add_argument("--calibrated", action="store_true", help="声明所提供的分辨率具有真实物理标定；默认不作此声明")
    p.add_argument("--ground-truth", type=Path, help="可选人工血管掩膜目录；仅在可靠对齐后评价 Dice/IoU")
    p.add_argument("--device", choices=None, help="auto、cpu、cuda 或 cuda:0 等，默认 auto")
    p.add_argument("--batch-size", type=int, help="推理批量大小，默认 1")
    p.add_argument("--workers", type=int, help="数据加载进程数，默认 0，适合 Windows")
    p.add_argument("--max-images", type=int, help="只使用按文件名排序的前 N 张图像")
    p.add_argument("--resume", type=Path, help="恢复已有实验目录，先展示上次未确认的环节")
    p.add_argument("--rerun", choices=STAGES, help="配合 --resume，归档该环节及后续结果后重跑")
    p.add_argument("--stop-after", choices=STAGES, default="features", help="在指定环节结束，默认完整流程")
    p.add_argument("--check", action="store_true", help="仅检查环境、权重与输入，不执行模型")
    p.add_argument("--list-stages", action="store_true", help="显示六个测试环节")
    return p


def check(source: Path, images: Path, weights_root: Path | None = None) -> int:
    weights_root = resolve_weights_root(weights_root)
    weights = validate_source(source, weights_root)
    files = discover_images(images)
    modules = {}
    failed = False
    for name in ("torch", "torchvision", "efficientnet_pytorch", "numpy", "pandas", "cv2", "scipy", "skimage",
                 "PIL", "tqdm", "h5py", "matplotlib", "pyarrow", "fsspec"):
        try:
            module = importlib.import_module(name)
            modules[name] = getattr(module, "__version__", "imported")
        except Exception as exc:
            modules[name] = f"ERROR: {exc}"
            failed = True
    torch = sys.modules.get("torch")
    gpu = torch.cuda.get_device_name(0) if torch and torch.cuda.is_available() else None
    print(json.dumps({"project_root": str(PROJECT_ROOT), "source": str(source), "weights_root": str(weights_root),
                      "output_root": str(output_parent()), "images": [str(p) for p in files],
                      "weights": {name: len(items) for name, items in weights.items()},
                      "python": sys.version, "modules": modules, "cuda_gpu": gpu,
                      "models_executed": False}, ensure_ascii=False, indent=2))
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = parser()
    args = p.parse_args(argv)
    if args.list_stages:
        for index, stage in enumerate(STAGES, 1):
            print(f"{index}. {stage}: {STAGE_LABELS[stage]}")
        return 0
    default_source = Path(os.environ.get("AUTOMORPH_SOURCE", str(PROJECT_ROOT.parent / "Fundus" / "AutoMorph")))
    try:
        if args.resume:
            if args.check:
                existing = Pipeline(project_path(args.resume))
                return check(Path(existing.config["source"]), existing.run_dir / "images", Path(existing.config["weights_root"]))
            if any((args.images, args.output, args.resolution_csv, args.ground_truth, args.max_images, args.calibrated, args.source, args.weights_root)):
                raise ValueError("恢复时请保留原始数据配置；更换输入、源码或标定请新建实验。")
            pipeline = Pipeline(project_path(args.resume))
            with pipeline._lock():
                for key in ("device", "batch_size", "workers"):
                    value = getattr(args, key)
                    if value is not None:
                        if key == "device" and value not in {"auto", "cpu", "cuda"} and not (value.startswith("cuda:") and value[5:].isdigit()):
                            raise ValueError("device 必须为 auto、cpu、cuda 或 cuda:N。")
                        if key == "batch_size" and value < 1 or key == "workers" and value < 0:
                            raise ValueError("batch_size 必须大于 0，workers 不得小于 0。")
                        pipeline.config[key] = value
                pipeline._save()
                if args.rerun:
                    pipeline.reset_from(args.rerun)
            return pipeline.run(args.stop_after)
        if args.rerun:
            raise ValueError("--rerun 必须与 --resume 配合使用。")
        source = project_path(args.source or default_source)
        images = project_path(args.images or "datasets/AutoMorph_samples")
        weights_root = resolve_weights_root(args.weights_root)
        if args.check:
            return check(source, images, weights_root)
        output = project_path(args.output or "output")
        run_dir = create_run(source, images, output, args.resolution_csv, args.ground_truth,
                             args.device or "auto", args.batch_size if args.batch_size is not None else 1,
                             args.workers if args.workers is not None else 0, args.max_images, args.calibrated, weights_root)
        print(f"新实验: {run_dir}\n每个环节完成后暂停；输入 c 继续，o 打开报告，r 重跑，q 退出。")
        print("未提供人工标注时，报告展示运行检查与可视化，不生成分割准确率。")
        return Pipeline(run_dir).run(args.stop_after)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n用户中断。", file=sys.stderr)
        return 130
