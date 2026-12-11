#!/usr/bin/env python3
"""Standalone CLI entrypoint for Drama-3 GGUF LoRA training (Windows + NVIDIA CUDA).

Examples:
    # Check Windows + NVIDIA CUDA environment (and optional GGUF file)
    uv run python train_lora.py check --gguf ./models/drama3.gguf

    # Train using a YAML/JSON config file
    uv run python train_lora.py train --config ./config.example.yaml

    # Train directly from CLI flags
    uv run python train_lora.py train \\
        --gguf ./models/drama3.gguf \\
        --train-manifest ./data/train.jsonl \\
        --bridge-exe ./bin/drama3-train-bridge.exe \\
        --output-dir ./loras/my_lora \\
        --max-steps 1000

    # Merge a trained LoRA adapter into a new standalone GGUF file (base GGUF is never modified)
    uv run python train_lora.py merge \\
        --base-gguf ./models/drama3.gguf \\
        --adapter ./loras/my_lora/final_adapter \\
        --output-gguf ./loras/my_lora/merged.gguf
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from drama3_lora.audio_decoder import merge_gguf_lora_to_new_file
from drama3_lora.logging_utils import setup_logging
from drama3_lora.trainer import (
    DataConfig,
    LoRAConfig,
    ModelConfig,
    TrainConfig,
    TrainerConfig,
    check_windows_nvidia_environment,
    inspect_gguf_info,
    load_config,
    train_lora,
)


logger = setup_logging("train_lora")


def _cmd_check(args: argparse.Namespace) -> int:
    logger.info("Running environment check (gguf=%s)", args.gguf or "none")
    report = check_windows_nvidia_environment(require_cuda=False)
    if args.gguf:
        report["gguf"] = inspect_gguf_info(args.gguf)
    if not report["supported_platform"]:
        logger.warning("Unsupported platform or CUDA unavailable: %s", report.get("errors"))
    else:
        logger.info("Environment check passed: %s", report.get("gpu_name"))
    print(json.dumps(report, indent=2))
    return 0 if report["supported_platform"] else 1


def _cmd_train(args: argparse.Namespace) -> int:
    if args.config:
        cfg = load_config(args.config, resolve_paths=True)
        if args.gguf:
            cfg.model.gguf_model_path = str(Path(args.gguf).resolve())
        if args.bridge_exe:
            cfg.model.bridge_exe_path = str(Path(args.bridge_exe).resolve())
        if args.bridge_device:
            cfg.model.bridge_device = args.bridge_device
        if args.train_manifest:
            cfg.data.train_manifest = str(Path(args.train_manifest).resolve())
        if args.val_manifest:
            cfg.data.val_manifest = str(Path(args.val_manifest).resolve())
        if args.cache_dir:
            cfg.data.cache_dir = str(Path(args.cache_dir).resolve())
        if args.output_dir:
            cfg.train.output_dir = str(Path(args.output_dir).resolve())
        if args.max_steps is not None:
            cfg.train.max_steps = args.max_steps
        if args.lr is not None:
            cfg.train.learning_rate = args.lr
        if args.rank is not None:
            cfg.lora.rank = args.rank
        if args.alpha is not None:
            cfg.lora.alpha = args.alpha
        if args.backbone_suffix_layers is not None:
            cfg.lora.backbone_suffix_layers = args.backbone_suffix_layers
        if args.resume_from:
            cfg.train.resume_from = str(Path(args.resume_from).resolve())
    else:
        if not args.gguf or not args.train_manifest:
            raise ValueError(
                "Either --config or both --gguf and --train-manifest must be provided."
            )
        cfg = TrainerConfig(
            model=ModelConfig(
                gguf_model_path=str(Path(args.gguf).resolve()),
                bridge_exe_path=str(Path(args.bridge_exe).resolve()) if args.bridge_exe else None,
                bridge_device=args.bridge_device or "Vulkan0",
            ),
            data=DataConfig(
                train_manifest=str(Path(args.train_manifest).resolve()),
                val_manifest=str(Path(args.val_manifest).resolve()) if args.val_manifest else None,
                cache_dir=str(Path(args.cache_dir or "./cache/drama3_lora").resolve()),
            ),
            lora=LoRAConfig(
                backbone_suffix_layers=(
                    args.backbone_suffix_layers if args.backbone_suffix_layers is not None else 8
                ),
                rank=args.rank if args.rank is not None else 16,
                alpha=args.alpha if args.alpha is not None else 32.0,
            ),
            train=TrainConfig(
                output_dir=str(Path(args.output_dir or "./loras/drama3_lora").resolve()),
                max_steps=args.max_steps if args.max_steps is not None else 1000,
                learning_rate=args.lr if args.lr is not None else 4.0e-5,
                resume_from=str(Path(args.resume_from).resolve()) if args.resume_from else None,
            ),
        )

    summary = train_lora(cfg)
    print(json.dumps(asdict(summary), indent=2))
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    logger.info("Merging LoRA adapter '%s' into '%s'", args.adapter, args.output_gguf)
    report = merge_gguf_lora_to_new_file(
        base_gguf_path=args.base_gguf,
        adapter_dir=args.adapter,
        output_gguf_path=args.output_gguf,
    )
    logger.info("Merge completed: %s", args.output_gguf)
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_lora.py",
        description="Standalone Drama-3 GGUF LoRA training tool (Windows + NVIDIA CUDA only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Check Windows + NVIDIA CUDA environment and GGUF file.")
    p_check.add_argument("--gguf", type=str, default=None, help="Optional path to base Drama-3 GGUF.")
    p_check.set_defaults(func=_cmd_check)

    p_train = sub.add_parser("train", help="Train a Drama-3 GGUF LoRA adapter.")
    p_train.add_argument("--config", "-c", type=str, default=None, help="Path to YAML/JSON config file.")
    p_train.add_argument("--gguf", type=str, default=None, help="Path to base Drama-3 GGUF file.")
    p_train.add_argument(
        "--bridge-exe",
        type=str,
        default=None,
        help="Path to drama3-train-bridge.exe (or set DRAMA3_BRIDGE_EXE).",
    )
    p_train.add_argument(
        "--bridge-device",
        type=str,
        default=None,
        help="Bridge device for one-time prefix caching (e.g. Vulkan0, CUDA0, CPU).",
    )
    p_train.add_argument("--train-manifest", type=str, default=None, help="Training JSONL manifest.")
    p_train.add_argument("--val-manifest", type=str, default=None, help="Optional validation JSONL manifest.")
    p_train.add_argument("--cache-dir", type=str, default=None, help="Feature cache directory.")
    p_train.add_argument("--output-dir", type=str, default=None, help="Output directory for adapters/logs.")
    p_train.add_argument("--max-steps", type=int, default=None, help="Total optimizer steps.")
    p_train.add_argument("--lr", type=float, default=None, help="Peak learning rate.")
    p_train.add_argument("--rank", type=int, default=None, help="LoRA rank r.")
    p_train.add_argument("--alpha", type=float, default=None, help="LoRA scaling alpha.")
    p_train.add_argument(
        "--backbone-suffix-layers",
        type=int,
        default=None,
        help="Number of trailing backbone layers to train (8 -> split_layer=32; 0 -> audio decoder only).",
    )
    p_train.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Optional existing adapter directory to resume training from.",
    )
    p_train.set_defaults(func=_cmd_train)

    p_merge = sub.add_parser(
        "merge",
        help="Merge a trained LoRA adapter into a new GGUF file (base GGUF is never modified).",
    )
    p_merge.add_argument("--base-gguf", required=True, help="Path to base Drama-3 GGUF file.")
    p_merge.add_argument("--adapter", required=True, help="Path to trained LoRA adapter directory.")
    p_merge.add_argument("--output-gguf", required=True, help="Destination path for merged GGUF file.")
    p_merge.set_defaults(func=_cmd_merge)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        logger.warning("Command '%s' interrupted by user.", getattr(args, "command", "unknown"))
        return 130
    except Exception:
        logger.exception("Command '%s' failed with unhandled error.", getattr(args, "command", "unknown"))
        raise


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
