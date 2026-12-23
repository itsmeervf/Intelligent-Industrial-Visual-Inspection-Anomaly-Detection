"""Compare the base and fine-tuned U-Net on full-image tiled validation, optionally promote the winner.

Crop-level validation (used during training) is blind to false positives outside the centre crop, so
checkpoint selection uses the real inference path: sliding-window tiling at original resolution on the
held-out validation split. ``--promote`` copies the winning checkpoint over ``artifacts/segmentation/unet_best.pt``
(after backing up the previous best to ``unet_base.pt``) and records the decision in
``artifacts/logs/unet_selection.json``.

Usage:
    .venv\\Scripts\\python.exe scripts\\compare_unet.py [--base PATH] [--candidate PATH] [--promote]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from defectlab.config import artifacts_dir, load_config  # noqa: E402
from defectlab.training.segmentation import (  # noqa: E402
    full_image_validation,
    seg_checkpoint_path,
)
from defectlab.utils import get_device, now_iso, save_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--base", default=None, help="Default: artifacts/segmentation/unet_best.pt")
    ap.add_argument("--candidate", default=None, help="Default: artifacts/segmentation/unet_ft.pt")
    ap.add_argument("--good-per-cat", type=int, default=15)
    ap.add_argument("--promote", action="store_true", help="Copy the winning checkpoint to unet_best.pt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["runtime"]["device"])
    seg_dir = artifacts_dir(cfg) / "segmentation"
    base = Path(args.base) if args.base else seg_checkpoint_path(cfg)
    cand = Path(args.candidate) if args.candidate else seg_dir / "unet_ft.pt"
    for p in (base, cand):
        if not p.exists():
            raise SystemExit(f"missing checkpoint: {p}")

    results = {}
    for label, path in (("base", base), ("candidate", cand)):
        print(f"[compare] {label}: {path.name}")
        results[label] = full_image_validation(
            cfg, device, str(path), n_good_per_cat=args.good_per_cat, verbose=True
        )
        print(
            f"[compare] {label}: macro Dice={results[label]['macro_dice']:.4f} "
            f"good-image FP={results[label]['macro_good_fp_rate'] * 100:.1f}% "
            f"score={results[label]['score']:.4f}"
        )

    b, c = results["base"], results["candidate"]
    winner = "candidate" if c["score"] > b["score"] else "base"
    print(
        f"\n[compare] winner: {winner} (base {b['score']:.4f} vs candidate {c['score']:.4f}; "
        f"score = macro Dice - 0.5 x good-image FP rate)"
    )
    decision = {
        "generated_at": now_iso(),
        "base": {"checkpoint": str(base), **b},
        "candidate": {"checkpoint": str(cand), **c},
        "winner": winner,
        "promoted": False,
    }
    if args.promote and winner == "candidate":
        backup = seg_dir / "unet_base.pt"
        shutil.copy2(base, backup)
        shutil.copy2(cand, seg_checkpoint_path(cfg))
        # unet_history.json keeps the 45-epoch base run; the fine-tuning curve lives in
        # unet_ft_history.json and is appended to the training-curve figure as a second stage.
        decision["promoted"] = True
        decision["backup"] = str(backup)
        print(f"[compare] promoted candidate -> {seg_checkpoint_path(cfg)} (base backed up to {backup})")
    elif args.promote:
        print("[compare] base checkpoint kept; nothing promoted")
    save_json(artifacts_dir(cfg) / "logs" / "unet_selection.json", decision)


if __name__ == "__main__":
    main()
