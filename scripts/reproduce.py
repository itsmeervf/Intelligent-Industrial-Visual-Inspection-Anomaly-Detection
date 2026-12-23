"""End-to-end reproduction script for DefectLab.

Runs the full pipeline in order using the current Python interpreter:

    python scripts/reproduce.py                 # everything (download -> train -> evaluate)
    python scripts/reproduce.py --from train-unet
    python scripts/reproduce.py --skip-download
    python scripts/reproduce.py --hard-examples    # also fine-tune the U-Net on mined hard examples
    python scripts/reproduce.py --only evaluate --serve

Steps: download, splits, train-anomaly, train-unet, train-yolo, evaluate, serve.
With ``--hard-examples`` three extra steps run after train-unet: mine hard examples, fine-tune the U-Net
(-> unet_ft.pt) and select base vs fine-tuned on full-image tiled validation (promote the winner).
Existing steps can be resumed: training commands skip existing checkpoints unless --force is passed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS: list[tuple[str, list[str]]] = [
    ("download", ["download"]),
    ("splits", ["splits"]),
    ("train-anomaly", ["train-anomaly"]),
    ("train-unet", ["train-unet"]),
    ("train-yolo", ["train-yolo"]),
    ("evaluate", ["evaluate"]),
    ("serve", ["serve", "--host", "127.0.0.1", "--port", "8000"]),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce the DefectLab pipeline end to end")
    parser.add_argument("--from", dest="start", default="download", choices=[s[0] for s in STEPS], help="First step to run")
    parser.add_argument("--skip-download", action="store_true", help="Skip the dataset download step")
    parser.add_argument("--only", default=None, choices=[s[0] for s in STEPS], help="Run only this step")
    parser.add_argument("--serve", action="store_true", help="Start the API server after the pipeline (blocks)")
    parser.add_argument("--force", action="store_true", help="Retrain checkpoints even if they already exist")
    parser.add_argument("--hard-examples", action="store_true", help="After train-unet, mine hard examples, fine-tune and promote the better U-Net on tiled validation")
    parser.add_argument("--ft-epochs", type=int, default=8, help="Fine-tuning epochs for --hard-examples (default 8)")
    parser.add_argument("--config", default=None, help="Optional YAML config path")
    parser.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    names = [s[0] for s in STEPS]
    if args.only:
        selected = [args.only]
    else:
        selected = names[names.index(args.start) :]
        if args.skip_download:
            selected = [n for n in selected if n != "download"]
        if not args.serve:
            selected = [n for n in selected if n != "serve"]
    if not args.serve and args.only == "serve":
        selected = ["serve"]

    env_prefix = [sys.executable, "-u", "-m", "defectlab"]
    t_all = time.perf_counter()

    def run(cmd: list[str], label: str) -> int:
        print(f"\n=== [{label}] {' '.join(cmd)} ===", flush=True)
        return subprocess.call(cmd, cwd=str(ROOT))

    for name in selected:
        cmd = env_prefix + dict(STEPS)[name]
        if name in ("train-anomaly", "train-unet", "train-yolo") and args.force:
            cmd.append("--force")
        if args.config and name not in ("serve",):
            cmd += ["--config", args.config]
        if args.device and name not in ("serve",):
            cmd += ["--device", args.device]
        rc = run(cmd, name)
        if rc != 0:
            print(f"[reproduce] step '{name}' failed with exit code {rc}", file=sys.stderr)
            return rc
        if name == "train-unet" and args.hard_examples:
            common = (["--config", args.config] if args.config else []) + (["--device", args.device] if args.device else [])
            steps = [
                ("unet-mine", env_prefix + ["train-unet", "--mine", *common]),
                ("unet-fine-tune", env_prefix + ["train-unet", "--fine-tune", "--ft-epochs", str(args.ft_epochs), *common]),
                ("unet-select", [sys.executable, "-u", str(ROOT / "scripts" / "compare_unet.py"), "--promote", *(["--config", args.config] if args.config else [])]),
            ]
            for label, hcmd in steps:
                rc = run(hcmd, label)
                if rc != 0:
                    print(f"[reproduce] step '{label}' failed with exit code {rc}", file=sys.stderr)
                    return rc
    print(f"\n[reproduce] done in {time.perf_counter() - t_all:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
