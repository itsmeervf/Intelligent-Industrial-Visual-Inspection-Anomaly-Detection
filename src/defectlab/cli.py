"""Command line interface: python -m defectlab <command>."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def _split_categories(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [c.strip() for c in value.split(",") if c.strip()]


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="Path to a YAML config (default: configs/default.yaml)")
    parser.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"], help="Compute device override")
    parser.add_argument("--categories", default=None, help="Comma-separated category override, e.g. bottle,screw")


def _cfg_from_args(args) -> dict:
    from .config import load_config

    overrides: dict = {}
    if args.device:
        overrides["runtime"] = {"device": args.device}
    cats = _split_categories(getattr(args, "categories", None))
    if cats:
        overrides["data"] = {"categories": cats}
    return load_config(args.config, overrides or None)


def cmd_download(args) -> None:
    from .data.download import download_data

    cfg = _cfg_from_args(args)
    if args.workers:
        cfg["data"]["download_workers"] = int(args.workers)
    download_data(cfg, cats=_split_categories(args.categories), force=args.force)


def cmd_status(args) -> None:
    from .config import artifacts_dir, results_dir
    from .data.download import verify_dataset
    from .data.index import load_splits
    from .training.autoencoder import autoencoder_checkpoint_path
    from .training.patchcore import patchcore_checkpoint_path
    from .training.segmentation import seg_checkpoint_path
    from .training.yolo import yolo_best_path
    from .utils import device_label, get_device

    cfg = _cfg_from_args(args)
    cats = cfg["data"]["categories"]
    print(f"DefectLab | device: {device_label(get_device(cfg['runtime']['device']))}")
    print(f"Categories: {', '.join(cats)}")
    st = verify_dataset(cfg, cats)
    print(f"Dataset: {st['images_train_good']} train-good | {st['images_test_good']} test-good | {st['images_test_defect']} defects | {st['masks']} masks | complete={st['complete']}")
    for c in cats:
        info = st["categories"][c]
        mark = "ok " if info["complete"] else "!! "
        print(f"  {mark}{c:10s} train={info['train_good']:4d} test_good={info['test_good']:3d} defects={sum(v['images'] for v in info['defects'].values()):3d}")
    split = load_splits(cfg) if st["complete"] else None
    if split:
        print("Supervised split:")
        for c in cats:
            s = split["categories"][c]
            print(f"  {c:10s} train={len(s['train']):3d} val={len(s['val']):3d} test={len(s['test']):3d} good_train={len(s['good_train']):3d} good_val={len(s['good_val']):3d} good_test={len(s['good_test']):3d}")
    print("Artifacts:")
    for c in cats:
        for name, p in (("patchcore", patchcore_checkpoint_path(cfg, c)), ("autoencoder", autoencoder_checkpoint_path(cfg, c))):
            print(f"  {'ok' if p.exists() else '--'} {name:12s} {c:10s} {p.relative_to(artifacts_dir(cfg).parent) if p.exists() else ''}")
    for name, p in (("unet_seg", seg_checkpoint_path(cfg)), ("yolo", yolo_best_path(cfg))):
        print(f"  {'ok' if p.exists() else '--'} {name:12s} {p.relative_to(artifacts_dir(cfg).parent) if p.exists() else ''}")
    metrics = results_dir(cfg) / "metrics.json"
    print(f"Results: metrics.json {'present' if metrics.exists() else 'missing'} | tables.md {'present' if (results_dir(cfg) / 'tables.md').exists() else 'missing'}")


def cmd_splits(args) -> None:
    from .data.index import build_supervised_split

    cfg = _cfg_from_args(args)
    split = build_supervised_split(cfg, force=True)
    print(f"[splits] written -> {args.config or 'configs/default.yaml'} ({split['meta']['categories']})")
    for c, s in split["categories"].items():
        tot = sum(len(v) for v in s.values())
        print(f"  {c:10s} train={len(s['train'])} val={len(s['val'])} test={len(s['test'])} | good train={len(s['good_train'])} val={len(s['good_val'])} test={len(s['good_test'])} | total={tot}")


def cmd_train_anomaly(args) -> None:
    from .models.autoencoder import AutoencoderDetector
    from .models.patchcore import PatchCoreDetector
    from .training.autoencoder import autoencoder_checkpoint_path, recalibrate_autoencoder, train_autoencoder
    from .training.patchcore import fit_patchcore, patchcore_checkpoint_path
    from .utils import device_label, get_device, seed_everything

    cfg = _cfg_from_args(args)
    device = get_device(cfg["runtime"]["device"])
    seed_everything(cfg["seed"])
    cats = cfg["data"]["categories"]
    if getattr(args, "recalibrate", False):
        print(f"[recalibrate] device={device_label(device)} categories={cats}")
        for cat in cats:
            if autoencoder_checkpoint_path(cfg, cat).exists():
                recalibrate_autoencoder(cfg, cat, device)
            else:
                print(f"[ae:{cat}] missing checkpoint, train it first")
        return
    print(f"[train-anomaly] device={device_label(device)} categories={cats}")
    for cat in cats:
        if args.only in (None, "patchcore"):
            if patchcore_checkpoint_path(cfg, cat).exists() and not args.force:
                print(f"[patchcore:{cat}] exists, skipping (use --force to refit)")
            else:
                fit_patchcore(cfg, cat, device)
        if args.only in (None, "autoencoder"):
            if autoencoder_checkpoint_path(cfg, cat).exists() and not args.force:
                print(f"[ae:{cat}] exists, skipping (use --force to retrain)")
            else:
                train_autoencoder(cfg, cat, device, epochs=args.epochs)


def cmd_train_unet(args) -> None:
    from .training.segmentation import finetune_unet, mine_hard_examples, train_unet
    from .utils import get_device, seed_everything

    cfg = _cfg_from_args(args)
    device = get_device(cfg["runtime"]["device"])
    seed_everything(cfg["seed"])
    if getattr(args, "mine", False):
        mine_hard_examples(cfg, device)
    elif getattr(args, "fine_tune", False):
        finetune_unet(
            cfg,
            device,
            epochs=int(getattr(args, "ft_epochs", 8) or 8),
            lr=float(getattr(args, "lr", 5e-5) or 5e-5),
            repeat_negatives=int(getattr(args, "repeat_negatives", 4) or 4),
            repeat_positives=int(getattr(args, "repeat_positives", 2) or 2),
        )
    else:
        train_unet(cfg, device, epochs=args.epochs, image_size=args.size, batch_size=args.batch, resume=bool(args.resume))


def cmd_train_yolo(args) -> None:
    from .training.yolo import train_yolo
    from .utils import get_device, seed_everything

    cfg = _cfg_from_args(args)
    device = get_device(cfg["runtime"]["device"])
    seed_everything(cfg["seed"])
    train_yolo(cfg, device, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, resume=bool(args.resume))


def cmd_train_all(args) -> None:
    for fn, ns in ((cmd_train_anomaly, args), (cmd_train_unet, args), (cmd_train_yolo, args)):
        fn(ns)


def cmd_evaluate(args) -> None:
    from .evaluation import run_full_evaluation
    from .utils import get_device

    cfg = _cfg_from_args(args)
    device = get_device(cfg["runtime"]["device"])
    run_full_evaluation(cfg, device=device, make_figures=not args.no_figures)


def cmd_predict(args) -> None:
    from .imaging import image_to_rgb_np
    from .pipeline import InferencePipeline
    from .utils import device_label, ensure_dir, save_json, timer

    cfg = _cfg_from_args(args)
    pipe = InferencePipeline(cfg, verbose=True)
    if not pipe.has_models_for(args.category):
        print(f"[predict] no anomaly model for category '{args.category}'. Train first.")
        sys.exit(2)
    with timer() as t:
        result = pipe.predict(args.image, category=args.category, filename=Path(args.image).name, save=True, overlay_dir=args.out)
    print(f"[predict] {result['verdict'].upper()} | {result['classification']['label']} (conf {result['confidence']:.2f}) | category={args.category}")
    a = result["anomaly"]
    print(f"          anomaly z={a['score']:.2f} (threshold {a['threshold']:.2f}) | ratio={a['ratio']}")
    print(f"          segmentation area={result['segmentation']['area_ratio'] if result['segmentation']['available'] else 'n/a'} | detections={len(result['detections'])} | {t[0]*1000:.0f} ms on {device_label(pipe.device)}")
    if args.json:
        ensure_dir(Path(args.json).parent)
        save_json(args.json, result)
        print(f"          report -> {args.json}")
    if args.out:
        print(f"          overlays -> {args.out}")


def cmd_serve(args) -> None:
    import uvicorn

    if args.config:
        os.environ["DEFECTLAB_CONFIG"] = str(Path(args.config).resolve())
    if args.device:
        os.environ["DEFECTLAB_DEVICE"] = args.device
    print(f"[serve] http://{args.host}:{args.port}  (docs at /docs)")
    uvicorn.run("defectlab.api.main:app", host=args.host, port=int(args.port), reload=bool(args.reload))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="defectlab", description="DefectLab - industrial defect detection with deep learning on MVTec AD")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="Download MVTec AD categories (Hugging Face mirror) into data/mvtec_ad")
    _add_common(p)
    p.add_argument("--force", action="store_true", help="Re-download existing files")
    p.add_argument("--workers", type=int, default=None, help="Parallel downloads")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("status", help="Show dataset, split, artifact and result status")
    _add_common(p)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("splits", help="Build the stratified supervised split (artifacts/splits.json)")
    _add_common(p)
    p.set_defaults(func=cmd_splits)

    p = sub.add_parser("train-anomaly", help="Fit PatchCore memory banks and train U-Net autoencoders (unsupervised)")
    _add_common(p)
    p.add_argument("--only", choices=["patchcore", "autoencoder"], default=None)
    p.add_argument("--epochs", type=int, default=None, help="Override autoencoder epochs")
    p.add_argument("--recalibrate", action="store_true", help="Only recompute AE calibration/threshold from held-out normal images")
    p.add_argument("--force", action="store_true", help="Refit/retrain even if artifacts exist")
    p.set_defaults(func=cmd_train_anomaly)

    p = sub.add_parser("train-unet", help="Train the supervised U-Net segmentation model")
    _add_common(p)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--size", type=int, default=None, help="Input size override (default 384)")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--resume", action="store_true", help="Continue an interrupted run from artifacts/segmentation/unet_last.pt")
    p.add_argument("--mine", action="store_true", help="Only mine hard examples (false positives / missed defects) for fine-tuning")
    p.add_argument("--fine-tune", action="store_true", help="Fine-tune unet_best.pt on its hard examples -> unet_ft.pt")
    p.add_argument("--ft-epochs", type=int, default=8, help="Fine-tuning epochs (default 8)")
    p.add_argument("--lr", type=float, default=5e-5, help="Fine-tuning learning rate (default 5e-5)")
    p.add_argument("--repeat-negatives", type=int, default=4, help="Oversampling factor for hard-negative crops")
    p.add_argument("--repeat-positives", type=int, default=2, help="Oversampling factor for missed-defect crops")
    p.set_defaults(func=cmd_train_unet)

    p = sub.add_parser("train-yolo", help="Export YOLO dataset and train YOLO11 detection/classification")
    _add_common(p)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--resume", action="store_true", help="Resume the last Ultralytics run (artifacts/detection/yolo/weights/last.pt)")
    p.set_defaults(func=cmd_train_yolo)

    p = sub.add_parser("train-all", help="Run train-anomaly, train-unet and train-yolo in sequence")
    _add_common(p)
    p.add_argument("--only", choices=["patchcore", "autoencoder"], default=None)
    p.add_argument("--epochs", type=int, default=None, help="Anomaly autoencoder epochs")
    p.add_argument("--unet-epochs", type=int, default=None)
    p.add_argument("--yolo-epochs", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume interrupted U-Net / YOLO runs")
    p.set_defaults(func=lambda a: (
        cmd_train_anomaly(argparse.Namespace(**{**vars(a), "epochs": a.epochs})),
        cmd_train_unet(argparse.Namespace(**{**vars(a), "epochs": a.unet_epochs, "size": None, "batch": None, "resume": a.resume})),
        cmd_train_yolo(argparse.Namespace(**{**vars(a), "epochs": a.yolo_epochs, "imgsz": None, "batch": None, "resume": a.resume})),
    ))

    p = sub.add_parser("evaluate", help="Benchmark all models and write results/ (metrics.json, csv, tables, figures)")
    _add_common(p)
    p.add_argument("--no-figures", action="store_true", help="Skip figure generation")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict", help="Inspect a single image")
    _add_common(p)
    p.add_argument("image", help="Path to an image")
    p.add_argument("--category", required=True, help="MVTec category, e.g. bottle")
    p.add_argument("--out", default="artifacts/inference", help="Directory for overlays")
    p.add_argument("--json", default=None, help="Optional path to save the JSON report")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("serve", help="Start the FastAPI server (API + built frontend if present)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.add_argument("--config", default=None)
    p.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"])
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
