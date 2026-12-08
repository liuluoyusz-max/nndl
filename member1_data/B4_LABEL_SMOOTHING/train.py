"""Unified training script for the three experimental groups.

Usage:
    python train.py --group original --seed 0
    python train.py --group adain  --seed 0 --aug-manifest augmented/adain/manifest_alpha0.5.txt

Training is epoch-budgeted: every group runs for the same number of passes
over *its own* training set, so the three groups are comparable in
optimization budget (Section 3.7 of the report).  The step budget is
derived from the size of the data -- 30 epochs at batch size 64 -- rather
than fixed, because a fixed step budget halves the number of epochs for a
group whose training set is twice as large.  The reported model is the
*final* checkpoint of that budget: no checkpoint is selected on any validation
split, and target domains never touch training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import config
import data
from evaluate import evaluate_model
from model import build_model, set_seed


def b_options():
    """Training-only interventions; defaults preserve the baseline loss/RNG."""
    options = {
        "label_smoothing": float(os.environ.get("NNDL_LABEL_SMOOTHING", config.LABEL_SMOOTHING)),
        "mixup_alpha": float(os.environ.get("NNDL_MIXUP_ALPHA", "0")),
        "cutmix_alpha": float(os.environ.get("NNDL_CUTMIX_ALPHA", "0")),
        "temperature": float(os.environ.get("NNDL_LOGIT_TEMPERATURE", "1")),
    }
    if not all(math.isfinite(v) for v in options.values()):
        raise ValueError("B parameters must be finite")
    if not 0 <= options["label_smoothing"] <= 1:
        raise ValueError("NNDL_LABEL_SMOOTHING must be in [0, 1]")
    if min(options["mixup_alpha"], options["cutmix_alpha"]) < 0:
        raise ValueError("Mixup/CutMix alpha must be nonnegative")
    if options["mixup_alpha"] and options["cutmix_alpha"]:
        raise ValueError("Run Mixup and CutMix separately; do not enable both")
    if options["temperature"] <= 0:
        raise ValueError("NNDL_LOGIT_TEMPERATURE must be positive")
    return options


def experiment_hash(base_hash, options, smoke_steps=0):
    """B-v1 hash wraps the legacy hash; untouched baseline keeps its hash."""
    baseline = dict(label_smoothing=config.LABEL_SMOOTHING,
                    mixup_alpha=0.0, cutmix_alpha=0.0, temperature=1.0)
    if options == baseline and not smoke_steps:
        return base_hash
    payload = {"schema": "nndl-b-v1", "base_config_hash": base_hash,
               "b_options": options, "smoke_steps": smoke_steps}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def mix_batch(images, labels, options):
    """Return mixed inputs and two hard targets with the actual mixing weight."""
    mixup, cutmix = options["mixup_alpha"], options["cutmix_alpha"]
    if not (mixup or cutmix) or images.size(0) < 2:
        return images, labels, labels, 1.0
    lam = float(np.random.beta(mixup or cutmix, mixup or cutmix))
    permutation = torch.randperm(images.size(0), device=images.device)
    if mixup:
        mixed = lam * images + (1 - lam) * images[permutation]
    else:
        height, width = images.shape[-2:]
        ratio = math.sqrt(1 - lam)
        cut_h, cut_w = int(height * ratio), int(width * ratio)
        cy, cx = np.random.randint(height), np.random.randint(width)
        y1, y2 = max(0, cy - cut_h // 2), min(height, cy + (cut_h + 1) // 2)
        x1, x2 = max(0, cx - cut_w // 2), min(width, cx + (cut_w + 1) // 2)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[permutation, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (height * width)
    return mixed, labels, labels[permutation], lam


def training_loss(model, images, labels, criterion, options):
    images, first, second, lam = mix_batch(images, labels, options)
    logits = model(images)
    # B3 is CE(logits / T), with NO T**2 multiplier. Inference is unchanged.
    if options["temperature"] != 1:
        logits = logits / options["temperature"]
    if lam == 1:
        return criterion(logits, first)
    return lam * criterion(logits, first) + (1 - lam) * criterion(logits, second)


@torch.no_grad()
def prediction_metrics(model, loader):
    """Raw-logit inference: accuracy, class counts, confidence and entropy."""
    model.eval()
    classes = len(config.CLASSES)
    confusion = torch.zeros(classes, classes, dtype=torch.long)
    confidence = entropy = 0.0
    for images, labels in loader:
        logits = model(images.to(config.DEVICE, non_blocking=True))
        probabilities = logits.softmax(dim=1)
        prediction = logits.argmax(dim=1).cpu()
        labels = labels.cpu()
        confusion += torch.bincount(labels * classes + prediction,
                                    minlength=classes * classes).reshape(classes, classes)
        confidence += probabilities.max(dim=1).values.sum().item()
        entropy += (-(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1)).sum().item()
    total = int(confusion.sum())
    if not total:
        raise ValueError("Cannot evaluate an empty split")
    predicted = confusion.sum(dim=0)
    counts = confusion.sum(dim=1)
    return {
        "accuracy": confusion.diag().sum().item() / total,
        "count": total,
        "prediction_counts": dict(zip(config.CLASSES, predicted.tolist())),
        "max_prediction_share": predicted.max().item() / total,
        "dominant_class": config.CLASSES[int(predicted.argmax())],
        "per_class_accuracy": {name: (confusion[i, i].item() / counts[i].item()
                                       if counts[i] else None)
                               for i, name in enumerate(config.CLASSES)},
        "mean_confidence": confidence / total, "mean_entropy": entropy / total,
        "confusion_matrix": confusion.tolist(),
    }


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=config.GROUPS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--aug-manifest", type=Path, default=None,
                        help="stylization manifest for groups adain/ours")
    parser.add_argument("--tag", default=None, help="run tag; defaults to <group>_s<seed>")
    parser.add_argument("--out-root", type=Path, default=config.OUTPUT_ROOT)
    parser.add_argument("--save-every", type=int, default=0,
                        help="also save step_XXX.pt checkpoints at this cadence "
                             "(used to trace accuracy vs. training budget)")
    parser.add_argument("--eval-targets", action="store_true",
                        help="evaluate target domains during training (diagnostic "
                             "only; never used for checkpoint selection)")
    parser.add_argument("--keep-checkpoint", action="store_true",
                        help="keep weights (now the default; retained for compatibility)")
    parser.add_argument("--discard-checkpoint", action="store_true",
                        help="delete weights only after successful --eval-final")
    parser.add_argument("--eval-final", action="store_true",
                        help="evaluate final weights and write eval_last.json with the B hash")
    parser.add_argument("--smoke-steps", type=int, default=0,
                        help="run only N steps; evaluate at most 16 images per split; NOT a result")
    args = parser.parse_args()
    if args.smoke_steps < 0 or args.save_every < 0:
        parser.error("step counts must be nonnegative")
    if args.discard_checkpoint and (not args.eval_final or args.keep_checkpoint):
        parser.error("--discard-checkpoint requires --eval-final and excludes --keep-checkpoint")
    if config.CHECKPOINT != "last":
        parser.error("B experiments require the final checkpoint policy")
    if bool(config.MIXSTYLE) != (args.group == config.MIXSTYLE_GROUP):
        parser.error("MixStyle group and NNDL_MIXSTYLE must agree")
    options = b_options()
    base_hash = config.config_hash_for_group(args.group, args.aug_manifest)
    run_hash = experiment_hash(base_hash, options, args.smoke_steps)

    tag = args.tag or f"{args.group}_s{args.seed}"
    if args.tag is None and run_hash != base_hash:
        tag += f"_b{run_hash}"
    if args.smoke_steps:
        tag += "_smoke"
    if Path(tag).name != tag or tag in (".", ".."):
        parser.error("--tag must be a directory name, not a path")
    out_dir = args.out_root / tag
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing run: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    train_ds = data.load_train_dataset(args.group, args.aug_manifest)
    # Step budget.  Every group is trained for the same number of *epochs*
    # over its own training set: the budget is derived from the size of
    # the data, not handed out as a constant.  The Original group (1,349
    # images) gets 30 * ceil(1349/64) = 660 steps, exactly as before, and
    # an augmented group (2,698 images) gets 1,290 steps instead of 660 --
    # the half of its training that it used to miss.  A subset run keeps
    # the reduced budget of the smoke-test protocol.
    total_steps = config.total_steps_of_group(args.group, args.aug_manifest)
    if args.smoke_steps:
        total_steps = min(total_steps, args.smoke_steps)
    if not len(train_ds) or total_steps <= 0:
        raise ValueError("Training dataset and step budget must be nonempty")
    training_config = config.training_config(args.group, args.aug_manifest)
    training_config.update(label_smoothing=options["label_smoothing"],
                           total_steps=total_steps, b_options=options,
                           smoke_steps=args.smoke_steps)
    write_json(out_dir / "run_config.json", {
        "group": args.group, "seed": args.seed, "config_hash": run_hash,
        "base_config_hash": base_hash, "hash_schema": "nndl-b-v1",
        "training_config": training_config, "smoke_test": bool(args.smoke_steps),
        "device": config.DEVICE, "torch_version": torch.__version__,
    })
    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
        num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=False,
        persistent_workers=config.NUM_WORKERS > 0,
    )
    print(f"[{tag}] train images: {len(train_ds)}  device: {config.DEVICE}",
          flush=True)

    model = build_model(mixstyle=config.MIXSTYLE,
                        mixstyle_p=config.MIXSTYLE_P,
                        mixstyle_alpha=config.MIXSTYLE_ALPHA)
    criterion = nn.CrossEntropyLoss(label_smoothing=options["label_smoothing"])
    optimizer = torch.optim.SGD(model.parameters(), lr=config.LR,
                                momentum=config.MOMENTUM,
                                weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps)

    def eval_loader(split):
        dataset = data.load_eval_dataset(split)
        if args.smoke_steps:
            dataset = Subset(dataset, range(min(16, len(dataset))))
        return DataLoader(dataset, batch_size=128, shuffle=False,
                          num_workers=config.NUM_WORKERS, pin_memory=True)

    val_loader = eval_loader("photo_val")

    target_loaders = {}
    if args.eval_targets:
        for split in ("art_painting_test", "cartoon_test", "sketch_test"):
            target_loaders[split] = eval_loader(split)

    history = []
    best = {"step": -1, "val_acc": -1.0}
    step = 0
    t0 = time.time()
    model.train()
    while step < total_steps:
        for images, labels in train_loader:
            if step >= total_steps:
                break
            images = images.to(config.DEVICE, non_blocking=True)
            labels = labels.to(config.DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, images, labels, criterion, options)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at step {step + 1}")
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            if args.save_every and (step % args.save_every == 0 or step == total_steps):
                torch.save(model.state_dict(), out_dir / f"step_{step:04d}.pt")

            if step % config.EVAL_EVERY == 0 or step == total_steps:
                val_acc = evaluate_model(model, val_loader)
                record = {"step": step, "loss": loss.item(), "val_acc": val_acc}
                marker = ""
                if val_acc > best["val_acc"]:
                    best = {"step": step, "val_acc": val_acc}
                    if config.SAVE_BEST_CHECKPOINT:
                        torch.save(model.state_dict(), out_dir / "best.pt")
                    if not config.SAVE_BEST_CHECKPOINT:
                        marker = " *"
                if args.eval_targets:
                    for split in ("art_painting_test", "cartoon_test", "sketch_test"):
                        record[split] = evaluate_model(
                            model, target_loaders[split])
                history.append(record)
                extra = "".join(f" {k.replace('_test','')[:5]} {record[k]*100:5.2f}"
                                for k in ("art_painting_test", "cartoon_test", "sketch_test")
                                if k in record)
                print(f"[{tag}] step {step:4d}/{total_steps}  "
                      f"loss {loss.item():.4f}  val {val_acc*100:5.2f}%{marker}"
                      f"{extra}  ({time.time()-t0:.0f}s)", flush=True)
                model.train()

    torch.save(model.state_dict(), out_dir / "last.pt")
    summary_best = {"step": total_steps, "val_acc": history[-1]["val_acc"]}
    summary = {
        "group": args.group,
        "seed": args.seed,
        "tag": tag,
        "train_images": len(train_ds),
        "aug_manifest": str(args.aug_manifest) if args.aug_manifest else None,
        "config_hash": run_hash,
        "base_config_hash": base_hash,
        "hash_schema": "nndl-b-v1",
        "training_config": training_config,
        "smoke_test": bool(args.smoke_steps),
        "best_val_acc": best["val_acc"],
        "best_step": best["step"],
        "reported_val_acc": summary_best["val_acc"],
        "reported_step": summary_best["step"],
        "total_steps": total_steps,
        "subset_size": config.SUBSET_SIZE,
        "wall_time_sec": round(time.time() - t0, 1),
        "history": history,
    }
    write_json(out_dir / "train_summary.json", summary)
    print(f"[{tag}] done. best val {best['val_acc']*100:.2f}% @ step {best['step']}")

    if args.eval_final:
        # Reload the actual saved checkpoint to test the save/load path.
        model.load_state_dict(torch.load(out_dir / "last.pt", map_location=config.DEVICE,
                                         weights_only=True))
        splits = ("photo_val", "photo_test", "art_painting_test", "cartoon_test", "sketch_test")
        metrics = {split: prediction_metrics(model, eval_loader(split)) for split in splits}
        results = {"group": args.group, "seed": args.seed, "run": str(out_dir),
                   "checkpoint": "last.pt", "config_hash": run_hash,
                   "base_config_hash": base_hash, "hash_schema": "nndl-b-v1",
                   "training_config": training_config, "smoke_test": bool(args.smoke_steps),
                   **{split: item["accuracy"] for split, item in metrics.items()},
                   "metrics": metrics}
        results["cross_domain_avg"] = sum(results[s] for s in splits[2:]) / 3
        write_json(out_dir / "eval_last.json", results)
        print(f"[{tag}] final evaluation saved: {out_dir / 'eval_last.json'}")

    if args.discard_checkpoint:
        for name in ("last.pt", "best.pt"):
            candidate = out_dir / name
            if candidate.is_file():
                candidate.unlink()
        print(f"[{tag}] checkpoint removed (the numbers are in the summary)")


if __name__ == "__main__":
    main()
