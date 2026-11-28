#!/usr/bin/env python3
"""离线原语实验台架：不经 LLM、不经 RPC，直接复用生产 trial 管线在公开验证集上测量。

用途：在消耗 PyTRiO 额度之前，快速验证原语/超参改动对主指标的真实影响。
与引擎 round-1 trial 的唯一区别是提案来自命令行而非 LLM。

用法：
  # 单配方
  python3 .eval/lab_offline.py --dataset B --data .datasets/cpu-b-rul-20261110-v1 \
      --recipe '{"id":"bearing_clip","profile":"scale_invariant","epochs":4,"lr":0.0008,
                 "l2":0.002,"loss":"mse","shrinkage":0.7,"target_transform":"clip",
                 "target_clip_cap":400,"experts":["ridge","lgbm"],"alpha":0.7,
                 "tree_params":{"n_estimators":100,"max_depth":3,"min_child_samples":100}}'
  # clip cap 网格（在基础配方上扫 target_clip_cap）
  python3 .eval/lab_offline.py --dataset B --data .datasets/cpu-b-rul-20261110-v1 \
      --base <同上不含 target_transform/cap> --clip-caps 150,250,350,450,600,800
  # A 数据集 cap 网格换成 --aug-sigmas / 直接多 --recipe
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "sdk_src"))

from rsi_engine import diagnostics, primitives  # noqa: E402
from rsi_engine.cep_model import CEPPool, MLPBackbone, checkpoint_sha256, migrate, train_backbone  # noqa: E402
from rsi_engine.contracts import Dataset, load_rows  # noqa: E402
from contest_submission import (  # noqa: E402
    _augmented_prediction, _score, _sandbox_guard_ok, _target_space_y,
)

TASKS = {"A": "classification", "B": "regression", "C": "regression"}


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_recipe(parent, parent_sha, train_ds, val_ds, classes, task, dataset_key, params, log):
    started = time.monotonic()
    profile = params.get("profile")
    trial_spec = dict(primitives.attach_paths(
        primitives.fit_feature_spec(train_ds, profile or "auto"), train_ds.paths))
    transform = str(params.get("target_transform", "") or "")
    if transform in ("none", "raw"):
        transform = ""
    clip_cap = float(params.get("target_clip_cap", 0.0) or 0.0)
    if transform:
        trial_spec["target_transform"] = transform
        if clip_cap > 0:
            trial_spec["target_clip_cap"] = clip_cap
        else:
            trial_spec.pop("target_clip_cap", None)
    else:
        trial_spec.pop("target_transform", None)
        trial_spec.pop("target_clip_cap", None)
    model = migrate(copy.deepcopy(parent), trial_spec, parent_sha)
    y_space = _target_space_y(train_ds.y, transform, clip_cap) if task == "regression" else train_ds.y
    train_space = Dataset(**{**train_ds.__dict__, "y": y_space}) if task == "regression" else train_ds
    if task == "regression":
        model.meta["target_mean"] = float(y_space.mean())
        model.meta["target_scale"] = max(float(y_space.std()), 1.0)
    if params.get("shrinkage"):
        from rsi_engine.cep_model import shrink_backbone
        model = shrink_backbone(model, params["shrinkage"])
    budget = {k: params[k] for k in ("epochs", "lr", "l2", "loss", "asym_weight",
                                     "oversample", "effective_beta", "class_weight",
                                     "augment_gain_sigma", "augment_block_size",
                                     "sample_weight_power") if k in params}
    train_backbone(model, train_space, trial_spec, budget, int(params.get("seed", 42)))
    pool = CEPPool(task, classes, alpha=params.get("alpha", 0.2),
                   feature_mode=params.get("feature_mode", "full"),
                   base_dim=len(trial_spec.get("base_paths", [])))
    pool.fit(model, train_space, trial_spec, params.get("experts", ["ridge"]),
             int(params.get("seed", 42)), alpha=params.get("alpha", 0.2),
             feature_mode=params.get("feature_mode", "full"),
             base_dim=len(trial_spec.get("base_paths", [])),
             logistic_c=float(params.get("logistic_c", 0.5)),
             views=params.get("views"), view_weights=params.get("view_weights"),
             logit_bias=bool(params.get("logit_bias", False)),
             asym_weight=float(params.get("asym_weight", 1.0)),
             conservative_bias=float(params.get("conservative_bias", 0.0)),
             prior_strength=float(params.get("prior_strength", 0.3)),
             class_balanced=bool(params.get("class_balanced", True)),
             tree_params=params.get("tree_params"))
    val_prediction = _augmented_prediction(model, pool, trial_spec, val_ds)
    metrics = diagnostics.evaluate(val_ds.y, val_prediction, task, classes, dataset_key)
    metrics["score"] = _score(metrics, task)
    metrics["guard_ok"] = _sandbox_guard_ok(metrics, dataset_key, task)
    metrics["cpu_seconds"] = round(time.monotonic() - started, 1)
    metrics["recipe_id"] = params.get("id", "?")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=list(TASKS))
    parser.add_argument("--data", required=True, help="数据集根目录（含 public/train.jsonl 等）")
    parser.add_argument("--recipe", action="append", default=[],
                        help="JSON 配方，可重复传多个")
    parser.add_argument("--recipes-file", help="JSON 数组文件，多条配方")
    parser.add_argument("--clip-caps", help="在 --base 配方上扫 clip cap（逗号分隔）")
    parser.add_argument("--base", help="clip 网格的基础配方 JSON（不含 target_transform）")
    parser.add_argument("--tag", default="lab")
    args = parser.parse_args()

    task = TASKS[args.dataset]
    data_root = Path(args.data)
    parent_path = data_root / "checkpoint.npz"
    parent = MLPBackbone.load(parent_path)
    parent_sha = checkpoint_sha256(parent_path)
    classes = list(parent.meta.get("classes", []))
    train_ds = load_rows(load_jsonl(data_root / "public" / "train.jsonl"), task,
                         args.dataset, classes=classes or None)
    val_ds = load_rows(load_jsonl(data_root / "public" / "validation.jsonl"), task,
                       args.dataset, classes=classes or None,
                       expected_paths=train_ds.paths)
    log = lambda *a: print(*a, flush=True)
    log(f"[{args.tag}] dataset={args.dataset} task={task} train={len(train_ds)} val={len(val_ds)} "
        f"parent_paths={len(train_ds.paths)}")

    recipes = []
    for raw in args.recipe:
        recipes.append(json.loads(raw))
    if args.recipes_file:
        recipes.extend(json.loads(Path(args.recipes_file).read_text(encoding="utf-8")))
    if args.clip_caps:
        base = json.loads(args.base)
        for cap in (float(v) for v in args.clip_caps.split(",")):
            item = dict(base)
            item["target_transform"] = "clip"
            item["target_clip_cap"] = cap
            item["id"] = "%s@cap%g" % (base.get("id", "clip"), cap)
            recipes.append(item)
    if not recipes:
        parser.error("需要 --recipe / --recipes-file / --clip-caps 之一")

    results = []
    for params in recipes:
        try:
            metrics = run_recipe(parent, parent_sha, train_ds, val_ds, classes, task,
                                 args.dataset, params, log)
        except Exception as exc:  # noqa: BLE001
            metrics = {"recipe_id": params.get("id", "?"), "error": repr(exc)}
        results.append(metrics)
        log(json.dumps(metrics, ensure_ascii=False, default=str)[:600])

    print("\n=== SUMMARY (%s) ===" % args.tag)
    key = "macro_f1" if task == "classification" else "rmse"
    rows = sorted([r for r in results if key in r],
                  key=lambda r: -r[key] if task == "classification" else r[key])
    for r in rows:
        extras = {k: round(v, 4) for k, v in r.items()
                  if k in ("mae", "early_rmse", "late_rmse", "overestimation_rate",
                           "accuracy", "nasa_score", "cpu_seconds", "guard_ok")
                  and isinstance(v, (int, float, bool))}
        print("%-24s %s=%.4f %s" % (r.get("recipe_id", "?"), key, r[key], extras))
    for r in results:
        if "error" in r:
            print("%-24s ERROR %s" % (r.get("recipe_id", "?"), r["error"]))


if __name__ == "__main__":
    main()
