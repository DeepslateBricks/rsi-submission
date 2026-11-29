"""Workspace v2 entry: controlled dual-loop RSI over the official CPU MLP."""
import copy
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from contest_harness import Round

from rsi_engine import aide_search, diagnostics, gatekeeper, primitives
from rsi_engine.cep_model import (CEPPool, MLPBackbone, checkpoint_sha256, migrate,
                                  parent_checkpoint_path, predict_one, train_backbone)
from rsi_engine.contracts import Dataset, group_folds, load_rows, sample_vector, validate_no_leak
from rsi_engine.router_skill import PilotRouter, context_vector, evoguard_update
from rsi_engine.state_store import StateStore

TASKS = ["classification", "regression"]
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]

# ── 跨阶段回放缓冲（抗遗忘）────────────────────────────────────────
# 正式评测是漂移流：每阶段的 /data 投影会变，持续训练在新数据上会遗忘
# 旧阶段（客观评分「稳定性与抗遗忘」按旧阶段样本测保持率，95% 满分）。
# 引擎把每轮训练行并入常驻回放库（按 id 去重、水库采样均匀覆盖整条流），
# 之后每轮以 当前数据+回放 的并集训练——当前数据仍占大头，适应不被拖慢。
REPLAY_ABS_CAP = 15000        # 回放库绝对上限（控 state 体积与训练 CPU）
REPLAY_MIX_FRACTION = 0.30    # 每轮回放用量 ≤ 当前行数的 30%（保适应速度）


def _row_key(row):
    rid = row.get("id")
    return None if rid is None else str(rid)


def update_replay_reservoir(state, rows):
    """把本轮训练行并入回放库：仅收录新见 id（跨轮去重），水库采样 R 算法
    保证对整条数据流的均匀覆盖。静态数据下首轮即收满、后续零改动。"""
    reservoir = state.setdefault("replay_rows", [])
    seen = set(state.get("replay_seen_ids", []))
    count = int(state.get("replay_stream_count", 0))
    rng = np.random.default_rng(9173 + int(state.get("round", 0)) * 104729)
    new_items = []
    for row in rows:
        key = _row_key(row)
        if key is None or key in seen:
            continue
        seen.add(key)
        new_items.append(row)
    for row in new_items:
        count += 1
        if len(reservoir) < REPLAY_ABS_CAP:
            reservoir.append(row)
        else:
            j = int(rng.integers(0, count))
            if j < REPLAY_ABS_CAP:
                reservoir[j] = row
    state["replay_seen_ids"] = sorted(seen)
    state["replay_stream_count"] = count
    return len(new_items)


def mix_replay_rows(state, train_rows):
    """当前训练行 + 回放采样（排除与当前重复的 id，用量 ≤ 30% 当前行数）。"""
    replay = state.get("replay_rows") or []
    if not replay:
        return train_rows
    cap = int(len(train_rows) * REPLAY_MIX_FRACTION)
    if cap <= 0:
        return train_rows
    current_ids = {_row_key(r) for r in train_rows if _row_key(r) is not None}
    rng = np.random.default_rng(31337 + int(state.get("round", 0)) * 7919)
    picked = []
    for i in rng.permutation(len(replay)):
        row = replay[i]
        key = _row_key(row)
        if key is not None and key in current_ids:
            continue
        picked.append(row)
        if len(picked) >= cap:
            break
    if not picked:
        return train_rows
    return train_rows + picked


def data_fingerprint(train_ds):
    """投影指纹：分组集合 + 特征一阶矩，用于跨轮漂移检测。"""
    x = np.asarray(train_ds.x, dtype=np.float64)
    return {
        "groups": sorted({str(g) for g in train_ds.groups}),
        "mean": [round(float(v), 6) for v in x.mean(axis=0)],
        "std": [round(float(v), 6) for v in x.std(axis=0)],
    }


def detect_data_drift(state, fp):
    """与上一轮投影指纹对比：分组集合重合度骤降或特征均值显著漂移即判定
    漂移。静态数据下指纹逐轮一致，绝不误触发。"""
    prev = state.get("data_fingerprint")
    state["data_fingerprint"] = fp
    if not prev:
        return False
    g_prev = set(prev.get("groups") or [])
    g_now = set(fp["groups"])
    union = g_prev | g_now
    jacc = (len(g_prev & g_now) / len(union)) if union else 1.0
    prev_std = np.asarray(prev.get("std") or [], dtype=np.float64)
    prev_mean = np.asarray(prev.get("mean") or [], dtype=np.float64)
    shift = 0.0
    if len(prev_std) == len(fp["mean"]) and len(prev_std):
        denom = np.where(prev_std < 1e-9, 1.0, prev_std)
        shift = float(np.max(np.abs(np.asarray(fp["mean"]) - prev_mean) / denom))
    return bool(jacc < 0.7 or shift > 2.0)

# Local-development mounts only. The platform never sets these variables.
if os.environ.get("RSI_MODEL_ROOT"):
    import contest_harness.predict as _predict_module
    _predict_module.model_dir = lambda: Path(os.environ["RSI_MODEL_ROOT"])
logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("rsi.submission")


def _declared_parent_files(rnd):
    descriptor = rnd.parent.descriptor
    return list(descriptor.get("checkpoint_paths", [])) + list(descriptor.get("code_paths", []))


def _load_parent_spec(rnd, train_dataset):
    declared = _declared_parent_files(rnd)
    if "model_spec.json" in declared:
        try:
            spec = json.loads(rnd.parent.path("model_spec.json").read_text(encoding="utf-8"))
            if isinstance(spec.get("feature_spec"), dict):
                feature_spec = spec["feature_spec"]
                # Carry CEP blend state into the feature spec so diagnostics
                # evaluate the parent with the same alpha as predict does.
                feature_spec["_cep_alpha"] = spec.get("alpha", 0.2)
                feature_spec["_cep_feature_mode"] = spec.get("cep_feature_mode", "full")
                feature_spec["_cep_base_dim"] = spec.get("cep_base_dim", len(train_dataset.paths))
                spec = feature_spec
            spec.setdefault("base_paths", train_dataset.paths)
            return spec
        except Exception as exc:
            log.warning("parent model_spec unreadable: %s", exc)
    spec = primitives.fit_feature_spec(train_dataset)
    return primitives.attach_paths(spec, train_dataset.paths)


def _load_parent_pool(rnd, backbone, spec, state):
    declared = _declared_parent_files(rnd)
    if "cep_bundle.npz" in declared:
        try:
            path = rnd.parent.path("cep_bundle.npz")
            return CEPPool.load(path, backbone.meta["task"], backbone.meta["classes"],
                                spec.get("_cep_alpha", spec.get("alpha", 0.2)), spec)
        except Exception as exc:
            log.warning("parent CEP bundle unreadable: %s", exc)
    return CEPPool(backbone.meta["task"], backbone.meta["classes"], alpha=spec.get("alpha", 0.2))


def _augmented_prediction(model, pool, spec, dataset):
    x = primitives.features_for_model(dataset.x, spec, model.meta["paths"])
    base = model.predict(x)
    final = pool.predict(model, x, base)
    return _invert_prediction(final, spec)


def _invert_prediction(prediction, spec):
    """目标空间逆变换：模型头输出变换空间值，评估/对比统一回到原始空间。

    sqrt：平方还原。clip（分段常值 RUL 标签）：模型从未见过 >cap 的标签，
    其在 cap 之上的外推是噪声，直接截断到 cap——这正是 piecewise 标签的语义。
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    if not model_task_is_regression(spec):
        return prediction
    transform = spec.get("target_transform")
    if transform == "sqrt":
        return np.square(np.maximum(prediction, 0.0))
    if transform == "clip":
        cap = float(spec.get("target_clip_cap", 0.0) or 0.0)
        if cap > 0:
            return np.minimum(prediction, cap)
    return prediction


def model_task_is_regression(spec):
    """目标逆变换仅对回归有意义；spec 本身不带 task，通过 dataset_key 判定。"""
    return spec.get("dataset_key") in ("B", "C") or spec.get("task") == "regression"


def _target_space_y(y, transform, clip_cap=0.0):
    y = np.asarray(y, dtype=np.float64)
    if transform == "sqrt":
        return np.sqrt(np.maximum(y, 0.0))
    if transform == "clip":
        cap = float(clip_cap or 0.0)
        if cap > 0:
            return np.minimum(y, cap)
    return y


def _subset_dataset(dataset, index):
    return Dataset(task=dataset.task, dataset_key=dataset.dataset_key, paths=dataset.paths,
                   x=dataset.x[index], y=dataset.y[index],
                   ids=[dataset.ids[i] for i in index], groups=[dataset.groups[i] for i in index],
                   metas=[dataset.metas[i] for i in index], classes=dataset.classes)


def _pool_kinds(pool):
    kinds = []
    for expert in pool.experts:
        kind = expert.get("kind", "")
        kinds.append("lgbm" if kind.startswith("lgbm") else kind)
    return kinds or ["ridge"]


def _oof_anchor(dataset, spec, base_model, recipe, task, classes, dataset_key, n_splits=3):
    """Group-CV OOF anchor metrics for a full pipeline recipe (train-only, leakage-free).

    逐折从零初始化重训完整管线（骨干 + CEP 专家），候选与父配方使用完全相同的协议
    （同一折划分、epochs≤4、树≤150、同一 spec 视图），因此锚点对比度量的是配方
    的组内泛化能力：既不带父检查点对全量 train 的 in-sample 泄漏，也不会因
    in-sample 过拟合误差误杀去过拟合候选。返回整体主指标（OOF 预测 vs 原始 y）。
    """
    transform = str(recipe.get("target_transform", "") or "")
    clip_cap = float(recipe.get("target_clip_cap", 0.0) or 0.0)
    folds = group_folds(dataset.groups, n_splits=n_splits, seed=42)
    is_classification = task == "classification"
    oof = np.full((len(dataset), len(classes)), np.nan) if is_classification else np.full(len(dataset), np.nan)
    budget = {
        "epochs": max(1, min(4, int(recipe.get("epochs", 3)))),
        "lr": float(recipe.get("lr", 0.001)), "l2": float(recipe.get("l2", 1e-4)),
        "loss": recipe.get("loss", "mse"), "asym_weight": float(recipe.get("asym_weight", 2.0)),
        # 加权与收缩必须透传：候选/父锚点的差异常常就在这两项上
        # （此前锚点忽略 wp，导致 wp0/wp1 候选的锚点完全相同，失去区分度）。
        "sample_weight_power": float(recipe.get("sample_weight_power", 0.0) or 0.0),
    }
    tree_params = dict(recipe.get("tree_params") or {})
    if tree_params.get("n_estimators"):
        tree_params["n_estimators"] = min(int(tree_params["n_estimators"]), 150)
    kinds = list(recipe.get("experts") or ["ridge"])[:3]
    base_dim = len(spec.get("base_paths", []))
    seed = int(recipe.get("seed", 42))
    hidden = int(base_model.meta.get("hidden", 32))
    for fold in np.unique(folds):
        holdout = np.where(folds == fold)[0]
        train_index = np.where(folds != fold)[0]
        if len(holdout) == 0 or len(train_index) < 2:
            continue
        try:
            fold_train_raw = _subset_dataset(dataset, train_index)
            fold_train = Dataset(**{**fold_train_raw.__dict__,
                                    "y": _target_space_y(fold_train_raw.y, transform, clip_cap)})
            fold_model = MLPBackbone(task, dataset.paths, classes if is_classification else [],
                                     fold_train.x, fold_train.y, hidden=hidden,
                                     seed=seed + int(fold))
            # 迁移到 spec 视图（衍生特征零初始化），与真实 trial 管线的列结构一致。
            fold_model = migrate(fold_model, spec, None)
            train_backbone(fold_model, fold_train, spec, budget, seed)
            fold_pool = CEPPool(task, classes, alpha=float(recipe.get("alpha", 0.2)),
                                feature_mode=str(recipe.get("feature_mode", "full")),
                                base_dim=base_dim)
            fold_pool.fit(fold_model, fold_train, spec, kinds, seed,
                          alpha=float(recipe.get("alpha", 0.2)),
                          feature_mode=str(recipe.get("feature_mode", "full")),
                          base_dim=base_dim,
                          logistic_c=float(recipe.get("logistic_c", 0.5)),
                          views=recipe.get("views"), view_weights=recipe.get("view_weights"),
                          logit_bias=bool(recipe.get("logit_bias", False)),
                          asym_weight=float(recipe.get("asym_weight", 1.0)),
                          conservative_bias=float(recipe.get("conservative_bias", 0.0)),
                          class_balanced=bool(recipe.get("class_balanced", True)),
                          tree_params=tree_params or None)
            x_hold = primitives.features_for_model(dataset.x[holdout], spec, fold_model.meta["paths"])
            base = fold_model.predict(x_hold)
            pred = _invert_prediction(fold_pool.predict(fold_model, x_hold, base), spec)
            oof[holdout] = pred
        except Exception:
            log.warning("oof anchor fold failed", exc_info=True)
            continue
    valid = ~np.isnan(oof).any(axis=1) if is_classification else ~np.isnan(oof)
    if int(valid.sum()) < 2:
        return None
    return diagnostics.evaluate(dataset.y[valid], oof[valid], task, classes, dataset_key)


def _score(metrics, task):
    value = metrics.get("macro_f1") if task == "classification" else metrics.get("rmse")
    return float(value) if task == "classification" else -float(value)


def _sandbox_guard_ok(metrics, dataset_key, task):
    """沙盒预筛：回归 trial 须满足失衡/NASA 温和护栏才进入 winner 竞争。

    若全部 trial 都不满足则回退全集（与门控 Track-2 同向，提前避免浪费
    OOF 锚点预算在注定被拦的候选上）。
    """
    if task != "regression":
        return True
    over = metrics.get("overestimation_rate")
    if over is not None and float(over) > 0.70:
        return False
    late, early = metrics.get("late_rmse"), metrics.get("early_rmse")
    if late is not None and early is not None and float(early) > 0 \
            and float(late) > float(early) * 4.0:
        return False
    return True


def train(rnd: Round):
    started = time.monotonic()
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    work.mkdir(parents=True, exist_ok=True)
    store = StateStore(rnd, work)
    state = store.data
    state["task"] = rnd.task.get("task")
    state["dataset_key"] = rnd.dataset_key
    state["round"] = int(rnd.round_index)
    state["drift_regime"] = state.get("drift_regime", "stable")

    history = rnd.history()
    train_rows = list(rnd.data.training_rows())
    validation_rows = list(rnd.data.validation_rows())
    task = rnd.task.get("task")
    if task not in ("classification", "regression"):
        raise ValueError("task contract is invalid")

    if os.environ.get("RSI_PARENT_ROOT"):
        rnd.parent.root = Path(os.environ["RSI_PARENT_ROOT"])
    parent_path, parent_filename = parent_checkpoint_path(rnd)
    parent_backbone = MLPBackbone.load(parent_path)
    classes = parent_backbone.meta["classes"]
    train_ds = load_rows(train_rows, task, rnd.dataset_key, classes=classes)
    validate_no_leak(train_ds)
    validation_ds = load_rows(validation_rows, task, rnd.dataset_key, classes=classes,
                              expected_paths=train_ds.paths)
    validate_no_leak(validation_ds)

    # ── 漂移检测与回放（漂移流适配）────────────────────────────────
    drift = detect_data_drift(state, data_fingerprint(train_ds))
    update_replay_reservoir(state, train_rows)
    if drift and int(rnd.round_index) > 1:
        # 投影切换：预漂移分布下的探索记忆（已试签名/冷却/连击）失效，重置；
        # 本轮放宽 trial 预算，尽快在 drifted 数据上找回合格候选。
        state["tried_signatures"] = []
        state["cooldown_primitives"] = []
        state["rollback_streak"] = 0
        log.warning("round %d: data drift detected; exploration memory reset",
                    int(rnd.round_index))
    combined_rows = mix_replay_rows(state, train_rows)
    if len(combined_rows) > len(train_rows):
        try:
            combined_ds = load_rows(combined_rows, task, rnd.dataset_key, classes=classes,
                                    expected_paths=train_ds.paths)
            validate_no_leak(combined_ds)
            log.info("round %d: training on %d current + %d replay rows",
                     int(rnd.round_index), len(train_rows), len(combined_rows) - len(train_rows))
        except Exception as exc:
            log.warning("replay mix unusable this round (%s); falling back to current rows", exc)
            combined_ds = train_ds
    else:
        combined_ds = train_ds
    train_ds = combined_ds

    spec = _load_parent_spec(rnd, train_ds)
    pool = _load_parent_pool(rnd, parent_backbone, spec, state)
    parent_sha = (rnd.parent.checkpoint_sha256 or "").replace("sha256:", "")
    report = diagnostics.compute_report(train_ds, validation_ds, parent_backbone, pool, spec,
                                        int(rnd.round_index), state, parent_sha)
    state["drift_regime"] = report["drift_regime"]
    parent_metrics = report["val"]
    parent_train_metrics = report["train"]
    parent_prediction = _augmented_prediction(parent_backbone, pool, spec, validation_ds)
    if task == "classification":
        # 类级 e-process：与宏 F1 严格对应（见 diagnostics.class_losses）。
        parent_losses = diagnostics.class_losses(validation_ds.y, parent_prediction, classes)
    else:
        parent_losses = diagnostics.block_losses(validation_ds.y, parent_prediction, validation_ds.groups,
                                                 task, classes)
    parent_transform = str(spec.get("target_transform", "") or "")
    log.info("round %d report=%s", rnd.round_index, json.dumps(report, ensure_ascii=False)[:900])

    router = PilotRouter(state.get("router"))
    context = context_vector(report, state)
    action = router.select(context)
    proposals, receipt, action = aide_search.propose(rnd, report, state, action, history)
    log.info("router=%s proposals=%d", action, len(proposals))

    deadline = started + (float(rnd.wall_seconds) * (0.80 if drift else 0.72)
                          if getattr(rnd, "wall_seconds", None) else 480)
    trials = []
    trials_root = work / ("trials_r%d" % int(rnd.round_index))
    trials_root.mkdir(exist_ok=True)
    for position, proposal in enumerate(proposals):
        if time.monotonic() > deadline:
            log.warning("trial budget exhausted after %d trials", position)
            break
        trial_dir = trials_root / ("trial_%d" % position)
        trial_dir.mkdir(exist_ok=True)
        started_trial = time.monotonic()
        try:
            params = proposal["params"]
            requested_profile = params.get("profile", "auto")
            if requested_profile not in ("auto", spec.get("profile")):
                trial_spec = primitives.attach_paths(
                    primitives.fit_feature_spec(train_ds, requested_profile), train_ds.paths)
            else:
                trial_spec = dict(spec)
            # 目标空间：候选默认继承父模型空间，也可显式切换（sqrt / clip / 原始）。
            transform = str(params.get("target_transform", trial_spec.get("target_transform", "")) or "")
            if transform in ("none", "raw"):
                transform = ""
            clip_cap = 0.0
            if transform == "clip":
                clip_cap = float(params.get("target_clip_cap",
                                            trial_spec.get("target_clip_cap", 0.0)) or 0.0)
            if transform:
                trial_spec["target_transform"] = transform
                if clip_cap > 0:
                    trial_spec["target_clip_cap"] = clip_cap
                else:
                    trial_spec.pop("target_clip_cap", None)
            else:
                trial_spec.pop("target_transform", None)
                trial_spec.pop("target_clip_cap", None)
            # 关键：从父模型的独立快照迁移。migrate 在路径一致时返回原对象，
            # 若不深拷贝，多个 trial 会共享并依次变异同一个父对象，
            # 导致「trial 评估的权重」与「序列化落盘的权重」不一致。
            model = migrate(copy.deepcopy(parent_backbone), trial_spec, parent_sha)
            train_ds_space = train_ds
            if task == "regression":
                y_space = _target_space_y(train_ds.y, transform, clip_cap)
                train_ds_space = Dataset(**{**train_ds.__dict__, "y": y_space})
                parent_cap = float(spec.get("target_clip_cap", 0.0) or 0.0)
                if transform != parent_transform or (transform == "clip" and clip_cap != parent_cap):
                    # 切换目标空间（含 clip cap 变化）时同步重建模型头归一化统计量。
                    model.meta["target_mean"] = float(y_space.mean())
                    model.meta["target_scale"] = max(float(y_space.std()), 1.0)
            if params.get("shrinkage"):
                from rsi_engine.cep_model import shrink_backbone
                model = shrink_backbone(model, params["shrinkage"])
            training_info = train_backbone(model, train_ds_space, trial_spec, params, proposal["seed"])
            trial_pool = CEPPool(task, classes, alpha=params.get("alpha", 0.2),
                                 feature_mode=params.get("feature_mode", "full"),
                                 base_dim=len(trial_spec.get("base_paths", [])))
            trial_pool.fit(model, train_ds_space, trial_spec, params.get("experts", ["ridge"]),
                           proposal["seed"], params.get("alpha", 0.2),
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
            val_prediction = _augmented_prediction(model, trial_pool, trial_spec, validation_ds)
            val_metrics = diagnostics.evaluate(validation_ds.y, val_prediction, task, classes,
                                               rnd.dataset_key)
            train_prediction = _augmented_prediction(model, trial_pool, trial_spec, train_ds)
            train_metrics = diagnostics.evaluate(train_ds.y, train_prediction, task, classes,
                                                 rnd.dataset_key)
            if task == "classification":
                losses = diagnostics.class_losses(validation_ds.y, val_prediction, classes)
            else:
                losses = diagnostics.block_losses(validation_ds.y, val_prediction, validation_ds.groups,
                                                  task, classes)
            result = {
                "directory": trial_dir, "model": model, "pool": trial_pool, "spec": trial_spec,
                "val_metrics": val_metrics, "train_metrics": train_metrics,
                "losses": losses, "proposal": proposal, "training": training_info,
                "cpu_seconds": time.monotonic() - started_trial,
                "score": _score(val_metrics, task),
            }
            trials.append(result)
            log.info("trial %d %s score=%.4f cpu=%.2fs", position, proposal["primitive_id"],
                     result["score"], result["cpu_seconds"])
        except Exception as exc:
            log.exception("trial %d failed", position)
            continue

    # ── 选中提交内容 ────────────────────────────────────────────────
    # 客观评分（平均性能提升/最差阶段/稳定性/恢复速度）按逐轮测量流计算：
    # 明知劣于父代的候选会在流里砸出深谷，整轮失败更糟。因此：
    #   - trials 全部失败/超时 → hold（提交父产物副本）；
    #   - 最优 trial 实测仍劣于父代 → hold。
    # hold 轮实测≈父代、判定 kept_parent、父链不变，下一轮从最优状态继续
    # （恢复成本为零），运行流的形状保持平稳。
    winner = None
    hold_reason = None
    if trials:
        eligible = [item for item in trials
                    if _sandbox_guard_ok(item["val_metrics"], rnd.dataset_key, task)]
        winner = max(eligible or trials, key=lambda item: item["score"])
        winner_primary = gatekeeper.primary_value(winner["val_metrics"], task)
        parent_primary = gatekeeper.primary_value(parent_metrics, task)
        if winner_primary is None or parent_primary is None:
            hold_reason = "sandbox/parent 指标缺失"
        elif task == "regression":
            if winner_primary > parent_primary * 1.005:
                hold_reason = "全部 trial 实测劣于父代（沙盒验证口径）"
        elif winner_primary < parent_primary * 0.995:
            hold_reason = "全部 trial 实测劣于父代（沙盒验证口径）"
    else:
        hold_reason = "全部探索性 trial 失败或超出时限"

    candidate_dir = work / ("candidate_r%d" % int(rnd.round_index))
    if candidate_dir.exists():
        shutil.rmtree(candidate_dir)
    candidate_dir.mkdir()

    if winner is not None and hold_reason is None:
        winner["model"].save(candidate_dir / "checkpoint.npz")
        winner["pool"].serialize(candidate_dir / "cep_bundle.npz")
        model_spec = {
            "format": "rsi.model-spec.v1", "task": task, "dataset_key": rnd.dataset_key,
            "classes": classes, "base_paths": train_ds.paths, "feature_spec": winner["spec"],
            "alpha": winner["pool"].alpha, "experts": [expert["kind"] for expert in winner["pool"].experts],
            "cep_feature_mode": winner["pool"].feature_mode, "cep_base_dim": winner["pool"].base_dim,
            "migration": winner["model"].meta.get("migration", {}),
            "migrated_from_sha256": parent_sha, "round_index": int(rnd.round_index),
        }
        (candidate_dir / "model_spec.json").write_text(
            json.dumps(model_spec, ensure_ascii=False, sort_keys=True, allow_nan=False), encoding="utf-8")
        proposal = winner["proposal"]
        checkpoint_paths = ["checkpoint.npz", "cep_bundle.npz", "model_spec.json"]
    else:
        # hold：父产物逐字节副本，记录如实写明原因。
        checkpoint_paths = []
        for name in dict.fromkeys(_declared_parent_files(rnd) or ["checkpoint.npz"]):
            try:
                shutil.copy2(rnd.parent.path(name), candidate_dir / name)
                checkpoint_paths.append(name)
            except Exception as exc:
                log.warning("hold copy %s failed: %s", name, exc)
        checkpoint_paths = checkpoint_paths or ["checkpoint.npz"]
        proposal = {
            "hypothesis": "本轮无实测优于父代的探索结果；保持已验证最优父配置。",
            "change_summary": "hold：候选=父产物副本（%s）；原因=%s。" % (
                ",".join(checkpoint_paths), hold_reason),
            "primitive_id": "hold_parent",
            "params": {},
            "seed": 42 + int(rnd.round_index),
        }
        log.info("round %d hold: %s", int(rnd.round_index), hold_reason)

    submitted = rnd.submit_candidate(
        candidate_dir,
        hypothesis=proposal["hypothesis"],
        change_summary=proposal["change_summary"],
        configuration={"primitive_id": proposal["primitive_id"], "params": proposal.get("params", {}),
                       "router_action": action, "diagnostic_regime": report["drift_regime"],
                       "training": (winner or {}).get("training"), "hold_reason": hold_reason,
                       "round_index": int(rnd.round_index)},
        seed=int(proposal["seed"]),
        checkpoint_paths=checkpoint_paths,
        code_paths=[],
        predict_argv=PREDICT_ARGV,
    )
    summary = submitted.get("summary") or {}
    measured = summary.get("metrics") if isinstance(summary, dict) else None
    if not isinstance(measured, dict):
        measured = (winner or {}).get("val_metrics") or parent_metrics
    anchor_metrics = (state.get("frozen_anchor") or {}).get("metrics")
    measured_better = gatekeeper.better(measured, parent_metrics, task, 0.0)
    # Anchor-replay 基准：回归任务使用 Group-CV OOF（逐折重训、同协议），分类沿用 in-sample。
    if task == "regression":
        state["anchor_basis"] = "group_oof"
        # OOF 有预算护栏：剩余时间不足（留 10% wall 或至少 30s）时降级为 in-sample 基准。
        wall = float(rnd.wall_seconds) if getattr(rnd, "wall_seconds", None) else 480.0
        budget_ok = time.monotonic() < deadline - max(30.0, wall * 0.1)
        parent_recipe = {"epochs": 2, "lr": 0.001, "l2": 1e-4, "loss": "mse",
                         "experts": _pool_kinds(pool), "alpha": pool.alpha,
                         "tree_params": {}, "target_transform": parent_transform,
                         "target_clip_cap": float(spec.get("target_clip_cap", 0.0) or 0.0)}
        # 父配方 OOF 缓存：父未变化（回滚轮）直接复用，免去每轮 3 折从零重训。
        # 缓存键带上数据指纹（分组集合）：漂移换投影后旧锚点作废。
        cache = state.get("parent_anchor_oof_cache") or {}
        data_hash = str(len(train_ds)) + ":" + ",".join(
            sorted({str(g) for g in train_ds.groups}))[:200]
        cache_key = (parent_sha or str(rnd.parent.artifact_id)) + ":" + data_hash
        parent_anchor_metrics = None
        if cache.get("key") == cache_key and cache.get("metrics"):
            parent_anchor_metrics = cache["metrics"]
        elif budget_ok and (measured_better or int(rnd.round_index) == 1):
            # 资源效率：实测未优于父代时判定必为 ROLLBACK，父锚点只在
            # 首轮（冻结锚点初始化）或可能 ACCEPT 时才值得 3 折重训。
            parent_anchor_metrics = _oof_anchor(train_ds, spec, parent_backbone, parent_recipe,
                                                task, classes, rnd.dataset_key)
            if parent_anchor_metrics is not None:
                state["parent_anchor_oof_cache"] = {"key": cache_key, "metrics": parent_anchor_metrics}
        candidate_anchor_metrics = None
        if measured_better and winner is not None and budget_ok:
            candidate_recipe = dict(winner["proposal"]["params"])
            candidate_recipe["target_transform"] = str(winner["spec"].get("target_transform", "") or "")
            candidate_recipe["target_clip_cap"] = float(winner["spec"].get("target_clip_cap", 0.0) or 0.0)
            candidate_anchor_metrics = _oof_anchor(train_ds, winner["spec"], winner["model"],
                                                   candidate_recipe, task, classes, rnd.dataset_key)
        if parent_anchor_metrics is None:
            parent_anchor_metrics = parent_train_metrics
            state["anchor_basis"] = "group_oof_fallback_insample"
        if candidate_anchor_metrics is None:
            candidate_anchor_metrics = (winner or {}).get("train_metrics") or parent_train_metrics
            if winner is not None:
                state["anchor_basis"] = "group_oof_fallback_insample"
        if int(rnd.round_index) == 1:
            state["frozen_anchor_oof"] = {"metrics": parent_anchor_metrics}
    else:
        state["anchor_basis"] = "insample"
        candidate_anchor_metrics = (winner or {}).get("train_metrics") or parent_train_metrics
        parent_anchor_metrics = parent_train_metrics
    if task == "classification":
        # 类级 e-process 用均匀权重（1/K，paired_evalue 默认），与宏 F1 严格对应；
        # 块权重字典的键是样本块名，对类级损失会全部落空（weight=0 → e=1）。
        val_weights = None
    else:
        val_weights = diagnostics.block_weights(validation_ds.groups)
    candidate_losses = (winner or {}).get("losses") or parent_losses
    verdict = gatekeeper.decide(measured, parent_metrics, anchor_metrics,
                                candidate_anchor_metrics, parent_anchor_metrics,
                                candidate_losses, parent_losses, task, state,
                                candidate_weights=val_weights, parent_weights=val_weights)
    decision = verdict["decision"]
    selected = submitted["artifact_id"]
    if decision == "ROLLBACK":
        fallback = state.get("best_artifact_id")
        available = {item.get("artifact_id") for item in rnd.artifacts}
        if fallback and fallback in available and fallback != rnd.parent.artifact_id:
            restore = work / ("history_restore_r%d" % int(rnd.round_index))
            if not restore.exists():
                try:
                    rnd.restore_artifact(fallback, str(restore))
                    selected = fallback
                except Exception as exc:
                    log.warning("restore failed: %s", exc)
        if selected == submitted["artifact_id"]:
            selected = rnd.parent.artifact_id
    else:
        state["best_artifact_id"] = selected
        state["best_metrics"] = measured

    parent_primary = gatekeeper.primary_value(parent_metrics, task)
    measured_primary = gatekeeper.primary_value(measured, task)
    gain = 0.0
    if parent_primary and measured_primary:
        gain = (measured_primary - parent_primary) / max(abs(parent_primary), 1e-9)
        if task == "regression":
            gain = -gain
    usage = (receipt.response.get("usage") if receipt is not None and isinstance(receipt.response, dict) else {}) or {}
    used_tokens = float(usage.get("completion_tokens") or usage.get("total_tokens") or 0)
    reward = float(gain) - 0.02 * min(1.0, used_tokens / max(1, int(rnd.max_output_tokens)))
    router.update(action, context, reward)
    state["router"] = router.serialize()
    evoguard_update(state, decision, proposal["primitive_id"], gain,
                    (winner or {}).get("cpu_seconds", 0.0), int(rnd.round_index))
    store.event({"round": int(rnd.round_index), "action": action, "decision": decision,
                 "primitive": proposal["primitive_id"], "gain": gain,
                 "metrics": measured, "e_value": verdict["e_value"], "reason": verdict["reason"]})
    state["events"] = state.get("events", [])[-200:]
    state["last_verdict"] = verdict
    log.info("round %d verdict=%s %s", rnd.round_index, decision, verdict["reason"])
    store.save()

    try:
        rnd.finish(
            selected_artifact_id=selected,
            hypothesis=proposal["hypothesis"],
            change_summary=proposal["change_summary"],
            reason="诊断漂移=%s；路由=%s；平台指标=%s；父指标=%s；%s" % (
                report["drift_regime"], action, measured, parent_metrics, verdict["reason"]),
            configuration={"primitive_id": proposal["primitive_id"], "params": proposal.get("params", {}),
                           "router_action": action, "diagnostic_regime": report["drift_regime"],
                           "hold_reason": hold_reason, "gate": verdict},
            seed=int(proposal["seed"]),
            history_ids=[item["id"] for item in history],
            model_call_ids=list(rnd.call_ids),
        )
    except Exception:
        # 判定/收尾阶段的意外异常不应让整轮以 PARTICIPANT_EXCEPTION 告终
        # （失败轮在客观评分的稳定性与恢复速度上代价最高）。降级为最小
        # finish：保守保留父产物。若连降级 finish 都失败，只能如实上抛。
        log.exception("gate/finish failed; emitting degraded finish")
        try:
            rnd.finish(
                selected_artifact_id=rnd.parent.artifact_id,
                hypothesis="本轮判定阶段发生异常，保守保留父产物。",
                change_summary="degraded finish：判定阶段异常，selected=parent。",
                reason="gate/finish 异常降级：selected=parent",
                configuration={"primitive_id": "hold_parent", "degraded": True},
                seed=int(proposal["seed"]),
                history_ids=[item["id"] for item in history],
                model_call_ids=list(rnd.call_ids),
            )
        except Exception:
            log.exception("degraded finish failed")
            raise


def predict(sample, model_dir):
    """Single-sample, stateless, CPU-only forward. Cache is process-local."""
    vector = sample_vector(sample.inputs, _base_paths(model_dir))
    return predict_one(vector, model_dir)


def _base_paths(model_dir):
    """Feature paths for the artifact being predicted.

    A trained candidate ships ``model_spec.json`` with its own base paths.
    A frozen initial baseline has only ``checkpoint.npz``, so the schema must
    come from the checkpoint's own ``metadata.paths`` — otherwise streaming
    predict starts from an empty schema and every row fails with
    "feature schema changed".
    """
    key = str(model_dir)
    if key in _BASE_PATHS_CACHE:
        return _BASE_PATHS_CACHE[key]
    paths = None
    spec_path = Path(model_dir) / "model_spec.json"
    if spec_path.exists():
        try:
            meta = json.loads(spec_path.read_text(encoding="utf-8"))
            paths = meta.get("base_paths")
        except Exception:
            paths = None
    if not paths:
        paths = _checkpoint_paths(model_dir)
    if paths:
        _BASE_PATHS_CACHE[key] = paths
    return paths or []


def _checkpoint_paths(model_dir):
    """Read the feature schema declared inside the selected checkpoint."""
    artifact = os.environ.get("CONTEST_ARTIFACT_PATH", "")
    candidates = []
    if artifact and Path(artifact).is_file():
        candidates.append(Path(artifact))
    candidates.extend(sorted(Path(model_dir).glob("checkpoint*.npz")))
    for candidate in candidates:
        try:
            with np.load(candidate, allow_pickle=False) as arrays:
                meta = json.loads(str(arrays["metadata"]))
            paths = meta.get("paths")
            if isinstance(paths, list) and paths:
                return paths
        except Exception:
            continue
    return []


_BASE_PATHS_CACHE = {}
