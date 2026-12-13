"""Обучение 5 моделей (5-fold GroupKFold), LODO-проверка, ансамбль и сборка сабмита"""

import argparse
from contextlib import contextmanager
from functools import lru_cache
import gc
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from xgboost import XGBRanker

from src.embeddings import ALL_SEMANTIC_COLS, EMB_COLS, LOCAL_COLS, NESTED_COLS, load_or_build_semantic_features
from src.features import load_or_build_base_features, make_fold_feature_builder
from src.utils import TRAIN_DAYS, default_cache_dirs, eval_ndcg10, find_data_dir, save_npz_atomic, zscore

MODEL_SPECS = [
    (0, "LGB Binary + init_score", 0.20),
    (1, "LGB Weighted Binary + init_score", 0.20),
    (2, "LGB XENDCG", 0.05),
    (3, "LGB LambdaRank", 0.20),
    (4, "XGB rank:ndcg", 0.35),
]
MODEL_NAMES = [name for _, name, _ in MODEL_SPECS]
FINAL_WEIGHTS = {name: weight for _, name, weight in MODEL_SPECS}
BINARY_MODELS = {"LGB Binary + init_score", "LGB Weighted Binary + init_score"}
RANK_MODELS = {"LGB XENDCG", "LGB LambdaRank", "XGB rank:ndcg"}

LGB_PARAMS = dict(
    learning_rate=0.03,
    num_leaves=31,
    max_depth=6,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_alpha=1.0,
    reg_lambda=20.0,
    cat_smooth=100.0,
    n_estimators=2500,
    random_state=42,
    n_jobs=-1,
    force_col_wise=True,
    verbosity=-1,
)

XGB_PARAMS = dict(
    objective="rank:ndcg",
    eval_metric="ndcg@10",
    ndcg_exp_gain=False,
    tree_method="hist",
    enable_categorical=True,
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=100,
    subsample=0.8,
    colsample_bytree=0.6,
    reg_alpha=1.0,
    reg_lambda=20.0,
    n_estimators=2000,
    early_stopping_rounds=70,
    n_jobs=-1,
    random_state=42,
)


def split_days(train_meta):
    splitter = GroupKFold(n_splits=5)
    return {
        int(train_meta.iloc[val[0]]["day"]): val
        for _, val in splitter.split(train_meta, groups=train_meta["day"])
    }


def active_rows_and_groups(train_meta, rows):
    frame = train_meta[["search_id", "target"]].iloc[rows]
    active = frame.groupby("search_id", sort=False, observed=True)["target"].transform("max").gt(0)
    searches = frame.loc[active, "search_id"].sort_values(kind="stable")
    groups = searches.groupby(searches, sort=False, observed=True).size().tolist()
    return searches.index.to_numpy(), groups


def _project_into(matrix, base_mat, feature_idx, emb_mat, local_mat, cols, rows, extra):
    emb_idx = {c: i for i, c in enumerate(EMB_COLS)}
    local_idx = {c: i for i, c in enumerate(LOCAL_COLS)}
    for i, col in enumerate(cols):
        if col in extra:
            src = extra[col]
        elif col in emb_idx:
            src = emb_mat[:, emb_idx[col]]
        elif col in local_idx:
            src = local_mat[:, local_idx[col]]
        else:
            src = base_mat[:, feature_idx[col]]
        matrix[:, i] = src[rows]
    return matrix


def _project(base_mat, feature_idx, emb_mat, local_mat, cols, rows, extra):
    count = len(range(*rows.indices(len(base_mat)))) if isinstance(rows, slice) else len(rows)
    matrix = np.empty((count, len(cols)), dtype=np.float32, order="F")
    return _project_into(matrix, base_mat, feature_idx, emb_mat, local_mat, cols, rows, extra)


@contextmanager
def _mapped_train(models_dir, base_mat, feature_idx, emb_mat, local_mat, cols, rows, extra):
    path = Path(models_dir) / f"fit-{os.getpid()}.dat"
    matrix = np.memmap(path, mode="w+", dtype=np.float32, shape=(len(rows), len(cols)), order="F")
    try:
        yield _project_into(matrix, base_mat, feature_idx, emb_mat, local_mat, cols, rows, extra)
    finally:
        matrix._mmap.close()
        path.unlink(missing_ok=True)


def _fit_single_model(name, x, val_x, test_x, cols, category_levels, fit_rows, val_rows,
                      target, train_init, test_init, rank_val_x=None, fit_active=None,
                      val_active=None, groups=None, eval_groups=None):
    cat_cols = ["category"]

    if name in BINARY_MODELS:
        fit_y = (target[fit_rows] > 0).astype(np.int8)
        val_y = (target[val_rows] > 0).astype(np.int8)
        fit_margin, val_margin = train_init[fit_rows], train_init[val_rows]
        weights = np.where(target[fit_rows] == 3, 2.5, 1.0).astype(np.float32) if "Weighted" in name else None
        model = lgb.LGBMClassifier(objective="binary", **LGB_PARAMS)
        model.fit(
            x, fit_y, sample_weight=weights, init_score=fit_margin,
            eval_X=val_x, eval_y=val_y, eval_init_score=[val_margin], eval_metric="binary_logloss",
            feature_name=cols, categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(70, verbose=False)],
        )
        val_score = model.booster_.predict(val_x, raw_score=True) + val_margin
        test_score = model.booster_.predict(test_x, raw_score=True) + test_init
        gain = model.booster_.feature_importance(importance_type="gain") if name == "LGB Binary + init_score" else np.empty(0)
        return val_score, test_score, model.best_iteration_, gain

    rank_y, rank_val_y = target[fit_active], target[val_active]
    if name in ("LGB XENDCG", "LGB LambdaRank"):
        objective = "rank_xendcg" if name == "LGB XENDCG" else "lambdarank"
        model = lgb.LGBMRanker(objective=objective, label_gain=[0, 1, 2, 3], **LGB_PARAMS)
        model.fit(
            x, rank_y, group=groups,
            eval_X=rank_val_x, eval_y=rank_val_y, eval_group=[eval_groups], eval_at=[10],
            feature_name=cols, categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(70, verbose=False)],
        )
        gain = model.booster_.feature_importance(importance_type="gain") if name == "LGB LambdaRank" else np.empty(0)
        return model.booster_.predict(val_x), model.booster_.predict(test_x), model.best_iteration_, gain

    def _xgb_frame(mat):
        frame = pd.DataFrame(mat, columns=cols, copy=False)
        frame["category"] = pd.Categorical(frame["category"], categories=category_levels)
        return frame

    model = XGBRanker(**XGB_PARAMS)
    model.fit(
        _xgb_frame(x), rank_y, group=groups,
        eval_set=[(_xgb_frame(rank_val_x), rank_val_y)], eval_group=[eval_groups], verbose=False,
    )
    return model.predict(_xgb_frame(val_x)), model.predict(_xgb_frame(test_x)), model.best_iteration + 1, np.empty(0)


def train_or_load_models(base, semantic, day_rows, models_dir, use_cache=True):
    """Обучает 5 моделей в 5-fold GroupKFold или загружает готовые контрольные точки"""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    train_meta, test_meta = base["train_meta"], base["test_meta"]
    train_size, test_size = len(train_meta), len(test_meta)
    selected_cols = [*base["feature_cols"], *ALL_SEMANTIC_COLS]
    assert len(selected_cols) == 141

    feature_idx = {c: i for i, c in enumerate(base["feature_cols"])}
    category_levels = train_meta["category"].cat.remove_unused_categories().cat.categories
    target = train_meta["target"].to_numpy()
    train_init = train_meta["logit_pctr"].to_numpy()
    test_init = test_meta["logit_pctr"].to_numpy()
    get_fold_features = make_fold_feature_builder(base, day_rows, models_dir)

    oof_preds = {name: np.empty(train_size, dtype=np.float64) for name in MODEL_NAMES}
    test_preds = {name: np.zeros(test_size, dtype=np.float64) for name in MODEL_NAMES}
    gain_by_model = {"LGB Binary + init_score": [], "LGB LambdaRank": []}

    for day in TRAIN_DAYS:
        rows = day_rows[day]
        todo = [
            (mid, name) for mid, name, _ in MODEL_SPECS
            if not (use_cache and (models_dir / f"day{day}-model{mid}.npz").exists())
        ]
        if todo:
            fit_rows = np.concatenate([day_rows[d] for d in TRAIN_DAYS if d != day])
            extra = get_fold_features(day, "train")
            test_extra = get_fold_features(day, "test")
            nested_tr, nested_te = semantic["nested_by_fold"][day]
            extra.update(zip(NESTED_COLS, nested_tr.T, strict=True))
            test_extra.update(zip(NESTED_COLS, nested_te.T, strict=True))
            val_x = _project(base["base_train"], feature_idx, semantic["train_emb"], semantic["train_local"], selected_cols, rows, extra)
            test_x = _project(base["base_test"], feature_idx, semantic["test_emb"], semantic["test_local"], selected_cols, slice(None), test_extra)

            bin_todo = [(mid, name) for mid, name in todo if name in BINARY_MODELS]
            if bin_todo:
                with _mapped_train(models_dir, base["base_train"], feature_idx, semantic["train_emb"], semantic["train_local"], selected_cols, fit_rows, extra) as x:
                    for mid, name in bin_todo:
                        t0 = perf_counter()
                        print(f"Обучение | фолд {day} | {name}", flush=True)
                        val_s, test_s, best, gain = _fit_single_model(
                            name, x, val_x, test_x, selected_cols, category_levels,
                            fit_rows, rows, target, train_init, test_init,
                        )
                        test_z = zscore(test_s, test_meta["search_id"]).astype(np.float32)
                        save_npz_atomic(
                            models_dir / f"day{day}-model{mid}.npz",
                            val=val_s, test_z=test_z, best=best, gain=gain, seconds=perf_counter() - t0,
                        )

            rank_todo = [(mid, name) for mid, name in todo if name in RANK_MODELS]
            if rank_todo:
                fit_active, groups = active_rows_and_groups(train_meta, fit_rows)
                val_active, eval_groups = active_rows_and_groups(train_meta, rows)
                rank_val_x = _project(base["base_train"], feature_idx, semantic["train_emb"], semantic["train_local"], selected_cols, val_active, extra)
                with _mapped_train(models_dir, base["base_train"], feature_idx, semantic["train_emb"], semantic["train_local"], selected_cols, fit_active, extra) as x:
                    for mid, name in rank_todo:
                        t0 = perf_counter()
                        print(f"Обучение | фолд {day} | {name}", flush=True)
                        val_s, test_s, best, gain = _fit_single_model(
                            name, x, val_x, test_x, selected_cols, category_levels,
                            fit_rows, rows, target, train_init, test_init,
                            rank_val_x=rank_val_x, fit_active=fit_active, val_active=val_active,
                            groups=groups, eval_groups=eval_groups,
                        )
                        test_z = zscore(test_s, test_meta["search_id"]).astype(np.float32)
                        save_npz_atomic(
                            models_dir / f"day{day}-model{mid}.npz",
                            val=val_s, test_z=test_z, best=best, gain=gain, seconds=perf_counter() - t0,
                        )
            del val_x, test_x
            gc.collect()

        for mid, name, _ in MODEL_SPECS:
            with np.load(models_dir / f"day{day}-model{mid}.npz") as saved:
                oof_preds[name][rows] = saved["val"]
                test_preds[name] += saved["test_z"].astype(np.float64) / 5.0
                if name in gain_by_model:
                    gain_by_model[name].append(saved["gain"])

    return oof_preds, test_preds, gain_by_model, selected_cols


def run_lodo_check(train_meta, normalized_oof, day_rows):
    """Честная Leave-One-Day-Out проверка подбора весов ансамбля (шаг 5%, max 35%)"""
    active_mask = train_meta.groupby("search_id", observed=True)["target"].transform("max").gt(0).to_numpy()
    cand = train_meta.loc[active_mask, ["search_id", "item_id", "day", "target"]].sort_values(["search_id", "item_id"])
    preds_mat = np.stack([normalized_oof[name][cand.index] for name in MODEL_NAMES])
    groups = cand["search_id"].cat.codes.to_numpy()
    days = cand["day"].to_numpy()
    tgt = cand["target"].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    sizes = np.diff(np.r_[starts, len(groups)])
    q_per_day = np.bincount(days[starts], minlength=5)

    batches = []
    for size in np.unique(sizes):
        first = starts[sizes == size]
        idx = first[:, None] + np.arange(size)
        labels = tgt[idx]
        k = min(10, size)
        discount = 1.0 / np.log2(np.arange(k) + 2)
        ideal = (np.sort(labels, axis=1)[:, -k:][:, ::-1] * discount).sum(axis=1)
        batches.append((idx, labels, discount, ideal, days[first]))

    @lru_cache(maxsize=None)
    def score_weights(w_tuple):
        comb = sum(w / 20.0 * p for w, p in zip(w_tuple, preds_mat) if w)
        totals = np.zeros(5)
        for idx, labels, discount, ideal, dy in batches:
            order = np.argsort(-comb[idx], axis=1, kind="stable")[:, : len(discount)]
            dcg = (np.take_along_axis(labels, order, axis=1) * discount).sum(axis=1)
            totals += np.bincount(dy, weights=dcg / ideal, minlength=5)
        return totals / q_per_day

    def fit_for(day_list):
        di = np.asarray(day_list)
        current = (4, 4, 4, 4, 4)
        while True:
            neighbors = [current]
            for i, wi in enumerate(current):
                if wi == 0:
                    continue
                for j, wj in enumerate(current):
                    if i != j and wj < 7:
                        moved = list(current)
                        moved[i] -= 1
                        moved[j] += 1
                        neighbors.append(tuple(moved))
            best = max(neighbors, key=lambda w: float(np.average(score_weights(w)[di], weights=q_per_day[di])))
            if best == current:
                return {name: w / 20.0 for name, w in zip(MODEL_NAMES, current)}
            current = best

    lodo_oof = np.empty(len(train_meta), dtype=np.float64)
    for day in TRAIN_DAYS:
        w_fold = fit_for([d for d in TRAIN_DAYS if d != day])
        rows = day_rows[day]
        lodo_oof[rows] = sum(w * normalized_oof[name][rows] for name, w in w_fold.items())
    return lodo_oof


def build_and_pack_submission(test_meta, test_preds, data_dir, output_dir):
    """Формирует submission_final.csv и упаковывает submission_final_top10.txt"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    test_norm = {name: zscore(test_preds[name], test_meta["search_id"]) for name in MODEL_NAMES}
    final_score = sum(w * test_norm[name] for name, w in FINAL_WEIGHTS.items())

    order = np.argsort(test_meta["row_number"].to_numpy())
    keys = ["search_id", "item_id"]
    submission = test_meta[keys].iloc[order].assign(score=final_score[order]).reset_index(drop=True)
    assert len(submission) == len(test_meta)
    assert np.isfinite(submission["score"]).all()
    assert not submission.duplicated(keys).any()

    csv_path = output_dir / "submission_final.csv"
    packed_path = output_dir / "submission_final_top10.txt"
    submission.to_csv(csv_path, index=False)

    pack_script = Path(data_dir) / "pack_submission.py"
    if pack_script.is_file():
        packed_path.unlink(missing_ok=True)
        subprocess.run(
            [sys.executable, str(pack_script), str(csv_path),
             "--candidates", str(Path(data_dir) / "test.csv.gz"), "--output", str(packed_path)],
            check=True, capture_output=True, text=True,
        )
    return submission, csv_path, packed_path


def main():
    parser = argparse.ArgumentParser(description="Обучение 5-fold ансамбля и генерация сабмита Авито")
    parser.add_argument("--data-dir", type=str, default=None, help="Папка с train.csv.gz, test.csv.gz и pack_submission.py")
    parser.add_argument("--cache-dir", type=str, default=None, help="Папка для кэша признаков и моделей")
    parser.add_argument("--output-dir", type=str, default=None, help="Куда сохранить submission_final.csv и top10 txt")
    parser.add_argument("--no-cache", action="store_true", help="Пересчитать все признаки и обучить модели с нуля")
    args = parser.parse_args()

    data_dir = find_data_dir(args.data_dir)
    output_dir = Path(args.output_dir) if args.output_dir else data_dir
    base_dir, e5_dir, step9_dir, models_dir = default_cache_dirs(args.cache_dir)
    use_cache = not args.no_cache

    print(f"Папка данных: {data_dir} | Режим кэша: {use_cache}", flush=True)
    base = load_or_build_base_features(data_dir, base_dir, use_cache=use_cache)
    day_rows = split_days(base["train_meta"])
    semantic = load_or_build_semantic_features(base, day_rows, e5_dir, step9_dir, use_cache=use_cache)
    oof_preds, test_preds, _, _ = train_or_load_models(base, semantic, day_rows, models_dir, use_cache=use_cache)

    train_meta = base["train_meta"]
    normalized = {name: zscore(oof_preds[name], train_meta["search_id"]) for name in MODEL_NAMES}
    final_oof = sum(w * normalized[name] for name, w in FINAL_WEIGHTS.items())
    lodo_oof = run_lodo_check(train_meta, normalized, day_rows)

    active_mask = train_meta.groupby("search_id", observed=True)["target"].transform("max").gt(0).to_numpy()
    q_weights = np.array([train_meta.loc[day_rows[d][active_mask[day_rows[d]]], "search_id"].nunique() for d in TRAIN_DAYS])
    final_by_day = [eval_ndcg10(train_meta.iloc[day_rows[d]], final_oof[day_rows[d]]) for d in TRAIN_DAYS]
    lodo_by_day = [eval_ndcg10(train_meta.iloc[day_rows[d]], lodo_oof[day_rows[d]]) for d in TRAIN_DAYS]

    print(f"5-day OOF NDCG@10 (общие веса): {np.average(final_by_day, weights=q_weights):.8f}")
    print(f"5-day OOF NDCG@10 (LODO):       {np.average(lodo_by_day, weights=q_weights):.8f}")
    print(f"День 4 NDCG@10:                 {final_by_day[4]:.8f}")

    submission, csv_path, packed_path = build_and_pack_submission(base["test_meta"], test_preds, data_dir, output_dir)
    print(f"Готово: {csv_path} ({len(submission):,} строк)")
    if packed_path.exists():
        print(f"Упакованный сабмит: {packed_path} ({packed_path.stat().st_size:,} байт)")


if __name__ == "__main__":
    main()
