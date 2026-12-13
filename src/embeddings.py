"""Семантические признаки на базе intfloat/multilingual-e5-small (22 признака)"""

from functools import lru_cache
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from src.utils import TRAIN_DAYS, eval_ndcg10, save_npz_atomic

MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
EMBED_DIM = 384
CHUNK_SIZE = 65_536
RIDGE_DIM = 2 * EMBED_DIM + 1
ALPHAS = np.array([300.0, 1000.0, 3000.0, 10000.0, 30000.0])

EMB_COLS = [
    "emb_cos", "emb_cos_pct_rank", "emb_cos_diff_mean", "emb_cos_diff_max",
    "emb_cos_diff_top2", "emb_title_vs_centroid", "emb_title_vs_centroid_pct_rank",
    "emb_title_vs_centroid_diff_mean", "log_price_vs_top5_emb", "pctr_x_emb_cos",
    "emb_minus_tfidf_cos",
]
LOCAL_COLS = [
    "emb_title_vs_top5_pctr_centroid", "emb_title_vs_top5_pctr_centroid_pct_rank",
    "emb_title_vs_top5_pctr_centroid_diff_mean", "emb_title_vs_top1_emb_title",
    "emb_cos_zscore_in_search",
]
NESTED_COLS = [
    "emb_title_vs_cat_centroid", "emb_title_vs_cat_centroid_diff_mean",
    "emb_ridge_gain_score", "emb_ridge_gain_pct_rank",
    "emb_ridge_gain_diff_mean", "emb_ridge_gain_diff_max",
]
ALL_SEMANTIC_COLS = [*EMB_COLS, *LOCAL_COLS, *NESTED_COLS]


def _factorize_text(train_meta, test_meta, col):
    joined = np.concatenate((train_meta[col].to_numpy(), test_meta[col].to_numpy()))
    ids, texts = pd.factorize(joined, sort=False)
    return ids.astype(np.int32), texts


def _load_e5(device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_safetensors=True).eval().to(device)
    assert model.config.hidden_size == EMBED_DIM
    print(f"E5 загружен на {device}: {MODEL_ID} @ {MODEL_REVISION[:8]}", flush=True)
    return tokenizer, model


def _encode_unique(texts, label, prefix, tokenizer, model, device, embed_dir):
    import torch

    path = Path(embed_dir) / f"{label}-384-fp16.npy"
    marker = Path(embed_dir) / f"{label}-progress.json"
    n = len(texts)
    batch_size = 512 if device == "cuda" else 128

    if path.exists() and marker.exists():
        matrix = np.lib.format.open_memmap(path, mode="r+")
        progress = json.loads(marker.read_text(encoding="utf-8"))
        if progress.get("encoded") == n:
            print(f"E5 {label}: {n:,} векторов из кэша", flush=True)
            return matrix
        start = progress["encoded"]
        batch_size = progress.get("batch", batch_size)
    else:
        matrix = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, EMBED_DIM))
        start = 0

    lengths = np.fromiter((len(t) for t in texts), dtype=np.int32, count=n)
    order = np.argsort(lengths, kind="stable")
    use_amp = device == "cuda"
    t0 = perf_counter()

    with torch.inference_mode():
        for pos in range(start, n, CHUNK_SIZE):
            end = min(pos + CHUNK_SIZE, n)
            chunk_ids = order[pos:end]
            offset = 0
            while offset < len(chunk_ids):
                ids = chunk_ids[offset : offset + batch_size]
                try:
                    batch = tokenizer(
                        [prefix + texts[i] for i in ids],
                        padding=True, truncation=True, max_length=32, return_tensors="pt",
                    ).to(device)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            hidden = model(**batch).last_hidden_state.float()
                    else:
                        hidden = model(**batch).last_hidden_state.float()
                    mask = batch["attention_mask"].unsqueeze(-1).float()
                    mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                    vectors = torch.nn.functional.normalize(mean, p=2, dim=1)
                    matrix[ids] = vectors.to(dtype=torch.float16, device="cpu").numpy()
                    offset += len(ids)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and batch_size > 64:
                        batch_size //= 2
                        if device == "cuda":
                            torch.cuda.empty_cache()
                        print(f"OOM: уменьшаем batch_size до {batch_size}", flush=True)
                    else:
                        raise
            matrix.flush()
            marker.write_text(json.dumps({"encoded": end, "batch": batch_size}), encoding="utf-8")
            print(f"E5 {label}: {end:,}/{n:,} ({(perf_counter() - t0) / 60:.1f} мин)", flush=True)
    return matrix


def _semantic_scores(query_ids, title_ids, queries, titles, query_empty, title_empty, group_ids):
    order = np.argsort(group_ids, kind="stable")
    grouped = group_ids[order]
    bounds = np.r_[0, np.flatnonzero(np.diff(grouped)) + 1, len(order)]
    cos = np.zeros(len(order), dtype=np.float32)
    centroid_cos = np.zeros_like(cos)
    first = 0
    while first < len(bounds) - 1:
        left = bounds[first]
        last = max(first + 1, np.searchsorted(bounds, left + 16_384, side="right") - 1)
        rows = order[left : bounds[last]]
        q_ids, t_ids = query_ids[rows], title_ids[rows]
        title_block = titles[t_ids].astype(np.float32)
        dot = np.einsum("ij,ij->i", queries[q_ids].astype(np.float32), title_block)
        dot[query_empty[q_ids] | title_empty[t_ids]] = 0
        cos[rows] = dot

        starts = bounds[first : last + 1] - left
        counts = np.diff(starts)
        centers = np.add.reduceat(title_block, starts[:-1], axis=0) / counts[:, None]
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-9)
        centroid_cos[rows] = np.einsum("ij,ij->i", title_block, np.repeat(centers, counts, axis=0))
        first = last
    return cos, centroid_cos


def _build_direct_e5(base, e5_dir):
    import torch

    train_meta, test_meta = base["train_meta"], base["test_meta"]
    base_train, base_test = base["base_train"], base["base_test"]
    fidx = {c: i for i, c in enumerate(base["feature_cols"])}
    train_size = len(train_meta)

    query_ids, query_texts = _factorize_text(train_meta, test_meta, "query")
    title_ids, title_texts = _factorize_text(train_meta, test_meta, "title")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = _load_e5(device)
    try:
        queries = _encode_unique(query_texts, "query", "query: ", tokenizer, model, device, e5_dir)
        titles = _encode_unique(title_texts, "title", "passage: ", tokenizer, model, device, e5_dir)
    finally:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    query_empty, title_empty = query_texts == "", title_texts == ""
    output = {}
    for split, meta, mat, offset in (("train", train_meta, base_train, 0), ("test", test_meta, base_test, train_size)):
        out = np.empty((len(meta), len(EMB_COLS)), dtype=np.float32)
        for day in sorted(meta["day"].unique()):
            rows = np.flatnonzero(meta["day"].to_numpy() == day)
            ids = rows + offset
            group = meta["search_id"].iloc[rows].reset_index(drop=True)
            cos, centroid = _semantic_scores(
                query_ids[ids], title_ids[ids], queries, titles,
                query_empty, title_empty, group.cat.codes.to_numpy(),
            )
            cos_s, cent_s = pd.Series(cos), pd.Series(centroid)
            cos_g = cos_s.groupby(group, sort=False, observed=True)
            cent_g = cent_s.groupby(group, sort=False, observed=True)
            rank = cos_g.rank(ascending=False, method="first")
            second = cos_s.where(rank.eq(2)).groupby(group, sort=False, observed=True).transform("max")
            second_gap = (cos_s - second).mask(cos_g.transform("size").eq(1), 0.0)
            log_price = mat[rows, fidx["log_price"]]
            top5_med = pd.Series(log_price).where(rank.le(5)).groupby(group, sort=False, observed=True).transform("median")
            lexical = mat[rows, fidx["translit_char_cos"]]
            out[rows] = np.column_stack([
                cos, cos_g.rank(ascending=False, pct=True), cos_s - cos_g.transform("mean"),
                cos_s - cos_g.transform("max"), second_gap,
                centroid, cent_g.rank(ascending=False, pct=True), cent_s - cent_g.transform("mean"),
                log_price - top5_med, meta["pctr"].iloc[rows].to_numpy() * cos, cos - lexical,
            ]).astype(np.float32)
        output[split] = out
    save_npz_atomic(Path(e5_dir) / "emb_features.npz", columns=np.array(EMB_COLS), revision=MODEL_REVISION, **output)
    return output["train"], output["test"]


def _build_local_e5(train_meta, test_meta, train_emb, test_emb, e5_dir, step9_dir):
    title_ids, _ = _factorize_text(train_meta, test_meta, "title")
    titles = np.lib.format.open_memmap(Path(e5_dir) / "title-384-fp16.npy", mode="r")
    train_size = len(train_meta)

    def _for_split(meta, semantic, offset):
        out = np.empty((len(meta), len(LOCAL_COLS)), dtype=np.float32)
        for day in sorted(meta["day"].unique()):
            rows = np.flatnonzero(meta["day"].to_numpy() == day)
            part = meta.iloc[rows]
            search = part["search_id"].reset_index(drop=True)
            cos_s = pd.Series(semantic[rows, 0])
            cos_g = cos_s.groupby(search, sort=False, observed=True)
            pctr_rank = part["pctr"].reset_index(drop=True).groupby(search, sort=False, observed=True).rank(
                ascending=False, method="first"
            )
            top5 = pctr_rank.le(5).to_numpy()
            top1 = cos_g.rank(ascending=False, method="first").eq(1).to_numpy()

            codes = search.cat.codes.to_numpy()
            order = np.argsort(codes, kind="stable")
            bounds = np.r_[0, np.flatnonzero(np.diff(codes[order])) + 1, len(order)]
            centroid_scores = np.empty(len(order), dtype=np.float32)
            leader_scores = np.empty_like(centroid_scores)
            row_tids = title_ids[rows + offset]
            first = 0
            while first < len(bounds) - 1:
                left = bounds[first]
                last = max(first + 1, np.searchsorted(bounds, left + 16_384, side="right") - 1)
                idx = order[left : bounds[last]]
                block = titles[row_tids[idx]].astype(np.float32)
                starts = bounds[first : last + 1] - left
                counts = np.diff(starts)
                sel = top5[idx]
                sums = np.add.reduceat(block * sel[:, None], starts[:-1], axis=0)
                centers = sums / np.add.reduceat(sel, starts[:-1])[:, None].astype(np.float32)
                centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-9)
                centroid_scores[idx] = np.einsum("ij,ij->i", block, np.repeat(centers, counts, axis=0))
                leaders = block[top1[idx]]
                leader_scores[idx] = np.einsum("ij,ij->i", block, np.repeat(leaders, counts, axis=0))
                first = last

            cent = pd.Series(centroid_scores)
            cent_g = cent.groupby(search, sort=False, observed=True)
            std = cos_g.transform("std")
            z = ((cos_s - cos_g.transform("mean")) / (std + 1e-4)).where(std.gt(0), 0.0)
            out[rows] = np.column_stack([
                centroid_scores, cent_g.rank(ascending=False, pct=True),
                cent - cent_g.transform("mean"), leader_scores, z,
            ]).astype(np.float32)
        return out

    train_local = _for_split(train_meta, train_emb, 0)
    test_local = _for_split(test_meta, test_emb, train_size)
    save_npz_atomic(Path(step9_dir) / "step9_extra_emb.npz", columns=np.array(LOCAL_COLS), train=train_local, test=test_local)
    return train_local, test_local


def _build_nested_e5(train_meta, test_meta, day_rows, e5_dir, step9_dir):
    train_size, test_size = len(train_meta), len(test_meta)
    query_ids, query_texts = _factorize_text(train_meta, test_meta, "query")
    title_ids, title_texts = _factorize_text(train_meta, test_meta, "title")
    query_empty, title_empty = query_texts == "", title_texts == ""
    queries = np.lib.format.open_memmap(Path(e5_dir) / "query-384-fp16.npy", mode="r")
    titles = np.lib.format.open_memmap(Path(e5_dir) / "title-384-fp16.npy", mode="r")

    category_levels = train_meta["category"].cat.remove_unused_categories().cat.categories
    cat_codes = category_levels.get_indexer(
        np.concatenate((train_meta["category"].to_numpy(), test_meta["category"].to_numpy()))
    )
    ridge_target = train_meta["target"].to_numpy()
    ridge_path = Path(step9_dir) / "ridge_stats.npz"

    def _ridge_inputs(rows):
        q_ids, t_ids = query_ids[rows], title_ids[rows]
        x = np.empty((len(rows), RIDGE_DIM), dtype=np.float64)
        x[:, :EMBED_DIM] = titles[t_ids]
        inter = x[:, EMBED_DIM:-1]
        np.multiply(queries[q_ids], x[:, :EMBED_DIM], out=inter)
        inter[query_empty[q_ids] | title_empty[t_ids]] = 0.0
        x[:, -1] = 1.0
        return x

    if not ridge_path.exists():
        grams, rhs, categories, counts = [], [], [], []
        with threadpool_limits(limits=8, user_api="blas"):
            for day in TRAIN_DAYS:
                rows = day_rows[day]
                gram = np.zeros((RIDGE_DIM, RIDGE_DIM), dtype=np.float64)
                cross = np.zeros(RIDGE_DIM, dtype=np.float64)
                cat_sums = np.zeros((len(category_levels), EMBED_DIM), dtype=np.float64)
                for start in range(0, len(rows), CHUNK_SIZE):
                    subset = rows[start : start + CHUNK_SIZE]
                    x = _ridge_inputs(subset)
                    gram += x.T @ x
                    cross += x.T @ ridge_target[subset].astype(np.float64)
                    np.add.at(cat_sums, cat_codes[subset], x[:, :EMBED_DIM])
                grams.append(gram)
                rhs.append(cross)
                categories.append(cat_sums)
                counts.append(np.bincount(cat_codes[rows], minlength=len(category_levels)))
        save_npz_atomic(ridge_path, A=grams, b=rhs, cat_sum=categories, cat_count=counts)

    with np.load(ridge_path) as saved:
        grams, rhs, cat_sums, cat_counts = (saved[k] for k in ("A", "b", "cat_sum", "cat_count"))

    active_mask = train_meta.groupby("search_id", sort=False, observed=True)["target"].transform("max").gt(0).to_numpy()
    active_by_day = {d: day_rows[d][active_mask[day_rows[d]]] for d in TRAIN_DAYS}
    queries_by_day = {d: train_meta["search_id"].iloc[rows].nunique() for d, rows in active_by_day.items()}

    @lru_cache(maxsize=None)
    def ridge_grid(days):
        pool_g = grams[list(days)].sum(axis=0)
        pool_r = rhs[list(days)].sum(axis=0)
        weights = []
        with threadpool_limits(limits=6, user_api="blas"):
            for alpha in ALPHAS:
                system = pool_g.copy()
                diag = np.arange(RIDGE_DIM - 1)
                system[diag, diag] += alpha
                weights.append(cho_solve(cho_factor(system, check_finite=False), pool_r, check_finite=False))
        return np.column_stack(weights)

    def ridge_predict(rows, weights):
        out = np.empty((len(rows), *weights.shape[1:]), dtype=np.float32)
        with threadpool_limits(limits=4, user_api="blas"):
            for start in range(0, len(rows), CHUNK_SIZE):
                sl = slice(start, min(start + CHUNK_SIZE, len(rows)))
                out[sl] = _ridge_inputs(rows[sl]) @ weights
        return out

    @lru_cache(maxsize=None)
    def ridge_grid_ndcg(fit_days, score_day):
        rows = active_by_day[score_day]
        pred = ridge_predict(rows, ridge_grid(fit_days))
        meta = train_meta.iloc[rows]
        return np.array([eval_ndcg10(meta, scores) for scores in pred.T])

    @lru_cache(maxsize=None)
    def fitted_ridge(days):
        scores = [ridge_grid_ndcg(tuple(o for o in days if o != d), d) for d in days]
        avg = np.average(scores, axis=0, weights=[queries_by_day[d] for d in days])
        return ridge_grid(days)[:, int(avg.argmax())]

    @lru_cache(maxsize=None)
    def cat_centers(days):
        center = cat_sums[list(days)].sum(axis=0) / cat_counts[list(days)].sum(axis=0)[:, None]
        center /= np.maximum(np.linalg.norm(center, axis=1, keepdims=True), 1e-9)
        return center.astype(np.float32)

    def nested_block(rows, search_id, fit_days):
        weights = fitted_ridge(fit_days)
        centers = cat_centers(fit_days)
        cat_scores = np.empty(len(rows), dtype=np.float32)
        for start in range(0, len(rows), CHUNK_SIZE):
            sl = slice(start, min(start + CHUNK_SIZE, len(rows)))
            subset = rows[sl]
            cat_scores[sl] = np.einsum("ij,ij->i", titles[title_ids[subset]].astype(np.float32), centers[cat_codes[subset]])
        cat_s = pd.Series(cat_scores, index=search_id.index)
        ridge_s = pd.Series(ridge_predict(rows, weights), index=search_id.index)
        cat_g = cat_s.groupby(search_id, sort=False, observed=True)
        ridge_g = ridge_s.groupby(search_id, sort=False, observed=True)
        return np.column_stack([
            cat_s, cat_s - cat_g.transform("mean"), ridge_s,
            ridge_g.rank(ascending=False, pct=True), ridge_s - ridge_g.transform("mean"),
            ridge_s - ridge_g.transform("max"),
        ]).astype(np.float32)

    nested_by_fold = {}
    for day in TRAIN_DAYS:
        path = Path(step9_dir) / f"semantic-fold-{day}.npz"
        if not path.exists():
            train_out = np.empty((train_size, len(NESTED_COLS)), dtype=np.float32)
            outer = tuple(d for d in TRAIN_DAYS if d != day)
            for d in TRAIN_DAYS:
                fit_days = outer if d == day else tuple(p for p in outer if p != d)
                rows = day_rows[d]
                train_out[rows] = nested_block(rows, train_meta["search_id"].iloc[rows], fit_days)
            test_rows = np.arange(train_size, train_size + test_size)
            test_out = nested_block(test_rows, test_meta["search_id"], outer)
            save_npz_atomic(path, columns=np.array(NESTED_COLS), train=train_out, test=test_out)
            nested_by_fold[day] = (train_out, test_out)
        else:
            with np.load(path) as saved:
                nested_by_fold[day] = (saved["train"], saved["test"])
    return nested_by_fold


def load_or_build_semantic_features(base, day_rows, e5_dir, step9_dir, use_cache=True):
    """Загружает готовые 22 признака E5 или вычисляет их с нуля (GPU/CPU)"""
    e5_dir, step9_dir = Path(e5_dir), Path(step9_dir)
    emb_path = e5_dir / "emb_features.npz"
    local_path = step9_dir / "step9_extra_emb.npz"

    if use_cache and emb_path.exists():
        with np.load(emb_path) as saved:
            assert saved["columns"].tolist() == EMB_COLS
            train_emb, test_emb = saved["train"], saved["test"]
    else:
        train_emb, test_emb = _build_direct_e5(base, e5_dir)

    if use_cache and local_path.exists():
        with np.load(local_path) as saved:
            assert saved["columns"].tolist() == LOCAL_COLS
            train_local, test_local = saved["train"], saved["test"]
    else:
        train_local, test_local = _build_local_e5(
            base["train_meta"], base["test_meta"], train_emb, test_emb, e5_dir, step9_dir
        )

    all_nested_exist = all((step9_dir / f"semantic-fold-{d}.npz").exists() for d in TRAIN_DAYS)
    if use_cache and all_nested_exist:
        nested_by_fold = {}
        for day in TRAIN_DAYS:
            with np.load(step9_dir / f"semantic-fold-{day}.npz") as saved:
                assert saved["columns"].tolist() == NESTED_COLS
                nested_by_fold[day] = (saved["train"], saved["test"])
    else:
        nested_by_fold = _build_nested_e5(base["train_meta"], base["test_meta"], day_rows, e5_dir, step9_dir)

    return {
        "train_emb": train_emb,
        "test_emb": test_emb,
        "train_local": train_local,
        "test_local": test_local,
        "nested_by_fold": nested_by_fold,
    }
