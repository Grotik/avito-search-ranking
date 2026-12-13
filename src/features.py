"""Генерация 119 базовых табличных, доменных и классических текстовых признаков"""

from collections import Counter
from functools import lru_cache
import gc
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, load_npz, save_npz, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import OneHotEncoder, normalize

from src.utils import TRAIN_DAYS, logit, read_data, save_npz_atomic

WORD_RE = re.compile(r"[a-zа-яё0-9]+")
NUMBER_RE = re.compile(r"\d+")
CYRILLIC = str.maketrans(
    dict(
        zip(
            "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
            [
                "a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "i", "k", "l",
                "m", "n", "o", "p", "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh",
                "shch", "", "i", "", "e", "iu", "ia",
            ],
            strict=True,
        )
    )
)
LATIN_FIXES = {"ph": "f", "ck": "k", "w": "v", "y": "i"}
LATIN_RE = re.compile(r"[a-z0-9]+")
MODEL_RE = re.compile(r"[a-z]+[0-9]+|[0-9]+[a-z]+")
FIX_RE = re.compile(r"ph|ck|w|y")
IPHONE_RE = re.compile(r"\b(?:aifon|ifone)(?=\b|\d)")

AVITO_PATTERNS = [
    re.compile(r"запчаст|з/част|не рабоч|нерабоч|сломан|под ремонт|дефект|битый|разбит|нюанс|донор"),
    re.compile(r"аренд|прокат|обмен|скупк|выкуп|услуг"),
    re.compile(r"\bс\s+"),
    re.compile(r"\bбез\s+"),
    re.compile(r"новый|новая|новое|новые|идеал|отличн|оригинал"),
]

LEXICAL_COLS = [
    "q_len_chars", "t_len_chars", "q_len_words", "t_len_words", "len_words_ratio",
    "exact_q_in_t", "word_overlap_cnt", "word_cov_q", "word_cov_t", "word_jaccard",
    "prefix4_cov_q", "first_title_word_in_q", "first_q_word_in_t",
    "q_num_cnt", "t_num_cnt", "num_overlap_cnt", "num_cov_q", "num_conflict", "bm25_score",
    "max_shared_idf", "sum_shared_idf", "missing_q_idf", "idf_cov_q",
    "title_is_defect", "title_is_service_rent", "title_no_vs_with_conflict", "title_has_good_cond",
]
TEXT_FLAGS = [
    "title_has_hidden", "exact_q_in_t", "first_title_word_in_q", "first_q_word_in_t", "num_conflict",
    "title_is_defect", "title_is_service_rent", "title_no_vs_with_conflict", "title_has_good_cond",
    "model_code_conflict",
]
CONTEXT_SCORES = ["tfidf_word_cos", "tfidf_char_cos", "bm25_score", "word_cov_q", "title_vs_centroid_cos"]
TEXT_FEATURE_COUNT = len(LEXICAL_COLS) + 4 + 3 * len(CONTEXT_SCORES) + 2 + 4 + 7

MARKET_COL = "log_price_vs_market"
LR_COLS = ("title_lr_score", "title_lr_pct_rank", "title_lr_diff_mean", "title_lr_diff_max")
PENDING_FOLD_COLS = {MARKET_COL, *LR_COLS}


def to_translit(text):
    text = text.lower().translate(CYRILLIC)
    text = FIX_RE.sub(lambda match: LATIN_FIXES[match[0]], text)
    return IPHONE_RE.sub("ifon", text)


def translit_terms(text):
    prefixes = [word[:4] for word in set(LATIN_RE.findall(text))]
    return prefixes, set(MODEL_RE.findall(text))


def translit_match(query, title):
    q_prefixes, q_codes = query
    t_prefixes, t_codes = title
    coverage = sum(prefix in t_prefixes for prefix in q_prefixes) / max(len(q_prefixes), 1)
    return coverage, len(q_codes & t_codes), bool(t_codes and q_codes - t_codes)


def fit_market_prices(train_df):
    prices = train_df[["category", "location_id"]].assign(
        log_price=np.log1p(train_df["price"].clip(lower=0))
    )
    by_pair = prices.groupby(["category", "location_id"], observed=True)["log_price"].median()
    by_category = prices.groupby("category", observed=True)["log_price"].median()
    return by_pair, by_category


def market_feature(df, market_prices):
    by_pair, by_category = market_prices
    pairs = pd.MultiIndex.from_frame(df[["category", "location_id"]])
    market = by_pair.reindex(pairs).to_numpy(dtype=np.float32)
    fallback = df["category"].map(by_category).to_numpy(dtype=np.float32)
    log_price = np.log1p(df["price"].clip(lower=0).to_numpy(dtype=np.float32))
    return log_price - np.where(np.isnan(market), fallback, market)


def add_item_day_features(df):
    df = df.copy(deep=False)
    item_day = df.groupby(["day", "item_id"], sort=False, observed=True)["pctr"]
    counts = item_day.transform("size").astype(np.float32)
    df["item_day_impressions"] = np.log1p(counts)
    df["item_day_mean_pctr"] = item_day.transform("mean")
    df["pctr_vs_item_day_mean"] = logit(df["pctr"]) - logit(df["item_day_mean_pctr"])
    by_search = df.groupby("search_id", sort=False, observed=True)["item_day_mean_pctr"]
    df["item_day_mean_pctr_rank"] = by_search.rank(ascending=False, pct=True).astype(np.float32)
    return df


def add_domain_features(df):
    prices = df["price"]
    df["is_fresh_6h"] = df["item_age_days"].le(0.25).astype(np.int8)
    df["price_mod1000_zero"] = (prices.gt(0) & prices.mod(1000).eq(0)).astype(np.int8)
    df["price_mod100_zero"] = (prices.gt(0) & prices.mod(100).eq(0)).astype(np.int8)
    df["price_is_weird"] = (prices.gt(10) & prices.mod(10).ne(0)).astype(np.int8)
    for name in ("title", "price"):
        counts = df.groupby(["search_id", name], sort=False, observed=True)["pctr"].transform("size")
        df[f"log_{name}_cnt_in_search"] = np.log1p(counts.astype(np.float32))
    return df


def add_tabular_features(df):
    df = df.copy(deep=False)
    search = df.groupby("search_id", sort=False, observed=True)

    df["logit_pctr"] = logit(df["pctr"]).astype(np.float32)
    logits = search["logit_pctr"]
    df["search_size"] = logits.transform("size").astype(np.float32)
    df["pctr_pct_rank"] = search["pctr"].rank(ascending=False, pct=True).astype(np.float32)
    df["logit_pctr_diff_mean"] = df["logit_pctr"] - logits.transform("mean")
    df["logit_pctr_diff_max"] = df["logit_pctr"] - logits.transform("max")
    second = df["logit_pctr"].where(logits.rank(ascending=False, method="first").eq(2))
    second = second.groupby(df["search_id"], sort=False, observed=True).transform("max")
    df["logit_pctr_diff_top2"] = (df["logit_pctr"] - second).mask(df["search_size"].eq(1), 0)

    df["log_price"] = np.log1p(df["price"].clip(lower=0)).astype(np.float32)
    df["price_is_zero"] = df["price"].eq(0).astype(np.int8)
    df["log_item_age"] = np.log1p(df["item_age_days"].clip(lower=0)).astype(np.float32)
    df["is_fresh_1d"] = df["item_age_days"].le(1).astype(np.int8)
    for name in ("log_price", "log_item_age"):
        df[f"{name}_pct_rank"] = search[name].rank(pct=True).astype(np.float32)
        df[f"{name}_diff_median"] = df[name] - search[name].transform("median")
    df["abs_log_price_diff_median"] = df["log_price_diff_median"].abs()
    df[MARKET_COL] = np.float32(0)

    views = df["user_item_views_7d"]
    df["has_viewed_item"] = views.gt(0).astype(np.int8)
    df["item_view_share"] = (views / (df["user_views_7d"] + 1)).astype(np.float32)
    df["user_item_views_diff_mean"] = (views - search["user_item_views_7d"].transform("mean")).astype(np.float32)
    df["search_has_viewed_item"] = search["has_viewed_item"].transform("max")
    hours_diff = df["user_item_hours_since_view"] - search["user_item_hours_since_view"].transform("min")
    df["hours_minus_min_in_search"] = hours_diff.astype(np.float32)
    df["abs_price_vs_user_median"] = df["price_vs_user_logcat_median_7d"].abs().astype(np.float32)
    df["price_vs_user_median_pct_rank"] = search["abs_price_vs_user_median"].rank(pct=True).astype(np.float32)
    return df


def add_history_features(df):
    df = df.copy(deep=False)
    search = df.groupby("search_id", sort=False, observed=True)
    df["logcat_hours_minus_min"] = df["user_logcat_hours_since_view"] - search["user_logcat_hours_since_view"].transform("min")
    df["logcat_share_diff_mean"] = df["user_logcat_view_share_7d"] - search["user_logcat_view_share_7d"].transform("mean")
    df["log_user_views_7d"] = np.log1p(df["user_views_7d"])
    return df


def add_search_price_features(df):
    search = df.groupby("search_id", sort=False, observed=True)
    for score, suffix in [("pctr", "pctr"), ("tfidf_char_cos", "text")]:
        top5 = search[score].rank(ascending=False, method="first").le(5)
        top_prices = df["log_price"].where(top5)
        median = top_prices.groupby(df["search_id"], sort=False, observed=True).transform("median")
        df[f"log_price_vs_top5_{suffix}"] = df["log_price"] - median
    df["abs_price_vs_top5_pctr"] = df["log_price_vs_top5_pctr"].abs()
    df["price_is_suspiciously_cheap"] = df["log_price_vs_top5_pctr"].lt(-0.9).astype(np.int8)
    df["pctr_std_in_search"] = search["pctr"].transform("std").fillna(0)
    df["text_sim_max_in_search"] = search["tfidf_char_cos"].transform("max")
    return df


def fit_tfidf(vectorizer, corpus):
    analyze = vectorizer.build_analyzer()
    term_freq, doc_freq = Counter(), Counter()
    for text in corpus:
        counts = Counter(analyze(text))
        term_freq.update(counts)
        doc_freq.update(counts.keys())

    terms = sorted(term for term, count in doc_freq.items() if count >= vectorizer.min_df)
    counts = np.array([term_freq[term] for term in terms], dtype=np.float32)
    keep = np.sort(np.argsort(-counts)[: vectorizer.max_features])
    terms = [terms[i] for i in keep]
    vectorizer.vocabulary_ = {term: i for i, term in enumerate(terms)}
    vectorizer.vocabulary = vectorizer.vocabulary_
    frequency = np.array([doc_freq[term] + 1 for term in terms], dtype=np.float32)
    vectorizer.idf_ = np.log(np.float32(len(corpus) + 1) / frequency) + 1
    return vectorizer


def fit_text_models(train_df):
    title_counts = train_df["title"].value_counts(sort=False)
    corpus = pd.unique(np.r_[train_df["query"].unique(), title_counts.index.to_numpy()])
    avg_title_len = sum(len(WORD_RE.findall(title.lower())) * count for title, count in title_counts.items()) / len(train_df)

    word_vec = fit_tfidf(
        TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_features=120_000, sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zа-яё0-9]{2,}\b", dtype=np.float32,
        ),
        corpus,
    )
    char_vec = fit_tfidf(
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=150_000,
            sublinear_tf=True, dtype=np.float32,
        ),
        corpus,
    )
    idf = {term: float(word_vec.idf_[i]) for term, i in word_vec.vocabulary_.items() if " " not in term}

    translit_corpus = pd.unique(np.array([to_translit(t) for t in corpus], dtype=object))
    char_translit_vec = fit_tfidf(
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=120_000,
            sublinear_tf=True, dtype=np.float32,
        ),
        translit_corpus,
    )
    return word_vec, char_vec, char_translit_vec, idf, avg_title_len


def tokenize(text):
    chars = len(text)
    text = text.lower()
    words = WORD_RE.findall(text)
    numbers = NUMBER_RE.findall(text)
    flags = [bool(pattern.search(text)) for pattern in AVITO_PATTERNS]
    return text, chars, words, Counter(words), {word[:4] for word in words}, set(numbers), len(numbers), flags


def lexical_scores(query, title, idf, avg_title_len):
    q, q_chars, q_words, q_tf, _, q_nums, q_num_count, q_flags = query
    t, t_chars, t_words, t_tf, t_prefixes, t_nums, t_num_count, t_flags = title
    shared = q_tf.keys() & t_tf.keys()
    overlap = len(shared)
    numbers = len(q_nums & t_nums)
    prefix_overlap = sum(word[:4] in t_prefixes for word in q_tf)
    norm = 1.5 * (0.25 + 0.75 * len(t_words) / avg_title_len)
    bm25 = sum(idf.get(word, 0) * t_tf[word] * 2.5 / (t_tf[word] + norm) for word in shared)
    shared_idfs = [idf.get(word, 0) for word in shared]
    idf_sum = sum(shared_idfs)
    idf_missing = sum(idf.get(word, 0) for word in q_tf.keys() - t_tf.keys())
    return (
        q_chars, t_chars, len(q_words), len(t_words), len(t_words) / (len(q_words) + 1),
        bool(q) and q in t, overlap, overlap / max(len(q_tf), 1), overlap / max(len(t_tf), 1),
        overlap / max(len(q_tf) + len(t_tf) - overlap, 1),
        prefix_overlap / max(len(q_tf), 1),
        bool(t_words) and t_words[0] in q_tf, bool(q_words) and q_words[0] in t_tf,
        q_num_count, t_num_count, numbers, numbers / max(len(q_nums), 1),
        bool(t_nums and q_nums - t_nums), bm25,
        max(shared_idfs, default=0), idf_sum, idf_missing, idf_sum / (idf_sum + idf_missing + 1e-6),
        t_flags[0] and not q_flags[0], t_flags[1] and not q_flags[1],
        q_flags[2] and t_flags[3], t_flags[4],
    )


def centroid_cosine(title_vectors, search_ids):
    count = len(search_ids)
    if not title_vectors.nnz:
        return np.zeros(count, dtype=np.float32)
    groups, searches = pd.factorize(search_ids, sort=False)
    membership = csr_matrix(
        (np.ones(count, dtype=np.float32), (groups, np.arange(count))),
        shape=(len(searches), count),
    )
    centroids = normalize(membership @ title_vectors, copy=False)
    rows = np.repeat(np.arange(count), np.diff(title_vectors.indptr))
    weights = np.asarray(centroids[groups[rows], title_vectors.indices]).ravel()
    return np.bincount(rows, weights=weights * title_vectors.data, minlength=count).astype(np.float32)


def add_text_features(df, text_models):
    word_vec, char_vec, char_translit_vec, idf, avg_title_len = text_models
    if not df["search_id"].is_monotonic_increasing:
        df = df.sort_values("search_id", kind="stable")

    query_ids, queries = pd.factorize(df["query"], sort=False)
    query_terms = [tokenize(q) for q in queries]
    word_queries = word_vec.transform(queries)
    char_queries = char_vec.transform(queries)
    translit_queries = [to_translit(q) for q in queries]
    translit_q_terms = [translit_terms(q) for q in translit_queries]
    translit_q_mat = char_translit_vec.transform(translit_queries)
    buffer = np.empty((len(df), TEXT_FEATURE_COUNT), dtype=np.float32, order="F")

    ids = df["search_id"].to_numpy()
    start = 0
    block_cols = None
    while start < len(df):
        stop = min(start + 50_000, len(df))
        while stop < len(df) and ids[stop] == ids[stop - 1]:
            stop += 1
        part = df.iloc[start:stop]
        q_ids = query_ids[start:stop]
        title_ids, titles = pd.factorize(part["title"], sort=False)
        title_terms = [tokenize(t) for t in titles]
        lexical = [lexical_scores(query_terms[q], title_terms[t], idf, avg_title_len) for q, t in zip(q_ids, title_ids)]
        block = pd.DataFrame(np.asarray(lexical, dtype=np.float32), index=part.index, columns=LEXICAL_COLS)
        block["title_has_hidden"] = part["title"].str.contains("[скрыто]", regex=False).astype(np.int8)

        title_word = word_vec.transform(titles)[title_ids]
        block["tfidf_word_cos"] = np.asarray(word_queries[q_ids].multiply(title_word).sum(axis=1)).ravel()
        block["title_vs_centroid_cos"] = centroid_cosine(title_word, part["search_id"])
        del title_word

        title_char = char_vec.transform(titles)[title_ids]
        block["tfidf_char_cos"] = np.asarray(char_queries[q_ids].multiply(title_char).sum(axis=1)).ravel()
        del title_char

        translit_titles = [to_translit(t) for t in titles]
        translit_t_terms = [translit_terms(t) for t in translit_titles]
        translit_title_mat = char_translit_vec.transform(translit_titles)[title_ids]
        block["translit_char_cos"] = np.asarray(translit_q_mat[q_ids].multiply(translit_title_mat).sum(axis=1)).ravel()
        del translit_title_mat
        matches = [translit_match(translit_q_terms[q], translit_t_terms[t]) for q, t in zip(q_ids, title_ids)]
        block[["translit_word_cov_q", "model_code_overlap", "model_code_conflict"]] = np.asarray(matches, dtype=np.float32)

        grouped = block.groupby(part["search_id"], sort=False, observed=True)
        for name in CONTEXT_SCORES:
            group = grouped[name]
            block[f"{name}_pct_rank"] = group.rank(ascending=False, pct=True).astype(np.float32)
            block[f"{name}_diff_mean"] = block[name] - group.transform("mean")
            block[f"{name}_diff_max"] = block[name] - group.transform("max")
        for name, ascending in [("idf_cov_q", False), ("missing_q_idf", True), ("translit_char_cos", False)]:
            group = grouped[name]
            block[f"{name}_pct_rank"] = group.rank(ascending=ascending, pct=True).astype(np.float32)
            block[f"{name}_diff_mean"] = block[name] - group.transform("mean")
        block["pctr_x_tfidf_char"] = part["pctr"] * block["tfidf_char_cos"]
        block["pctr_x_bm25"] = part["pctr"] * block["bm25_score"]
        block["pctr_x_translit_cos"] = part["pctr"] * block["translit_char_cos"]
        block_cols = block.columns
        buffer[start:stop] = block.to_numpy(dtype=np.float32)
        start = stop

    features = pd.DataFrame(buffer, index=df.index, columns=block_cols, copy=False)
    features[TEXT_FLAGS] = features[TEXT_FLAGS].astype(np.int8)
    return pd.concat([df, features], axis=1)


def title_matrix(df, word_vec, encoder):
    codes, titles = pd.factorize(df["title"], sort=False)
    tfidf = word_vec.transform(titles)[codes]
    categories = encoder.transform(df[["category"]])
    return hstack([tfidf, categories], format="csr", dtype=np.float32)


def _prepare_split(raw, label, text_models, encoder, cache_dir):
    meta_parts = []
    offset = 0
    excluded = {"search_id", "item_id", "day", "location_id", "query", "title", "target"}
    columns = None
    matrix = None
    for day in sorted(raw["day"].unique()):
        daily = raw.loc[raw["day"].eq(day)]
        df = add_domain_features(add_item_day_features(daily))
        df["title_lr_score"] = np.float32(0)
        df = add_history_features(add_tabular_features(df))
        df = add_search_price_features(add_text_features(df, text_models))
        for name in LR_COLS[1:]:
            df[name] = np.float32(0)

        names = [name for name in df.columns if name not in excluded]
        if offset == 0:
            columns = names
            matrix = np.memmap(
                cache_dir / f"{label}.dat", mode="w+", dtype=np.float32,
                shape=(len(raw), len(columns)), order="F",
            )
        assert columns == names
        end = offset + len(df)
        for col, name in enumerate(columns):
            matrix[offset:end, col] = df[name].to_numpy(dtype=np.float32)

        meta_cols = ["day", "search_id", "item_id", "category", "location_id",
                     "price", "pctr", "query", "title", "logit_pctr"]
        if "target" in df:
            meta_cols.append("target")
        meta_parts.append(df[meta_cols].assign(row_number=df.index.to_numpy()))
        sparse = title_matrix(df, text_models[0], encoder)
        save_npz(cache_dir / f"{label}-title-{day}.npz", sparse, compressed=False)
        offset = end
        del df, daily, sparse
        gc.collect()
        print(f"Базовые фичи | {label} | день {day}: {end:,} / {len(raw):,}", flush=True)

    matrix.flush()
    del matrix
    meta = pd.concat(meta_parts, ignore_index=True)
    meta["search_id"] = meta["search_id"].astype("category")
    meta.to_pickle(cache_dir / f"{label}-meta.pkl")
    return columns, len(meta)


def load_or_build_base_features(data_dir, cache_dir, use_cache=True):
    """Загружает готовые 119 базовых признаков из кэша или считает их с нуля"""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ready_path = cache_dir / "features.json"

    if not (use_cache and ready_path.exists()):
        train_path = Path(data_dir) / "train.csv.gz"
        test_path = Path(data_dir) / "test.csv.gz"
        train_raw = read_data(train_path, train_path=train_path)
        text_models = fit_text_models(train_raw)
        encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32).fit(train_raw[["category"]])
        feature_cols, train_size = _prepare_split(train_raw, "train", text_models, encoder, cache_dir)
        del train_raw
        gc.collect()

        test_raw = read_data(test_path, train_path=train_path)
        test_cols, test_size = _prepare_split(test_raw, "test", text_models, encoder, cache_dir)
        assert feature_cols == test_cols
        del test_raw, text_models, encoder
        ready_path.write_text(json.dumps([feature_cols, train_size, test_size]), encoding="utf-8")
        gc.collect()

    feature_cols, train_size, test_size = json.loads(ready_path.read_text(encoding="utf-8"))
    assert len(feature_cols) == 119
    train_meta = pd.read_pickle(cache_dir / "train-meta.pkl")
    test_meta = pd.read_pickle(cache_dir / "test-meta.pkl")
    base_train = np.memmap(
        cache_dir / "train.dat", mode="r", dtype=np.float32,
        shape=(train_size, len(feature_cols)), order="F",
    )
    base_test = np.memmap(
        cache_dir / "test.dat", mode="r", dtype=np.float32,
        shape=(test_size, len(feature_cols)), order="F",
    )
    day_matrices = {day: load_npz(cache_dir / f"train-title-{day}.npz") for day in TRAIN_DAYS}
    test_title_matrix = vstack(
        [load_npz(cache_dir / f"test-title-{day}.npz") for day in sorted(test_meta["day"].unique())],
        format="csr",
    )
    return {
        "feature_cols": feature_cols,
        "train_meta": train_meta,
        "test_meta": test_meta,
        "base_train": base_train,
        "base_test": base_test,
        "day_matrices": day_matrices,
        "test_title_matrix": test_title_matrix,
    }


def make_fold_feature_builder(base, day_rows, result_dir):
    """Возвращает функцию построения фолдовых рыночных цен и вложенного SGDClassifier"""
    train_meta = base["train_meta"]
    test_meta = base["test_meta"]
    day_matrices = base["day_matrices"]
    test_title_matrix = base["test_title_matrix"]
    target = train_meta["target"].to_numpy()
    train_size = len(train_meta)

    @lru_cache(maxsize=15)
    def fit_market_days(days):
        rows = np.concatenate([day_rows[d] for d in days])
        return fit_market_prices(train_meta[["category", "location_id", "price"]].iloc[rows])

    @lru_cache(maxsize=15)
    def fit_title_lr(days):
        x = vstack([day_matrices[d] for d in days], format="csr")
        y = np.concatenate([(target[day_rows[d]] > 0).astype(np.int8) for d in days])
        return SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-5, max_iter=15, random_state=42).fit(x, y)

    def _compute_family(family, days, meta, t_mat):
        if family == "market":
            return {MARKET_COL: market_feature(meta, fit_market_days(days))}
        lr = fit_title_lr(days).decision_function(t_mat).astype(np.float32)
        series = pd.Series(lr, index=meta.index)
        grouped = series.groupby(meta["search_id"], sort=False, observed=True)
        return {
            LR_COLS[0]: lr,
            LR_COLS[1]: grouped.rank(ascending=False, pct=True).to_numpy(np.float32),
            LR_COLS[2]: (series - grouped.transform("mean")).to_numpy(np.float32),
            LR_COLS[3]: (series - grouped.transform("max")).to_numpy(np.float32),
        }

    def get_fold_features(day, split="train"):
        outer_train = tuple(d for d in TRAIN_DAYS if d != day)
        output = {}
        for family, names in (("market", (MARKET_COL,)), ("lr", LR_COLS)):
            path = Path(result_dir) / f"fold-{day}-{split}-{family}.npz"
            if path.exists():
                with np.load(path) as saved:
                    if all(col in saved for col in names):
                        output.update({col: saved[col] for col in names})
                        continue
            if split == "test":
                fresh = _compute_family(family, outer_train, test_meta, test_title_matrix)
            else:
                fresh = {col: np.empty(train_size, dtype=np.float32) for col in names}
                for d in TRAIN_DAYS:
                    fit_days = outer_train if d == day else tuple(p for p in outer_train if p != d)
                    rows = day_rows[d]
                    part = _compute_family(family, fit_days, train_meta.iloc[rows], day_matrices[d])
                    for col in names:
                        fresh[col][rows] = part[col]
            save_npz_atomic(path, **fresh)
            output.update(fresh)
        return output

    return get_fold_features
