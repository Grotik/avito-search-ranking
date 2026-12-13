"""Общие утилиты: загрузка данных, метрика NDCG@10 и нормализация скоров"""

from pathlib import Path
from tempfile import gettempdir

import numpy as np
import pandas as pd

pd.options.mode.copy_on_write = True

TRAIN_DAYS = (0, 1, 2, 3, 4)


def find_data_dir(explicit_dir=None):
    """Находит папку с исходными файлами train.csv.gz и test.csv.gz"""
    if explicit_dir is not None:
        folder = Path(explicit_dir)
        if (folder / "train.csv.gz").is_file():
            return folder
        raise FileNotFoundError(f"В папке {folder} не найден файл train.csv.gz")

    cwd = Path.cwd()
    candidates = [cwd, cwd / "data", cwd / "archive", *cwd.parents, *cwd.glob("archive-*/archive")]
    for folder in candidates:
        if (folder / "train.csv.gz").is_file():
            return folder
    raise FileNotFoundError(
        "Не найден train.csv.gz: положите train.csv.gz и test.csv.gz в корень репозитория или папку data/"
    )


def default_cache_dirs(cache_root=None):
    """Возвращает пути локального кэша (совместимы с готовым кэшем при cache_root=None)"""
    if cache_root is not None:
        root = Path(cache_root)
        base_dir = root / "base"
        e5_dir = root / "e5"
        step9_dir = root / "step9"
        models_dir = step9_dir / "models"
    else:
        temp_root = Path(gettempdir())
        base_dir = temp_root / "avito-step6b-0c5d4c0d9cac4e8e"
        e5_dir = temp_root / "avito-step8-34c781befd4138c2"
        step9_dir = temp_root / "avito-step9-4d8fb65aeb65fe75"
        models_dir = step9_dir / "models-99a4c3009fd6"
    for path in (base_dir, e5_dir, step9_dir, models_dir):
        path.mkdir(parents=True, exist_ok=True)
    return base_dir, e5_dir, step9_dir, models_dir


def get_dtypes(train_path):
    columns = pd.read_csv(train_path, nrows=0).columns.tolist()
    dtypes = dict.fromkeys(columns, np.float32)
    dtypes.update(
        search_id=str,
        item_id=str,
        query=str,
        title=str,
        day=np.int8,
        target=np.int8,
        category=np.int32,
        location_id=np.int32,
    )
    return columns, dtypes


def read_data(path, train_path=None, usecols=None):
    """Читает train.csv.gz или test.csv.gz с компактными типами данных"""
    path = Path(path)
    ref_train = Path(train_path) if train_path is not None else path.parent / "train.csv.gz"
    columns, dtypes = get_dtypes(ref_train)
    is_train = path.name == "train.csv.gz"
    selected = usecols or (columns if is_train else [c for c in columns if c != "target"])
    df = pd.read_csv(path, usecols=selected, dtype={c: dtypes[c] for c in selected})
    if "category" in df:
        df["category"] = df["category"].astype("category")
    for col in ("query", "title"):
        if col in df:
            df[col] = df[col].fillna("")
    return df


def eval_ndcg10(df, scores):
    """Точный линейный NDCG@10 по активным выдачам с tie-breaking по item_id"""
    active = df.groupby("search_id", observed=True)["target"].transform("max") > 0
    table = df.loc[active, ["search_id", "item_id", "target"]].copy()
    table["score"] = np.asarray(scores)[active.to_numpy()]

    def dcg(sorted_table):
        rank = sorted_table.groupby("search_id", sort=False, observed=True).cumcount() + 1
        top10 = rank <= 10
        gain = sorted_table.loc[top10, "target"] / np.log2(rank[top10] + 1)
        return gain.groupby(sorted_table.loc[top10, "search_id"], observed=True).sum()

    predicted = table.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
    ideal = table.sort_values(["search_id", "target"], ascending=[True, False])
    return float((dcg(predicted) / dcg(ideal)).mean())


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def zscore(scores, search_ids):
    """Нормирует скоры в z-score внутри каждой поисковой выдачи"""
    values = pd.Series(np.asarray(scores, dtype=np.float64), index=search_ids.index)
    group = values.groupby(search_ids, sort=False, observed=True)
    std = group.transform("std").mask(lambda s: s.eq(0))
    return ((values - group.transform("mean")) / std).fillna(0.0).to_numpy()


def save_npz_atomic(path, **arrays):
    path = Path(path)
    pending = path.with_suffix(".writing.npz")
    np.savez(pending, **arrays)
    pending.replace(path)
