import argparse
import gc
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


KEYS = ["search_id", "item_id"]
DISCOUNT = 1 / np.log2(np.arange(2, 12))
SEED = 21


def past_statistics(train, test, column):
    """собираем историю показов и действий за предыдущие дни"""
    codes, unique = pd.factorize(pd.concat([train[column], test[column]], ignore_index=True))
    count = np.zeros(len(unique) + 1, dtype=np.int32)
    gain = np.zeros_like(count)
    codes = codes + 1
    labels = train.target.to_numpy()
    days = train.day.to_numpy()
    exposures = np.empty(len(codes), dtype=np.int32)
    gains = np.empty_like(exposures)
    for day in sorted(np.unique(days)):
        rows = np.flatnonzero(days == day)
        ids = codes[rows]
        # записываем историю до добавления действий за текущий день
        exposures[rows], gains[rows] = count[ids], gain[ids]
        np.add.at(count, ids, 1)
        np.add.at(gain, ids, labels[rows])
    ids = codes[len(train):]
    exposures[len(train):], gains[len(train):] = count[ids], gain[ids]
    for part, indices in [(train, slice(0, len(train))), (test, slice(len(train), None))]:
        part[column + "_past_shows"] = exposures[indices]
        part[column + "_past_gain"] = gains[indices]


TOKEN = re.compile(r"[a-zа-я]+|\d+|[^\W\d_]+")


@lru_cache(maxsize=24000)
def words(text):
    return tuple(TOKEN.findall(text.lower().replace("ё", "е")))


@lru_cache(maxsize=8000)
def query_parts(query):
    tokens = words(query)
    # убираем пробелы для сравнения фрагментов длиной в три символа
    compact = "".join(tokens)
    return (set(tokens), {w[:4] for w in tokens}, {w for w in tokens if w.isdigit()},
            {compact[i:i + 3] for i in range(len(compact) - 2)}, compact)


def text_row(query, title):
    q, prefixes, numbers, trigrams, compact_q = query_parts(query)
    tokens = words(title)
    t = set(tokens)
    compact_t = "".join(tokens)
    common = len(q & t)
    return (len(query), len(title), len(q), len(tokens),
            common / max(1, len(q)), common / max(1, len(t)),
            len(prefixes.intersection(w[:4] for w in t)) / max(1, len(prefixes)),
            len(numbers & t) / max(1, len(numbers)),
            sum(g in compact_t for g in trigrams) / max(1, len(trigrams)),
            bool(compact_q and compact_q in compact_t),
            bool(compact_q and compact_t.startswith(compact_q)),
            sum(c.isupper() for c in title) / max(1, len(title)),
            sum(c.isdigit() for c in title) / max(1, len(title)))


def make_features(frame):
    search = frame.search_id
    groups = frame.groupby("search_id", sort=False)
    features = {c: frame[c] for c in frame.select_dtypes("number") if c not in {"day", "target"}}
    names = ("query_chars", "title_chars", "query_words", "title_words", "query_coverage",
             "title_precision", "prefix_coverage", "number_coverage", "trigram_coverage",
             "contains_query", "starts_with_query", "upper_share", "digit_share")
    queries, titles = frame["query"].fillna(""), frame.title.fillna("")
    values = np.empty((len(frame), len(names)), dtype=np.float32)
    for i, (q, t) in enumerate(zip(queries, titles)):
        values[i] = text_row(q, t)
    features.update(zip(names, values.T))
    features["size"] = groups.item_id.transform("size")
    features["same_title"] = frame.groupby(["search_id", "title"], sort=False, dropna=False).item_id.transform("size")
    features["same_price"] = frame.groupby(["search_id", "price"], sort=False, dropna=False).item_id.transform("size")
    features["log_price"] = np.log1p(frame.price.clip(lower=0))
    features["log_age"] = np.log1p(frame.item_age_days.clip(lower=0))
    features["user_price_distance"] = frame.price_vs_user_logcat_median_7d.abs()
    # сравниваем объявление с другими вариантами из той же выдачи
    for c in ["pctr", "log_price", "log_age", "trigram_coverage", "user_price_distance",
              "user_logcat_view_share_7d", "user_item_views_7d", "item_id_past_shows"]:
        s = pd.Series(features[c], index=frame.index)
        grouped = s.groupby(search, sort=False)
        features[c + "_rank"] = grouped.rank(pct=True)
        features[c + "_vs_mean"] = s - grouped.transform("mean")
        if c in {"pctr", "log_price", "log_age", "trigram_coverage"}:
            features[c + "_std"] = grouped.transform("std")
            features[c + "_vs_best"] = grouped.transform("max") - s
    return pd.DataFrame(features, index=frame.index, dtype=np.float32)


def group_sizes(frame):
    return frame.groupby("search_id", sort=False).size().to_numpy()


def dcg(labels, scores, group):
    ids = np.repeat(np.arange(len(group)), group)
    starts = np.repeat(np.cumsum(group) - group, group)
    position = np.arange(len(labels)) - starts
    # учитываем только первую десятку и снижаем вес дальних позиций
    top = position < 10
    order = np.lexsort((-scores, ids))
    return np.bincount(ids[top], weights=labels[order[top]] * DISCOUNT[position[top]], minlength=len(group))


def report(labels, scores, group, ideal):
    active = ideal > 0
    return np.mean(dcg(labels, scores, group)[active] / ideal[active])


def train_model(kind, x, labels, sizes, rounds):
    common = dict(n_estimators=rounds, learning_rate=0.045, num_leaves=31,
                  min_child_samples=180, colsample_bytree=0.88, reg_lambda=6,
                  random_state=SEED, n_jobs=5, verbosity=-1, force_col_wise=True)
    if kind == "rank":
        model = lgb.LGBMRanker(**common, objective="lambdarank", label_gain=[0, 1, 2, 3],
                               lambdarank_truncation_level=13)
        return model.fit(x, labels, group=sizes)
    # делим вес действия на лучший возможный результат для этой выдачи
    ideal = dcg(labels, labels, sizes)
    normalized_gain = labels / np.repeat(ideal, sizes)
    return lgb.LGBMRegressor(**common, objective="poisson").fit(x, normalized_gain)


def rank_percentile(scores, search):
    return pd.Series(scores).groupby(search, sort=False).rank(pct=True).to_numpy()


def solve(data, output):
    def load(name):
        frame = pd.read_csv(data / name, dtype={k: str for k in KEYS})
        # порядок идентификаторов определяет место объявления при равных прогнозах
        return frame.sort_values(KEYS, ignore_index=True)

    print("Reading training and test files", flush=True)
    train, test = load("train.csv.gz"), load("test.csv.gz")
    for column in ["item_id", "title"]:
        past_statistics(train, test, column)
    # оставляем для обучения выдачи хотя бы с одним открытием или контактом
    active = train.groupby("search_id", sort=False).target.transform("max").gt(0)
    train = train.loc[active].reset_index(drop=True)
    print(f"Building features for {len(train):,} training rows with an active search", flush=True)
    x = make_features(train)
    # откладываем последний день для проверки на более поздних показах
    day = train.day.max()
    valid = train.day.eq(day).to_numpy()
    labels = train.target.to_numpy(dtype=np.int32)
    sizes, v_sizes = group_sizes(train[~valid]), group_sizes(train[valid])
    v_labels = labels[valid]
    ideal = dcg(v_labels, v_labels, v_sizes)
    search = train.loc[valid, "search_id"].reset_index(drop=True)
    print(f"Day {day}, {len(v_sizes)} active searches. pctr NDCG@10 = "
          f"{report(v_labels, train.pctr.to_numpy()[valid], v_sizes, ideal):.8f}", flush=True)
    x_train, x_valid = x[~valid], x[valid]
    choices, validation = {}, {}
    # подбираем число деревьев для каждой модели по качеству первой десятки
    for kind in ["gain", "rank"]:
        model = train_model(kind, x_train, labels[~valid], sizes, 320)
        best = -1
        for n in [60, 120, 200, 320]:
            pred = model.predict(x_valid, num_iteration=n)
            metric = report(v_labels, pred, v_sizes, ideal)
            print(f"{kind}, {n} trees: {metric:.8f}", flush=True)
            if metric > best:
                choices[kind], best = n, metric
                validation[kind] = rank_percentile(pred, search)
    # подбираем вес каждой модели по местам объявлений в выдаче
    weights = [0.5, 0.25, 0.75, 0, 1]
    def blend_metric(weight):
        pred = weight * validation["gain"] + (1 - weight) * validation["rank"]
        return report(v_labels, pred, v_sizes, ideal)
    weight = max(weights, key=blend_metric)
    print(f"Selected {choices}, gain weight {weight}, validation NDCG@10 {blend_metric(weight):.8f}", flush=True)
    del x_train, x_valid, model
    gc.collect()
    test_x = make_features(test)
    all_sizes = group_sizes(train)
    scores = np.zeros(len(test))
    # обучаем выбранные модели заново на данных за все дни обучения
    for kind, w in [("gain", weight), ("rank", 1 - weight)]:
        if w:
            model = train_model(kind, x, labels, all_sizes, choices[kind])
            scores += w * rank_percentile(model.predict(test_x), test.search_id)
    result = test[KEYS].assign(score=scores)
    # сопоставляем прогнозы с парами из шаблона и сохраняем их порядок
    template = pd.read_csv(data / "sample_submission.csv", usecols=KEYS, dtype=str)
    submission = template.merge(result, on=KEYS, how="left", validate="one_to_one", sort=False)
    if len(result) != len(submission) or not np.isfinite(submission.score).all():
        raise ValueError("Submission and test keys differ")
    output.mkdir(exist_ok=True, parents=True)
    csv = output / "submission.csv"
    csv_temp = output / "submission.partial.csv"
    packed = output / "submission-top10.txt"
    from tempfile import TemporaryDirectory
    submission.to_csv(csv_temp, index=False)
    with TemporaryDirectory(dir=output) as temp:
        candidate = Path(temp) / packed.name
        # упаковщик сохраняет позиции первых десяти объявлений каждой выдачи
        subprocess.run([sys.executable, str(data / "pack_submission.py"), str(csv_temp),
                        "--candidates", str(data / "test.csv.gz"), "--output", str(candidate)], check=True)
        csv_temp.replace(csv)
        candidate.replace(packed)
    print(f"Packed {len(submission):,} rows from {test.search_id.nunique():,} searches", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    data_dir = args.data or next(Path(__file__).parent.rglob("train.csv.gz")).parent
    solve(data_dir, args.output)
