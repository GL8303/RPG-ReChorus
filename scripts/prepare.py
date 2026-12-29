"""ReChorus Top-K splits, catalog metadata and optional raw downloads."""

import ast
import csv
import gzip
import hashlib
import html
import io
import json
from pathlib import Path
import subprocess
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
DATA = ROOT / "ReChorus/data"
AMZ = "Grocery_and_Gourmet_Food"
MOV = "MovieLens_1M"
T5 = "https://huggingface.co/sentence-transformers/sentence-t5-base/resolve/fc5d4628481afbbaaacd7af6bb07cf9d3865f781/"
SNAP = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/"


def get(name, url, checksum=None):
    path = RAW / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "-fLsS", "--retry", "3", url, "-o", str(temp)], check=True)
        temp.replace(path)
    if checksum and hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def framework_csvs():
    # The lightweight submission contains code and derived ranks, not rating files.
    source = (
        "https://raw.githubusercontent.com/THUwangcy/ReChorus/c164ec4303cc20ddcfbd1b57de366a481811d1e5/"
    )
    for line in (ROOT / "data.sha256").read_text().splitlines():
        digest, filename = line.split()
        path = ROOT / filename
        if path.parent.name == AMZ and path.suffix == ".csv":
            get(path, source + path.relative_to(ROOT / "ReChorus").as_posix(), digest)


def t5_files():
    for name in (
        "1_Pooling/config.json",
        "2_Dense/config.json",
        "2_Dense/model.safetensors",
        "config.json",
        "model.safetensors",
        "modules.json",
        "sentence_bert_config.json",
        "special_tokens_map.json",
        "spiece.model",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        get(
            "t5/" + name,
            T5 + name,
            {
                "model.safetensors": "bb38b5739d7360837bd928e9483f975594cb849ccc22c03e089daf3f336e3adc",
                "2_Dense/model.safetensors": "0a6d7cd055587034fc62b37fb66ec1b525b5ff4ce6964c3aef9c4d3388fa7aaf",
            }.get(name),
        )


def save_texts(dataset, mapping, texts):
    assert set(texts) == set(mapping) and all(texts.values())
    records = [dict(item_id=i, raw_id=str(key), text=texts[key]) for i, key in enumerate(mapping, 1)]
    (RAW / (dataset + ".json")).write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    print(dataset, len(mapping), "items, distinct texts", len(set(texts.values())), flush=True)


def grocery():
    # Recover exactly the sorted ASIN IDs used in ReChorus/data/.../Amazon.ipynb.
    rev = f"reviews_{AMZ}_5.json.gz"
    meta = f"meta_{AMZ}.json.gz"
    rf = get(
        "snap." + rev, SNAP + rev, "77c5b65fb395dcd24f6a81d95d2ea471e8d9a82b70431b39919c14ab52547dd1"
    )
    mf = get(
        "snap." + meta, SNAP + meta, "069b927b5ed76927f103fa16e081437eaa41906271b99ba95e7ccda822899384"
    )
    with gzip.open(rf, "rt") as f:
        keys = [(r["reviewerID"], r["asin"], r["unixReviewTime"]) for r in map(json.loads, f)]
    users = {k: i for i, k in enumerate(sorted({k[0] for k in keys}), 1)}
    items = {k: i for i, k in enumerate(sorted({k[1] for k in keys}), 1)}
    observed = set()
    for part in ("train", "dev", "test"):
        with (DATA / AMZ / (part + ".csv")).open() as f:
            rows = csv.reader(f, delimiter="\t")
            next(rows)
            observed.update(tuple(map(int, r[:3])) for r in rows)
    assert {(users[u], items[i], t) for u, i, t in keys} == observed, "ASIN mapping inconsistent"
    amazon_metadata(AMZ, items, mf)


def amazon_metadata(dataset, items, mf):
    texts = {}

    def flat(obj):
        if isinstance(obj, list):
            return ", ".join(map(flat, obj))
        return " ".join(html.unescape(str(obj)).split()).rstrip(".")

    with gzip.open(mf, "rt") as f:
        for line in f:
            # Reject non-catalog rows cheaply before parsing nested lists.
            if line.startswith("{'asin': '") and line[10:20] not in items:
                continue
            r = ast.literal_eval(line)
            if r["asin"] in items:
                texts[r["asin"]] = (
                    ". ".join(
                        flat(r[k])
                        for k in ("title", "price", "brand", "feature", "categories", "description")
                        if r.get(k)
                    )
                    + "."
                )
    save_texts(dataset, items, texts)


def movies():
    # ReChorus MovieLens-1M.ipynb Top-K branch. Use UTC+8 explicitly across hosts.
    path = get(
        "ml-1m.zip",
        "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
    )
    with zipfile.ZipFile(path) as z:
        x = np.array([line.strip().split(b"::") for line in z.open("ml-1m/ratings.dat")], dtype=np.int64)
        meta = [
            line.strip().split("::")
            for line in io.TextIOWrapper(z.open("ml-1m/movies.dat"), encoding="latin1")
        ]
    pos = x[x[:, 2] >= 4]
    uf, itf = [np.bincount(pos[:, j]) for j in (0, 1)]
    x = x[(uf[x[:, 0]] >= 5) & (itf[x[:, 1]] >= 5)]
    assert len(x) == 994338
    days = (x[:, 3] + 8 * 3600) // 86400
    days -= days.min()
    days, x = days[x[:, 2] >= 4], x[x[:, 2] >= 4]
    a, b = int(days.max() * 0.8), int(days.max() * 0.9)
    train = x[days <= a]
    ok = np.isin(x[:, 0], train[:, 0]) & np.isin(x[:, 1], train[:, 1])
    dev, test = x[(days > a) & (days <= b) & ok], x[(days > b) & ok]
    assert (len(train), len(dev), len(test)) == (568761, 2562, 2874)
    # The notebook orders the two held-out sets by time.
    parts = [train] + [p[p[:, 3].argsort(kind="stable")] for p in (dev, test)]
    users, items = [{k: i for i, k in enumerate(sorted(set(train[:, j]), key=str), 1)} for j in (0, 1)]
    seen = {u: set() for u in users}
    for p in parts:
        for u, i in p[:, :2]:
            seen[u].add(items[i])
    pool = np.array(list(dict.fromkeys(items[i] for i in train[:, 1])))
    for seed, (name, p) in enumerate(zip(("train", "dev", "test"), parts)):
        rng = np.random.RandomState(seed)
        neg = rng.choice(pool, (len(p), 99)) if seed else None
        with (DATA / MOV / (name + ".csv")).open("w") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["user_id", "item_id", "time"] + (["neg_items"] if seed else []))
            for j, (u, i, _, t) in enumerate(p):
                row = [users[u], items[i], t]
                if seed:
                    blocked = seen[u].copy()
                    for c in range(99):
                        while neg[j, c] in blocked:
                            neg[j, c] = rng.choice(pool)
                        blocked.add(neg[j, c])
                    row.append(neg[j].tolist())
                w.writerow(row)
    save_texts(
        MOV,
        items,
        {
            int(i): f"{title}. Genres: {genres.replace('|', ', ')}."
            for i, title, genres in meta
            if int(i) in items
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--splits-only", action="store_true", help="Skip Grocery metadata and T5 downloads"
    )
    args = parser.parse_args()
    framework_csvs()
    movies()
    if not args.splits_only:
        grocery()
        t5_files()
