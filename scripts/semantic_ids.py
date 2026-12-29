"""Sentence-T5 -> PCA whitening -> OPQ, matching RPG's public encoder option."""

import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from prepare import AMZ, MOV, DATA, RAW


@torch.inference_mode()
def encode(texts, device):
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, T5EncoderModel

    path = RAW / "t5"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        T5EncoderModel.from_pretrained(path, local_files_only=True, dtype=torch.float32)
        .eval()
        .to(device)
    )
    proj = load_file(path / "2_Dense/model.safetensors")["linear.weight"].float().to(device)
    order = np.argsort([len(s) for s in texts], kind="stable")
    vectors = np.empty((len(texts), 768), dtype=np.float32)
    for start in range(0, len(texts), 64):
        rows = order[start : start + 64]
        inputs = tok(
            [texts[i] for i in rows], return_tensors="pt", padding=True, truncation=True, max_length=256
        ).to(device)
        mask = inputs.attention_mask.unsqueeze(-1)
        h = model(**inputs).last_hidden_state
        pooled = (h * mask).sum(1) / mask.sum(1)
        vectors[rows] = F.normalize(F.linear(pooled, proj), dim=-1).cpu().numpy()
    assert np.isfinite(vectors).all()
    return vectors


def make_codes(dataset, lengths, device):
    import faiss
    from sklearn.decomposition import PCA

    catalog = json.loads((RAW / (dataset + ".json")).read_text())
    assert [r["item_id"] for r in catalog] == list(range(1, len(catalog) + 1))
    cache = RAW / (dataset + ".t5.npy")
    if not cache.exists():
        np.save(cache, encode([r["text"] for r in catalog], device))
    vectors = np.load(cache)
    train = np.loadtxt(DATA / dataset / "train.csv", delimiter="\t", skiprows=1, dtype=int, usecols=1)
    seen = np.unique(train) - 1
    pca = PCA(n_components=128, whiten=True, svd_solver="full").fit(vectors[seen])
    v = np.ascontiguousarray(pca.transform(vectors), dtype="float32")
    print(
        dataset,
        len(seen),
        "fitting items of",
        len(v),
        "variance",
        pca.explained_variance_ratio_.sum(),
        flush=True,
    )
    faiss.omp_set_num_threads(6)
    for m in lengths:
        if 128 % m:
            raise ValueError("Number of codebooks must divide 128")
        index = faiss.index_factory(128, f"OPQ{m},IVF1,PQ{m}x8", faiss.METRIC_INNER_PRODUCT)
        index.train(v[seen])
        index.add(v)
        inverted = faiss.extract_index_ivf(index).invlists
        n = inverted.list_size(0)
        assert n == len(v) and inverted.code_size == m
        ids = faiss.rev_swig_ptr(inverted.get_ids(0), n)
        codes = np.zeros((n + 1, m), dtype=np.uint8)
        codes[ids + 1] = faiss.rev_swig_ptr(inverted.get_codes(0), n * m).reshape(n, m)
        np.save(DATA / dataset / f"sid_{m}.npy", codes)
        print(dataset, m, "unique IDs", len(np.unique(codes[1:], axis=0)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=[AMZ, MOV])
    p.add_argument("--lengths", type=int, nargs="+", default=[16, 4, 32])
    args = p.parse_args()
    for ds in args.datasets:
        make_codes(ds, args.lengths, "cuda" if torch.cuda.is_available() else "cpu")
