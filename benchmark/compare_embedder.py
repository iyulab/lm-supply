"""Hold the vectors LMSupply gives against the original model's, on a retrieval test.

    pip install sentence-transformers pyarrow
    python compare_embedder.py prepare --corpus c.parquet --queries q.parquet --qrels r.parquet --passages 10000 --data data
    dotnet run -c Release -- embedder-vectors --data data --out vectors --model entry
    python compare_embedder.py score --data data --vectors vectors --model entry \
        --original intfloat/multilingual-e5-small --query-prefix "query: " --passage-prefix "passage: "

`prepare` keeps every judged passage and fills up to --passages with others picked by a fixed seed. `score` runs the
original weights through sentence-transformers and prints nDCG@10 and Recall@100 for both, the difference with a 95%
paired bootstrap interval over the queries, and how close the vectors are.
"""
import argparse
import json
import pathlib
import random

import numpy as np


def prepare(a):
    import pyarrow.parquet as pq
    def rows(path):
        return pq.read_table(path).to_pylist()
    key = lambda r, *names: str(next(r[n] for n in names if n in r))
    judged = {}
    for r in rows(a.qrels):
        judged.setdefault(key(r, "query-id", "query_id"), {})[key(r, "corpus-id", "corpus_id")] = int(r["score"])
    corpus = {key(r, "id", "_id"): ((r.get("title") or "") + "\n" + r["text"]).strip() for r in rows(a.corpus)}
    queries = {key(r, "id", "_id"): r["text"] for r in rows(a.queries)}
    keep = sorted({d for q in judged.values() for d in q if d in corpus})
    kept = set(keep)
    rest = sorted(d for d in corpus if d not in kept)
    random.Random(20261224).shuffle(rest)
    keep += rest[:max(0, a.passages - len(keep))]
    data = pathlib.Path(a.data)
    data.mkdir(parents=True, exist_ok=True)
    def write(name, items):
        with open(data / name, "w", encoding="utf-8", newline="\n") as f:
            for i, t in items:
                f.write(json.dumps({"id": i, "text": t}, ensure_ascii=False) + "\n")
    write("queries.jsonl", ((q, t) for q, t in queries.items() if any(s > 0 for s in judged.get(q, {}).values())))
    write("passages.jsonl", ((d, corpus[d]) for d in keep))
    (data / "qrels.json").write_text(json.dumps(judged), encoding="utf-8")
    print(f"{len(keep)} passages, {len(judged)} judged queries")


def score(a):
    from sentence_transformers import SentenceTransformer
    data = pathlib.Path(a.data)
    load = lambda n: [json.loads(l) for l in open(data / n, encoding="utf-8")]
    queries, passages = load("queries.jsonl"), load("passages.jsonl")
    judged = json.loads((data / "qrels.json").read_text(encoding="utf-8"))
    model = SentenceTransformer(a.original, revision=a.revision, model_kwargs={"torch_dtype": a.dtype} if a.dtype else None)
    if a.max_length:
        model.max_seq_length = a.max_length
    enc = lambda items, prefix: model.encode([prefix + x["text"] for x in items], batch_size=a.batch, normalize_embeddings=True)
    original = enc(queries, a.query_prefix), enc(passages, a.passage_prefix)
    base = pathlib.Path(a.vectors) / a.model.replace(":", "-").replace("/", "-")
    def ours(part, n):
        v = np.fromfile(f"{base}.{part}.f32", dtype="<f4").reshape(n, -1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    package = ours("queries", len(queries)), ours("passages", len(passages))
    ids = [p["id"] for p in passages]
    def measure(v):
        ndcg, recall = [], []
        for i, q in enumerate(queries):
            rel = judged[q["id"]]
            top = [ids[k] for k in np.argsort(-(v[1] @ v[0][i]), kind="stable")[:100]]
            dcg = sum(rel.get(d, 0) / np.log2(r + 2) for r, d in enumerate(top[:10]))
            ideal = sum(s / np.log2(r + 2) for r, s in enumerate(sorted(rel.values(), reverse=True)[:10]))
            positives = {d for d, s in rel.items() if s > 0}
            ndcg.append(dcg / ideal)
            recall.append(len(positives & set(top)) / len(positives))
        return np.array(ndcg), np.array(recall)
    rng = np.random.default_rng(20261224)
    pick = rng.integers(0, len(queries), (10000, len(queries)))
    print(f"{len(queries)} queries, {len(passages)} passages, {a.original} on {model.device}")
    for name, o, p in zip(("nDCG@10", "Recall@100"), measure(original), measure(package)):
        low, high = np.percentile((p - o)[pick].mean(axis=1), [2.5, 97.5])
        print(f"{name}: original {o.mean():.4f}, package {p.mean():.4f}, difference {(p - o).mean():+.4f} [{low:+.4f}, {high:+.4f}]")
    for part, o, p, items in (("queries", original[0], package[0], queries), ("passages", original[1], package[1], passages)):
        c = np.sum(o * p, axis=1)
        print(f"cosine to the original, {part}: median {np.median(c):.5f}, 1st percentile {np.percentile(c, 1):.5f}, lowest {c.min():.5f}"
              f" (id {items[int(c.argmin())]['id']}, {len(items[int(c.argmin())]['text'])} characters)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    s = sub.add_parser("prepare")
    s.set_defaults(run=prepare)
    for n in ("corpus", "queries", "qrels", "data"):
        s.add_argument(f"--{n}", required=True)
    s.add_argument("--passages", type=int, default=10000)
    s = sub.add_parser("score")
    s.set_defaults(run=score)
    for n in ("data", "vectors", "model", "original"):
        s.add_argument(f"--{n}", required=True)
    s.add_argument("--revision")
    s.add_argument("--dtype", help="weights as float32 (the default) or float16")
    s.add_argument("--max-length", type=int)
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--query-prefix", default="")
    s.add_argument("--passage-prefix", default="")
    args = parser.parse_args()
    args.run(args)
