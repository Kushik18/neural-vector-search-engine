"""
Labelled retrieval benchmark: random vs TF-IDF vs BM25 vs dense embeddings.

Two tasks, both built only from files committed in processed_data/:

  courses-recommend  Item-to-item. Each sampled course title is a query; a result is
                     relevant if it has the same Udemy subject (4 subjects). Titles only:
                     the full `text` column contains the subject name, which would leak
                     the label.
  jobs-search        Description-to-description. Each job's text, with its own title
                     removed, is a query; a result is relevant if it belongs to the same
                     role family (analyst / scientist / data engineer / ML-AI engineer),
                     derived from the title.

Usage:
    python benchmark.py                       # TF-IDF, BM25, random, all-MiniLM-L6-v2
    python benchmark.py --models all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5
    python benchmark.py --no-dense            # lexical baselines only, no model download
"""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

from src.metrics import ndcg_at_k, precision_at_k, reciprocal_rank
from src.retrievers import BM25Retriever, DenseRetriever, RandomRetriever, TfidfRetriever

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "processed_data")

SUBJECT_RE = re.compile(r"(business finance|web development|graphic design|musical instruments)\s*$")


def course_subject(text: str) -> str | None:
    """The processed course text ends with the subject name."""
    m = SUBJECT_RE.search(text)
    return m.group(1) if m else None


def role_family(title: str) -> str | None:
    """Map a job title to a coarse role family; None if it fits none."""
    t = f" {title.lower()} "
    if re.search(r"machine learning|\bml\b|\bai\b|deep learning|\bnlp\b|computer vision", t):
        return "ml-ai engineer"
    if "scientist" in t:
        return "data scientist"
    if "engineer" in t:
        return "data engineer"
    if "analyst" in t or "analytics" in t:
        return "data analyst"
    return None


def load_courses() -> tuple[list[str], list]:
    df = pd.read_csv(os.path.join(DATA, "courses_clean.csv"))
    return df["title"].astype(str).tolist(), [course_subject(t) for t in df["text"].astype(str)]


def load_jobs() -> tuple[list[str], list]:
    df = pd.read_csv(os.path.join(DATA, "jobs_clean.csv"))
    docs = [text.replace(title, " ", 1).strip() if title else text
            for title, text in zip(df["title"].astype(str), df["text"].astype(str))]
    # A list comprehension, not Series.map: pandas turns None into NaN.
    return docs, [role_family(t) for t in df["title"].astype(str)]


def evaluate(retriever, docs, labels, query_idx, k=10) -> dict:
    """Fit on all docs, query with docs[query_idx], score against labels. Self is excluded."""
    retriever.fit(docs)
    t0 = time.perf_counter()
    ranked = retriever.search([docs[i] for i in query_idx], k + 1)
    ms_per_query = (time.perf_counter() - t0) * 1000 / len(query_idx)

    labels = np.asarray(labels, dtype=object)
    counts = pd.Series(labels).value_counts()
    p, rr, nd = [], [], []
    for qi, row in zip(query_idx, ranked):
        row = [d for d in row if d != qi and d >= 0][:k]
        rel = [int(labels[d] == labels[qi]) for d in row]
        n_rel = int(counts[labels[qi]]) - 1
        p.append(precision_at_k(rel, k))
        rr.append(reciprocal_rank(rel))
        nd.append(ndcg_at_k(rel, k, n_rel))
    return {
        "retriever": retriever.name,
        f"P@{k}": round(float(np.mean(p)), 4),
        "MRR": round(float(np.mean(rr)), 4),
        f"nDCG@{k}": round(float(np.mean(nd)), 4),
        "ms/query": round(ms_per_query, 3),
    }


def sample_queries(labels, n, seed=42) -> list[int]:
    """Indices of labelled items, a fixed random sample of at most n."""
    labelled = [i for i, l in enumerate(labels) if l is not None]
    rng = np.random.default_rng(seed)
    if len(labelled) > n:
        labelled = sorted(rng.choice(labelled, size=n, replace=False).tolist())
    return labelled


def to_markdown(task: str, n_docs: int, n_queries: int, rows: list[dict]) -> str:
    cols = list(rows[0].keys())
    lines = [f"### {task} ({n_docs} docs, {n_queries} queries)", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--models", nargs="*", default=["all-MiniLM-L6-v2"],
                    help="sentence-transformers model names")
    ap.add_argument("--no-dense", action="store_true", help="skip embedding models")
    ap.add_argument("--queries", type=int, default=1000, help="max queries per task")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()

    retrievers = [RandomRetriever(), TfidfRetriever(), BM25Retriever()]
    if not args.no_dense:
        retrievers += [DenseRetriever(m) for m in args.models]

    tasks = {"courses-recommend": load_courses(), "jobs-search": load_jobs()}
    report, sections = {}, []
    for task, (docs, labels) in tasks.items():
        query_idx = sample_queries(labels, args.queries)
        rows = []
        for r in retrievers:
            print(f"[{task}] {r.name} ...", flush=True)
            rows.append(evaluate(r, docs, labels, query_idx, k=args.k))
        report[task] = {"docs": len(docs), "queries": len(query_idx), "results": rows}
        sections.append(to_markdown(task, len(docs), len(query_idx), rows))
        print(sections[-1] + "\n")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "benchmark.json"), "w") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out, "benchmark.md"), "w") as f:
        f.write("\n\n".join(sections) + "\n")
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
