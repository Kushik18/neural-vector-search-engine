# Neural Vector Search Engine

[![tests](https://github.com/Kushik18/neural-vector-search-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Kushik18/neural-vector-search-engine/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![CPU only](https://img.shields.io/badge/hardware-CPU%20only-lightgrey)

Semantic search and "more like this" recommendations over 3,672 Udemy courses, 1,041 job postings and 131 Amazon products, using `all-MiniLM-L6-v2` sentence embeddings in a FAISS index. It ships with a labelled benchmark that compares dense retrieval against TF-IDF, BM25 and a random baseline. The benchmark shows where embeddings help and where they don't.

## Results

`python benchmark.py`, k = 10, CPU. Relevance comes from labels already in the data, so no hand-tuned thresholds are involved.

**Course recommendation**: query with a course title, relevant = same Udemy subject (4 subjects). 3,672 docs, 1,000 sampled queries.

| Retriever | P@10 | MRR | nDCG@10 | ms / query |
|---|---|---|---|---|
| Random | 0.279 | 0.478 | 0.279 | 0.09 |
| TF-IDF | 0.782 | 0.910 | 0.798 | 0.09 |
| BM25 | 0.809 | 0.928 | 0.827 | 3.4 |
| **all-MiniLM-L6-v2** | **0.956** | **0.982** | **0.960** | 4.4 |

**Job search**: query with a posting's text (its own title removed), relevant = same role family (data analyst, data scientist, data engineer, ML/AI engineer). 1,041 docs, 896 queries.

| Retriever | P@10 | MRR | nDCG@10 | ms / query |
|---|---|---|---|---|
| Random | 0.257 | 0.459 | 0.258 | 0.05 |
| TF-IDF | 0.583 | 0.789 | 0.603 | 1.0 |
| BM25 | 0.557 | 0.789 | 0.580 | 153 |
| **all-MiniLM-L6-v2** | **0.584** | **0.796** | **0.604** | 33 |

### What the numbers say

- **On short text, embeddings win clearly.** Course titles are a few words long, so keyword overlap is rare. Dense retrieval puts the right subject in 9.6 of the top 10 results, against 8.1 for BM25.
- **On long text, embeddings only tie TF-IDF.** Job postings run to hundreds of words, but MiniLM reads only the first 256 tokens and drops the rest. TF-IDF sees the whole posting, so the two end up level. The obvious next steps are chunking documents and pooling the chunk scores, or a long-context embedding model.
- **The ms/query column is the full query path.** For dense retrieval that includes encoding the query, which is what costs time; the FAISS lookup itself is under 1 ms at this scale. BM25 is slow here only because `rank-bm25` scores every document in pure Python.

### How the benchmark avoids leaking the answer

- The processed course `text` ends with the subject name, so a category evaluation on that text would let every model read the label. The benchmark embeds **titles only**.
- Job role families are derived from the title, so the title is **removed** from each posting before it's used as either a query or a document.
- An item never counts as its own match: self is dropped from every result list.
- Queries are a fixed random sample (seed 42), so runs are reproducible.

An earlier version reported a "match rate": the share of items whose nearest neighbour scored ≥ 0.8 cosine. That measured how dense the embedding space is, not whether results were right, so it has been replaced by this benchmark.

## How it works

```
CSV files ─► preprocessing ─► all-MiniLM-L6-v2 ─► L2-normalise ─► FAISS IndexFlatIP
 (src/preprocessing.py)          (384-dim)        (dot = cosine)    one index per domain
                                                                          │
           search(query) ◄── encode query, top-k inner product ◄──────────┤
           recommend(id) ◄── item's stored vector, top-k, drop self ◄─────┘
```

- **Preprocessing** detects title and text columns heuristically, lowercases text and normalises whitespace. It doesn't stem or remove stopwords. Product reviews are grouped into one record per product (67,992 reviews become 131 products).
- **Index:** exact `IndexFlatIP`. At under 5,000 vectors per domain an approximate index (IVF or HNSW) would add tuning for no speed gain.
- **Artifacts** (`indexes/*.index`, `*_embeddings.npy`, `*_meta.pkl`) are rebuilt on first run and cached after that.

## Run it

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python main.py                # build indexes, then interactive search / recommend
python benchmark.py           # labelled benchmark, writes results/benchmark.{md,json}
python benchmark.py --models all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5   # compare models
pytest                        # 22 tests
```

`benchmark.py --no-dense` runs the lexical baselines alone, with no model download. CI runs the tests and that smoke benchmark on every push.

The raw Jobs and Products CSVs are over GitHub's size limit and aren't committed. `processed_data/` is, and that's all the benchmark needs.

## Project layout

```
main.py                 CLI: demo mode and interactive search / recommend
benchmark.py            labelled benchmark (tasks, evaluation loop, report)
src/
  preprocessing.py      CSV loading, column detection, cleaning, product grouping
  embeddings.py         MiniLM encoder, L2 normalisation
  index_builder.py      FAISS index build, save, load
  search_engine_core.py search() and recommend()
  retrievers.py         Random, TF-IDF, BM25 and dense retrievers behind one interface
  metrics.py            P@k, MRR, nDCG@k
tests/                  metrics, retrievers and benchmark logic
results/                latest benchmark output
processed_data/         cleaned CSVs (committed)
```

## Limitations and next steps

- Labels are coarse (4 course subjects, 4 role families). They measure topical relevance, not whether a specific result is the best one for a user. A small hand-judged query set would measure that.
- Products has only 131 items and no usable labels, so it isn't benchmarked.
- Next: chunk long documents, compare `bge-small` and `e5-small`, and try a hybrid of BM25 and dense scores (reciprocal rank fusion).
