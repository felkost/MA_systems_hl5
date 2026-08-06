# Index optimisation measurements - 2026-08-06

Configuration ladder over the live index: 1484 chunks, 1536-dimensional `text-embedding-3-small` vectors, scored against 7 `evals/dataset.py` questions with a known expected source.

Pure vector search only -- no BM25, no cross-encoder. Both stages of the real retrieval funnel are identical across every rung, so running them would add noise (and load the reranker) without helping isolate what the embedding storage format alone does.

| rung | MRR | hit@3 | bytes/chunk | corpus total | top-3 overlap vs baseline |
| --- | --- | --- | --- | --- | --- |
| fp32 x1536 | 0.654 | 0.857 | 6144 | 8.7 MB | - |
| matryoshka x512 | 0.652 | 0.857 | 2048 | 2.9 MB | 86% |
| int8 | 0.655 | 0.857 | 1536 | 2.2 MB | 100% |
| binary | 0.656 | 0.857 | 192 | 278.2 KB | 81% |

## Honest read

At 1484 chunks none of this matters: the whole corpus stores in single-digit megabytes at every rung above. Scaled by the same per-chunk byte cost to a 100,000-chunk corpus -- the order of magnitude the reference PDF's own worked example uses -- the gap widens:

| rung | bytes/chunk | at 100,000 chunks |
| --- | --- | --- |
| fp32 x1536 | 6144 | 585.9 MB |
| matryoshka x512 | 2048 | 195.3 MB |
| int8 | 1536 | 146.5 MB |
| binary | 192 | 18.3 MB |

Quantization is a real lever once a corpus is orders of magnitude larger than this one, and not before -- pretending otherwise here would be the less honest result.
