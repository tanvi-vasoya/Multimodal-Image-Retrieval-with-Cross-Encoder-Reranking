"""
latency_benchmark.py

Modal batch job — measures per-query latency for CLIP-only retrieval vs
CLIP + Qwen3-VL-Reranker, on the same GPU type your search service would
actually run on (A10G, matching build_pool.py/judge.py).

This measures INFERENCE latency only — models are loaded once and warmed
up before any timing starts, so container cold-start and model-loading
time are excluded (a deployed FastAPI service would also keep models
loaded in memory, so this is the fair comparison for "cost of an
individual search request").

"""

import os
import time

import modal

app = modal.App("abo-eval-latency-benchmark")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "torchvision",
        "transformers",
        "sentence-transformers",
        "qdrant-client",
        "pandas",
        "numpy",
        "pillow",
    )
)

volume = modal.Volume.from_name("abo-images", create_if_missing=False)

VOLUME_PATH = "/data"
IMAGE_DIR = f"{VOLUME_PATH}/images/small"
METADATA_PATH = f"{VOLUME_PATH}/images/metadata/images.csv.gz"
BENCHMARK_PATH = f"{VOLUME_PATH}/benchmark_queries.csv"
LATENCY_OUTPUT_PATH = f"{VOLUME_PATH}/latency_results.csv"
LATENCY_SUMMARY_PATH = f"{VOLUME_PATH}/latency_summary.csv"

MODEL_NAME = "openai/clip-vit-base-patch32"
RERANKER_MODEL_NAME = "Qwen/Qwen3-VL-Reranker-2B"
COLLECTION = "images"
QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API = os.environ.get("QDRANT_API")

TOP_K = 100                    # matches clip_search's default top_k=100 in main.py
RERANK_NUM_CANDIDATES = 20     # matches rerank_results' default num_candidates=20 in main.py
NUM_WARMUP = 5                  # untimed warmup queries before measurement starts

@app.function(
    image=image,
    gpu="A10G",
    volumes={VOLUME_PATH: volume},
    timeout=60 * 60,
)
def measure_latency(num_queries: int = 100, seed: int = 42):
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoProcessor, CLIPModel
    from sentence_transformers import CrossEncoder
    from qdrant_client import QdrantClient

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[latency] device={device}")
    if device != "cuda":
        print("[latency] WARNING: no GPU detected — results won't reflect production latency")

    for p in (METADATA_PATH, BENCHMARK_PATH):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Expected file not found on volume: {p}")

    # ---- image_id -> path lookup ----
    meta_df = pd.read_csv(METADATA_PATH)
    image_path_lookup = {
        image_id: os.path.join(IMAGE_DIR, path)
        for image_id, path in zip(meta_df.image_id, meta_df.path)
    }

    # ---- sample queries from benchmark.csv ----
    benchmark = pd.read_csv(BENCHMARK_PATH)
    all_queries = pd.concat(
        [benchmark["basic"], benchmark["attribute"], benchmark["natural"]]
    ).dropna().drop_duplicates().tolist()

    rng = np.random.default_rng(seed)
    sample_size = min(num_queries, len(all_queries))
    sampled_queries = rng.choice(all_queries, size=sample_size, replace=False).tolist()
    print(f"[latency] sampled {len(sampled_queries)} unique queries (seed={seed})")

    if not QDRANT_URL or not QDRANT_API:
        raise ValueError("Set QDRANT_URL and QDRANT_API environment variables.")

    # ---- init clients / models (loaded once, matches a warm production service) ----
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API,
        timeout=300,
    )

    # ---- lazy-loaded singletons, same pattern as main.py ----
    _clip_model = None
    _clip_processor = None
    _reranker = None

    def get_clip():
        nonlocal _clip_model, _clip_processor
        if _clip_model is None:
            _clip_model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
            _clip_model.eval()
            _clip_processor = AutoProcessor.from_pretrained(MODEL_NAME)
        return _clip_model, _clip_processor

    def get_reranker():
        nonlocal _reranker
        if _reranker is None:
            _reranker = CrossEncoder(RERANKER_MODEL_NAME, device=device)
        return _reranker

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    # ---- clip_search / rerank_results, ported verbatim from main.py ----
    def clip_search(client, collection_name: str, query: str, top_k: int = 100):
        model, processor = get_clip()

        inputs = processor(
            text=[query],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                return_dict=True,
            )
            embeddings = model.text_projection(outputs.pooler_output)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        query_vector = embeddings.squeeze(0).cpu().numpy().tolist()

        return client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
        ).points

    def rerank_results(query: str, results, num_candidates: int = 20):
        if not results:
            return results

        reranker = get_reranker()

        pairs = []
        valid_results = []

        for result in results[:num_candidates]:
            payload = result.payload or {}
            image_id = payload.get("image_id", None)
            image_path = image_path_lookup.get(image_id) if image_id else None
            if image_path is None:
                continue
            assert image_path and os.path.exists(image_path), "image_path not found"
            pairs.append((query, {"image": image_path}))
            valid_results.append(result)

        if not pairs:
            return results

        scores = reranker.predict(pairs, convert_to_numpy=True, show_progress_bar=False)

        for result, score in zip(valid_results, scores):
            result.score = float(score)

        reranked = valid_results
        remaining = results[num_candidates:]
        reranked.sort(key=lambda x: x.score, reverse=True)

        return reranked + remaining

    # ---- warmup (untimed) ----
    print(f"[latency] running {NUM_WARMUP} warmup queries (untimed)...")
    warmup_queries = sampled_queries[:NUM_WARMUP] if len(sampled_queries) >= NUM_WARMUP else sampled_queries
    for q in warmup_queries:
        r = clip_search(client, COLLECTION, q, top_k=TOP_K)
        rerank_results(q, r, num_candidates=RERANK_NUM_CANDIDATES)
    sync()
    print("[latency] warmup done, starting measurement")

    # ---- timed runs ----
    rows = []

    for i, query in enumerate(sampled_queries):
        sync()
        t0 = time.perf_counter()
        clip_results = clip_search(client, COLLECTION, query, top_k=TOP_K)
        sync()
        t1 = time.perf_counter()
        rerank_results(query, clip_results, num_candidates=RERANK_NUM_CANDIDATES)
        sync()
        t2 = time.perf_counter()

        clip_ms = (t1 - t0) * 1000
        rerank_only_ms = (t2 - t1) * 1000
        total_ms = (t2 - t0) * 1000

        rows.append({
            "query": query,
            "clip_ms": clip_ms,
            "rerank_only_ms": rerank_only_ms,
            "total_ms": total_ms,
        })

        if (i + 1) % 20 == 0:
            print(f"[latency] progress {i + 1}/{len(sampled_queries)}")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(LATENCY_OUTPUT_PATH, index=False)
    volume.commit()

    # ---- summary ----
    def summarize(series, label):
        arr = series.to_numpy()
        return {
            "system": label,
            "mean_ms": float(np.mean(arr)),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "min_ms": float(np.min(arr)),
            "max_ms": float(np.max(arr)),
            "qps_serial": float(1000.0 / np.mean(arr)),  # naive serial throughput estimate
        }

    summary_rows = [
        summarize(results_df["clip_ms"], "CLIP only"),
        summarize(results_df["total_ms"], "CLIP + Reranker"),
    ]
    summary_df = pd.DataFrame(summary_rows).set_index("system")

    reranker_overhead_ms = summary_df.loc["CLIP + Reranker", "mean_ms"] - summary_df.loc["CLIP only", "mean_ms"]
    reranker_overhead_pct = reranker_overhead_ms / summary_df.loc["CLIP only", "mean_ms"] * 100

    summary_df["reranker_overhead_ms"] = [None, round(reranker_overhead_ms, 4)]
    summary_df["reranker_overhead_pct"] = [None, round(reranker_overhead_pct, 2)]

    summary_df.to_csv(LATENCY_SUMMARY_PATH)
    volume.commit()

    print(f"\n=== Latency summary (n={len(results_df)} queries, device={device}) ===")
    print(summary_df.to_string(float_format=lambda x: f"{x:.2f}"))

    print(f"\n[latency] reranker adds ~{reranker_overhead_ms:.2f} ms mean latency per query "
          f"({reranker_overhead_pct:.1f}% over CLIP-only)")

    print(f"\n[latency] per-query results saved -> {LATENCY_OUTPUT_PATH}")
    print(f"[latency] summary saved -> {LATENCY_SUMMARY_PATH}")

    return summary_df.to_dict(orient="index")


@app.local_entrypoint()
def main(num_queries: int = 100, seed: int = 42):
    result = measure_latency.remote(num_queries=num_queries, seed=seed)
    print(result)