
import os
import modal

app = modal.App("abo-eval-build-pool")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "sentence-transformers",
        "qdrant-client",
        "pandas",
        "pillow",
        "einops",
        "sentence-transformers[image]"
    )
)

# This must match the volume you're currently uploading images to.
volume = modal.Volume.from_name("abo-images", create_if_missing=False)

VOLUME_PATH = "/vol"
IMAGE_DIR = f"{VOLUME_PATH}/images/small"
METADATA_PATH = f"{VOLUME_PATH}/images/metadata/images.csv.gz"
BENCHMARK_PATH = f"{VOLUME_PATH}/benchmark_queries.csv"
POOL_OUTPUT_PATH = f"{VOLUME_PATH}/pool.csv"
POOL_PARTIAL_PATH = f"{VOLUME_PATH}/pool_partial.csv"

MODEL_NAME = "openai/clip-vit-base-patch32"
RERANKER_MODEL_NAME = "Qwen/Qwen3-VL-Reranker-2B"
COLLECTION = "images"
QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API = os.environ.get("QDRANT_API")

TOP_K = 100                 # CLIP retrieval depth
RERANK_CANDIDATES = 100     # how many of the top-K get reranked (100 = all of them)
CHECKPOINT_EVERY = 10       # queries between partial-save checkpoints

QUERY_TYPES = ["basic", "attribute", "natural"]


# --------------------------------------------------------------------------
# Modal function
# --------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="A10G",
    volumes={VOLUME_PATH: volume},
    timeout=6 * 60 * 60,  # 6h ceiling, adjust once you know per-query latency
)

def build_pool():
    import pandas as pd
    import torch
    from transformers import AutoProcessor, CLIPModel
    from sentence_transformers import CrossEncoder
    from qdrant_client import QdrantClient

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[build_pool] device={device}")

    RESUME_FROM = 1280

    for p in (METADATA_PATH, BENCHMARK_PATH):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Expected file not found on volume: {p}")

    image_path_lookup = {}
    meta_df = pd.read_csv(METADATA_PATH)

    for image_id, path in zip(meta_df.image_id, meta_df.path):
        image_path_lookup[image_id] = os.path.join(IMAGE_DIR, path)

    print(f"[build_pool] loaded {len(image_path_lookup)} image paths")

    benchmark = pd.read_csv(BENCHMARK_PATH)

    required_cols = {"image_id", "basic", "attribute", "natural"}
    missing = required_cols - set(benchmark.columns)
    if missing:
        raise ValueError(f"benchmark missing columns: {missing}")

    print(f"[build_pool] loaded benchmark with {len(benchmark)} rows")

    if not QDRANT_URL or not QDRANT_API:
        raise ValueError("Set QDRANT_URL and QDRANT_API environment variables.")

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API,
        timeout=300,
    )

    clip_model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
    clip_processor = AutoProcessor.from_pretrained(MODEL_NAME)

    reranker = CrossEncoder(RERANKER_MODEL_NAME, device=device)

    def clip_search(query, top_k=TOP_K):
        inputs = clip_processor(
            text=[query],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = clip_model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                return_dict=True,
            )

            embeddings = clip_model.text_projection(outputs.pooler_output)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)

        vector = embeddings.squeeze(0).cpu().numpy().tolist()

        return client.query_points(
            collection_name=COLLECTION,
            query=vector,
            limit=TOP_K,
        ).points

    def rerank(query, results):
        if not results:
            return results

        pairs = []
        valid_results = []

        for result in results[:RERANK_CANDIDATES]:
            payload = result.payload or {}

            candidate_id = payload.get("image_id")
            candidate_path = image_path_lookup.get(candidate_id)

            if candidate_path is None:
                continue

            if not os.path.exists(candidate_path):
                continue

            pairs.append((query, {"image": candidate_path}))
            valid_results.append(result)

        if not pairs:
            return results

        scores = reranker.predict(
            pairs,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        for result, score in zip(valid_results, scores):
            result.score = float(score)

        valid_results.sort(key=lambda x: x.score, reverse=True)

        return valid_results + results[RERANK_CANDIDATES:]

    if os.path.exists(POOL_PARTIAL_PATH):
        rows = pd.read_csv(POOL_PARTIAL_PATH).to_dict("records")
        print(f"Loaded {len(rows)} existing pool rows.")
    else:
        rows = []

    failed = []

    total = len(benchmark) * len(QUERY_TYPES)
    done = 0

    print(f"Skipping first {RESUME_FROM} completed queries...")

    for _, row in benchmark.iterrows():

        gt_image = row["image_id"]

        for qtype in QUERY_TYPES:

            query_text = row[qtype]

            if not isinstance(query_text, str) or not query_text.strip():
                done += 1
                continue

            if done < RESUME_FROM:
                done += 1
                continue

            try:
                clip_results = clip_search(query_text)
                final_results = rerank(query_text, clip_results)

            except Exception as e:

                print(
                    f"[ERROR] gt_image={gt_image} "
                    f"qtype={qtype} "
                    f"{e}"
                )

                failed.append(
                    {
                        "gt_image": gt_image,
                        "query_type": qtype,
                        "query": query_text,
                        "error": str(e),
                    }
                )

                done += 1
                continue

            seen = set()

            for result in final_results:

                payload = result.payload or {}

                candidate = payload.get("image_id")

                if candidate is None:
                    continue

                if candidate in seen:
                    continue

                seen.add(candidate)

                rows.append(
                    {
                        "query": query_text,
                        "gt_image": gt_image,
                        "candidate_image": candidate,
                        "candidate_path": image_path_lookup.get(candidate),
                    }
                )

            done += 1

            if done % CHECKPOINT_EVERY == 0:

                print(f"[build_pool] progress {done}/{total}")

                pd.DataFrame(rows).to_csv(
                    POOL_PARTIAL_PATH,
                    index=False,
                )

                volume.commit()

    pool_df = pd.DataFrame(rows)

    pool_df.to_csv(
        POOL_OUTPUT_PATH,
        index=False,
    )

    if failed:
        pd.DataFrame(failed).to_csv(
            f"{VOLUME_PATH}/failed_rows.csv",
            index=False,
        )

    volume.commit()

    print(f"[build_pool] done: {len(pool_df)} rows")

    return {
        "rows": len(pool_df),
        "failed": len(failed),
    }

@app.local_entrypoint()
def main():
    call = build_pool.spawn()
    print(call.object_id)

    import time
    for i in range(30):
        time.sleep(30 * 60)   # 30 minutes