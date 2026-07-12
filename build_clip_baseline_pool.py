
import argparse
import os

import pandas as pd
import torch
from transformers import AutoProcessor, CLIPModel
from qdrant_client import QdrantClient
from tqdm import tqdm

MODEL_NAME = "openai/clip-vit-base-patch32"
COLLECTION = "images"
DEFAULT_TOP_K = 100  # should be >= judged pool depth per query (25) to guarantee full coverage


def clip_search(client, model, processor, device, query: str, top_k: int):
    inputs = processor(text=[query], return_tensors="pt", padding=True, truncation=True)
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

    # Qdrant returns points sorted by score descending — this IS the raw CLIP rank order.
    return client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=top_k,
    ).points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judgements", required=True, help="Path to judgements.csv")
    parser.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL"), help="Defaults to $QDRANT_URL")
    parser.add_argument("--qdrant-api-key", default=os.environ.get("QDRANT_API"), help="Defaults to $QDRANT_API")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--out", default="clip_pool.csv")
    args = parser.parse_args()

    if not args.qdrant_url or not args.qdrant_api_key:
        raise SystemExit("Qdrant URL/API key required: pass --qdrant-url/--qdrant-api-key or set "
                          "QDRANT_URL/QDRANT_API env vars.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device={device}")

    judgements_df = pd.read_csv(args.judgements)
    judgements_df = judgements_df.dropna(subset=["relevance"])

    # candidate_path per (query, candidate_image), reused straight from judgements.csv
    path_lookup = judgements_df.set_index(["query", "candidate_image"])["candidate_path"].to_dict()

    # the judged candidate set per query — this defines what's allowed into clip_pool.csv
    judged_by_query = judgements_df.groupby("query")["candidate_image"].apply(set).to_dict()
    print(f"[info] {len(judged_by_query)} unique queries to re-rank by raw CLIP score")

    client = QdrantClient(url=args.qdrant_url, api_key=args.qdrant_api_key, timeout=300)
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    rows = []
    total_missing = 0

    for i, (query, judged_candidates) in tqdm(enumerate(judged_by_query.items()), total=len(judged_by_query)):
        points = clip_search(client, model, processor, device, query, args.top_k)

        found = set()
        for point in points:
            payload = point.payload or {}
            candidate_image = payload.get("image_id")
            if candidate_image in judged_candidates:
                found.add(candidate_image)
                rows.append({
                    "query": query,
                    "gt_image": None,  # not used by compute_metrics.py, kept for schema parity with pool.csv
                    "candidate_image": candidate_image,
                    "candidate_path": path_lookup.get((query, candidate_image)),
                })

        missing = judged_candidates - found
        if missing:
            total_missing += len(missing)
            print(f"[warn] query={query!r}: {len(missing)} judged candidate(s) not found in CLIP "
                  f"top-{args.top_k} — excluded from clip_pool.csv. If this happens a lot, raise --top-k.")

        if (i + 1) % 100 == 0:
            print(f"[info] progress {i + 1}/{len(judged_by_query)}")

    clip_pool_df = pd.DataFrame(rows)
    clip_pool_df.to_csv(args.out, index=False)

    print(f"[info] done: {len(clip_pool_df)} rows -> {args.out}")
    if total_missing:
        print(f"[warn] {total_missing} total judged candidates were not recoverable via CLIP "
              f"top-{args.top_k} and were excluded from the baseline pool.")


if __name__ == "__main__":
    main()