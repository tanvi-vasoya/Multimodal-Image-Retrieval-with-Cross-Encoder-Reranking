import os
import torch
import pickle as pkl
import pandas as pd

from transformers import AutoProcessor, CLIPModel
from sentence_transformers import CrossEncoder

from qdrant_client import QdrantClient

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Union, Any

MODEL_NAME = "openai/clip-vit-base-patch32"
RERANKER_MODEL_NAME = "Qwen/Qwen3-VL-Reranker-2B"
QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API = os.environ.get("QDRANT_API")

if not QDRANT_URL or not QDRANT_API:
    raise ValueError("Set QDRANT_URL and QDRANT_API environment variables.")
client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API,
    timeout = 300
)
COLLECTION = "images"

IMAGE_DIR = "/mnt/c/Code/personal_projects/multimodal-search-engine/data/images/small"

# with open("image_id_to_payload.pkl", "rb") as f:
#     image_id_to_payload = pkl.load(f)

df = pd.read_csv("data/images/metadata/images.csv.gz")
# image_path_lookup = dict(zip(df.image_id, df.path))
image_path_lookup = {
    image_id: os.path.join(IMAGE_DIR, path)
    for image_id, path in zip(df.image_id, df.path)
}

device = "cuda" if torch.cuda.is_available() else "cpu"

_clip_model = None
_clip_processor = None
_reranker = None

def get_clip():
    global _clip_model, _clip_processor

    if _clip_model is None:
        _clip_model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
        _clip_processor = AutoProcessor.from_pretrained(MODEL_NAME)

    return _clip_model, _clip_processor


def get_reranker():
    global _reranker

    if _reranker is None:
        _reranker = CrossEncoder(
            RERANKER_MODEL_NAME,
            device=device,
        )

    return _reranker

def clip_search(
    client,
    collection_name: str,
    query: str,
    top_k: int = 100,
):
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

def rerank_results(
    query: str,
    results,
    num_candidates: int = 20
):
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
        # image_path = os.path.join(IMAGE_DIR, image_path)
        assert image_path and os.path.exists(image_path), "image_path not found"
        # if image_path is None or not os.path.exists(image_path):
        #     continue
        pairs.append(
    (
        query,
        {
            "image": image_path,
        },
    )
)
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

    reranked = valid_results
    remaining = results[num_candidates:]

    reranked.sort(key=lambda x: x.score, reverse=True)

    return reranked + remaining

app = FastAPI(
    title="Multimodal Search Engine",
    description="A search engine that supports text and image queries.",
    version="0.1.0",
)

class SearchRequest(BaseModel):
    query: str = Field(..., description="The search query string")

class SearchResult(BaseModel):
    id: Union[int, str]
    score: float
    payload: Union[dict, Any]

class SearchResponse(BaseModel):
    query: str
    top_k: int
    results: list[SearchResult]

@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    results = clip_search(
        client=client,
        collection_name=COLLECTION,
        query=request.query,
    )

    try:
        results = rerank_results(
            query=request.query,
            results=results,
        )
    except Exception as e:
        print(f"Reranking failed: {e}")

    return SearchResponse(
        query=request.query,
        top_k=len(results),
        results=[
            SearchResult(
                id=result.id,
                score=result.score,
                payload=result.payload,
            )
            for result in results
        ],
    )

