import os
import pickle as pkl
from pathlib import Path

import pandas as pd
from tqdm import tqdm
import uuid
import time

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

COLLECTION_NAME = "images"

EMBEDDING_DIM = 512      
BATCH_SIZE = 256
QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API = os.environ.get("QDRANT_API")

if not QDRANT_URL or not QDRANT_API:
    raise ValueError("Set QDRANT_URL and QDRANT_API environment variables.")

embedding_dir = Path("data/clip_embeddings")

with open("data/image_id_to_payload.pkl", "rb") as f:
    image_id_to_payload = pkl.load(f)

df = pd.read_csv("data/images/metadata/images.csv.gz")
df = df.set_index("path")

from qdrant_client import QdrantClient

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API,
    timeout = 300
)

# client.delete_collection("images") #! REMOVE THIS LINE

collections = [
    c.name
    for c in client.get_collections().collections
]

if COLLECTION_NAME not in collections:

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE,
        ),
    )


def safe_upsert(client, points, retries=5):
    for i in range(retries):
        try:
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
                wait=False,
            )
            return
        except ResponseHandlingException as e:
            wait = 2 ** i  # exponential backoff
            print(f"Upsert failed (attempt {i+1}/{retries}), retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("Upsert failed after retries")

points = []

total_uploaded = 0
total_skipped = 0

for pkl_file in sorted(embedding_dir.glob("batch_*.pkl")):

    print(f"Processing {pkl_file.name}")

    with open(pkl_file, "rb") as f:
        batch = pkl.load(f)

    image_paths = [
        p.replace("images/small/", "")
        for p in batch["paths"]
    ]

    metadata = (
        df.loc[df.index.intersection(image_paths)]
        .reset_index()
    )

    path_to_image_id = dict(
        zip(metadata["path"], metadata["image_id"])
    )

    for path, embedding in zip(image_paths, batch["embeddings"]):

        image_id = path_to_image_id.get(path)

        if image_id is None:
            total_skipped += 1
            continue

        payload = image_id_to_payload.get(image_id)

        if payload is None:
            total_skipped += 1
            continue

        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, image_id))

        points.append(

            PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload=payload,
            )

        )

        if len(points) >= BATCH_SIZE:

            safe_upsert(client, points)

            total_uploaded += len(points)
            points.clear()

if points:

    safe_upsert(client, points)

    total_uploaded += len(points)

print(f"Uploaded : {total_uploaded:,}")
print(f"Skipped  : {total_skipped:,}")
print("Done.")