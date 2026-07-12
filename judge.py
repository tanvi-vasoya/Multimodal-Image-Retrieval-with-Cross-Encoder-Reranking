
import json
import os
import re

import modal

from prompts import JUDGE_SYSTEM_PROMPT, build_judge_user_prompt

# --------------------------------------------------------------------------
# App / image / volume setup
# --------------------------------------------------------------------------

app = modal.App("abo-eval-judge")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "qwen-vl-utils",
        "pillow",
        "pandas",
        "tqdm",
        "torchvision"
    )
    .add_local_python_source("prompts")
)

# Must match the volume used in build_pool.py.
volume = modal.Volume.from_name("abo-images", create_if_missing=False)

VOLUME_PATH = "/vol"
POOL_PATH = f"{VOLUME_PATH}/pool.csv"
JUDGEMENTS_OUTPUT_PATH = f"{VOLUME_PATH}/judgements.csv"
JUDGEMENTS_PARTIAL_PATH = f"{VOLUME_PATH}/judgements_partial.csv"
FAILED_ROWS_PATH = f"{VOLUME_PATH}/failed_judge_rows.csv"

JUDGE_MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"

MAX_NEW_TOKENS = 128
CHECKPOINT_EVERY = 25

MAX_CANDIDATES_PER_QUERY = 25


# --------------------------------------------------------------------------
# Modal function
# --------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="A10G",
    volumes={VOLUME_PATH: volume},
    timeout=8 * 60 * 60,  # 8h ceiling — judging is the slower stage, adjust after a test run
)
def judge(limit: int = 0):
    import pandas as pd
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    from tqdm import tqdm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[judge] device={device}")

    if not os.path.exists(POOL_PATH):
        raise FileNotFoundError(f"pool.csv not found on volume at {POOL_PATH}")

    pool_df = pd.read_csv(POOL_PATH)
    required_cols = {"query", "gt_image", "candidate_image", "candidate_path"}
    missing = required_cols - set(pool_df.columns)
    if missing:
        raise ValueError(f"pool.csv is missing columns: {missing}")
    
    pool_df = (
        pool_df.groupby("query", sort=False)
        .head(MAX_CANDIDATES_PER_QUERY)
        .reset_index(drop=True)
    )
    print(f"[judge] capped to top {MAX_CANDIDATES_PER_QUERY} candidates/query -> {len(pool_df)} rows")

    # Judge every unique (query, candidate_image) pair once, even if it shows
    # up more than once in pool.csv (e.g. via different gt_images).
    pairs_df = pool_df.drop_duplicates(subset=["query", "candidate_image"]).reset_index(drop=True)

    if limit and limit > 0:
        pairs_df = pairs_df.head(limit)

    print(f"[judge] {len(pairs_df)} unique (query, candidate_image) pairs to judge")

    # ---- load model ----
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        JUDGE_MODEL_NAME,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map=device,
    )
    processor = AutoProcessor.from_pretrained(JUDGE_MODEL_NAME)

    def parse_json_response(raw_text: str):
        """Best-effort extraction of {"relevance": int, "reason": str} from model output."""
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            return None, None, "no_json_found"

        candidate = match.group(0)
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as e:
            return None, None, f"json_decode_error: {e}"

        relevance = parsed.get("relevance")
        reason = parsed.get("reason")

        if relevance not in (0, 1, 2):
            try:
                relevance = int(relevance)
                if relevance not in (0, 1, 2):
                    relevance = None
            except (TypeError, ValueError):
                relevance = None

        return relevance, reason, None

    def judge_pair(query: str, candidate_path: str):
        img = Image.open(candidate_path).convert("RGB")

        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": build_judge_user_prompt(query)},
                ],
            },
        ]

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)

        trimmed_ids = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        raw_output = processor.batch_decode(
            trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return raw_output

    # ---- main loop ----
    if os.path.exists(JUDGEMENTS_PARTIAL_PATH):
        results = pd.read_csv(JUDGEMENTS_PARTIAL_PATH).to_dict("records")
        completed = len(results)
        print(f"Loaded {completed} existing judgements.")
    else:
        results = []
        completed = 0

    if os.path.exists(FAILED_ROWS_PATH):
        previous_failed = pd.read_csv(FAILED_ROWS_PATH).to_dict("records")
    else:
        previous_failed = []

    failed = previous_failed

    for i, row in tqdm(pairs_df.iterrows(), total=len(pairs_df)):
        if i < completed:
            continue
        query = row["query"]
        candidate_image = row["candidate_image"]
        candidate_path = row["candidate_path"]

        if not isinstance(candidate_path, str) or not os.path.exists(candidate_path):
            failed.append({
                "query": query,
                "candidate_image": candidate_image,
                "candidate_path": candidate_path,
                "error": "image_path_missing",
            })
            continue

        try:
            raw_output = judge_pair(query, candidate_path)
            relevance, reason, parse_error = parse_json_response(raw_output)
        except Exception as e:
            print(f"[ERROR] query={query!r} candidate_image={candidate_image}: {e}")
            failed.append({
                "query": query,
                "candidate_image": candidate_image,
                "candidate_path": candidate_path,
                "error": str(e),
            })
            continue

        if parse_error:
            print(f"[WARN] parse failure for query={query!r} candidate_image={candidate_image}: {parse_error}")
            failed.append({
                "query": query,
                "candidate_image": candidate_image,
                "candidate_path": candidate_path,
                "error": parse_error,
            })
            # still record the raw output so nothing is silently lost
            results.append({
                "query": query,
                "candidate_image": candidate_image,
                "candidate_path": candidate_path,
                "relevance": None,
                "reason": None,
                "raw_output": raw_output,
            })
            continue

        results.append({
            "query": query,
            "candidate_image": candidate_image,
            "candidate_path": candidate_path,
            "relevance": relevance,
            "reason": reason,
            "raw_output": raw_output,
        })

        if (i + 1) % CHECKPOINT_EVERY == 0:
            print(f"[judge] progress {i + 1}/{len(pairs_df)}")
            pd.DataFrame(results).to_csv(JUDGEMENTS_PARTIAL_PATH, index=False)
            volume.commit()

    # ---- final write ----
    judgements_df = pd.DataFrame(results)
    judgements_df.to_csv(JUDGEMENTS_OUTPUT_PATH, index=False)

    if failed:
        pd.DataFrame(failed).to_csv(FAILED_ROWS_PATH, index=False)

    volume.commit()

    print(f"[judge] done: {len(judgements_df)} judgements -> {JUDGEMENTS_OUTPUT_PATH}")
    if failed:
        print(f"[judge] {len(failed)} rows failed/unparsed -> {FAILED_ROWS_PATH}")

    return {
        "judged": len(judgements_df),
        "failed": len(failed),
        "path": JUDGEMENTS_OUTPUT_PATH,
    }


@app.local_entrypoint()
def main(limit: int = 0):
    call = judge.spawn(limit=limit)
    print(call.object_id)

    import time
    time.sleep(20 * 60 * 60)