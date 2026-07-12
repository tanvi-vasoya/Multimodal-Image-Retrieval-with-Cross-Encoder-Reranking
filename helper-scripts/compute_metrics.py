"""
compute_metrics.py

Metrics computed per query, then averaged:
    Precision@K, Recall@K, nDCG@K   for each K in --k-values
    MRR   (reciprocal rank of the first relevant hit)
    MAP   (average precision, using the full judged depth per query)

IMPORTANT CAVEAT — read before trusting Recall@K:
Because judgements.csv only contains judgments for the top-25 (or whatever
MAX_CANDIDATES_PER_QUERY was set to) candidates *by rerank score*, "Recall@K"
here is recall relative to the relevant items found WITHIN THE JUDGED POOL,
not recall against the full ~400k-image corpus. This is standard for
pooling-based IR eval (TREC-style), but it means Recall@K will look
optimistic if the true relevant set has members outside the judged pool.
Precision@K, MRR, and nDCG@K are not affected by this the same way, since
they only look at what actually got retrieved in the top-K.

RANKING SOURCE — how "rank" is determined:
judgements.csv itself doesn't store an explicit rank column. This script
determines each candidate's rank in one of two ways:

  1. If --pool is provided, rank is reconstructed authoritatively from
     pool.csv's row order per query (which build_pool.py wrote in
     descending rerank-score order). This is the safer option.

  2. If --pool is NOT provided, rank falls back to judgements.csv's own row
     order per query (cumcount within each query group). This works AS LONG
     AS you haven't manually resorted/shuffled judgements.csv — the judge.py
     pipeline preserves pool.csv's row order end to end, so this holds for
     an unmodified file.

Usage:
    python compute_metrics.py \\
        --judgements judgements.csv \\
        --pool pool.csv \\
        --benchmark benchmark.csv \\
        --k-values 5 10 20 \\
        --relevance-threshold 1 \\
        --out per_query_metrics.csv
"""

import argparse

import numpy as np
import pandas as pd


# Rank reconstruction
def attach_rank_from_pool(judgements_df: pd.DataFrame, pool_df: pd.DataFrame) -> pd.DataFrame:
    """Authoritative rank, derived from pool.csv's original row order per query."""
    pool_df = pool_df.drop_duplicates(subset=["query", "candidate_image"]).reset_index(drop=True)
    pool_df["rank"] = pool_df.groupby("query", sort=False).cumcount() + 1

    rank_lookup = pool_df.set_index(["query", "candidate_image"])["rank"]

    df = judgements_df.copy()
    df["rank"] = df.set_index(["query", "candidate_image"]).index.map(rank_lookup)

    missing = df["rank"].isna().sum()
    if missing:
        print(f"[warn] {missing} judged rows had no matching (query, candidate_image) in pool.csv; dropping them")
        df = df.dropna(subset=["rank"])

    df["rank"] = df["rank"].astype(int)
    return df


def attach_rank_from_file_order(judgements_df: pd.DataFrame) -> pd.DataFrame:
    """Fallback: assume judgements.csv row order per query == rerank order."""
    df = judgements_df.copy()
    df["rank"] = df.groupby("query", sort=False).cumcount() + 1
    return df


# --------------------------------------------------------------------------
# Metric primitives
# --------------------------------------------------------------------------

def dcg(relevances) -> float:
    relevances = np.asarray(relevances, dtype=float)
    ranks = np.arange(1, len(relevances) + 1)
    gains = (2.0 ** relevances) - 1.0
    discounts = np.log2(ranks + 1)
    return float(np.sum(gains / discounts))


def ndcg_at_k(relevances_in_rank_order, k: int) -> float:
    actual = list(relevances_in_rank_order)[:k]
    ideal = sorted(relevances_in_rank_order, reverse=True)[:k]
    idcg = dcg(ideal)
    if idcg == 0:
        return 0.0
    return dcg(actual) / idcg


def average_precision(relevant_flags) -> float:
    """Standard AP: sum(precision@k * rel(k)) / total_relevant, over full judged depth."""
    relevant_flags = np.asarray(relevant_flags)
    total_relevant = relevant_flags.sum()
    if total_relevant == 0:
        return 0.0
    ranks = np.arange(1, len(relevant_flags) + 1)
    cum_relevant = np.cumsum(relevant_flags)
    precision_at_each_rank = cum_relevant / ranks
    ap = np.sum(precision_at_each_rank * relevant_flags) / total_relevant
    return float(ap)


def reciprocal_rank(relevant_flags) -> float:
    relevant_flags = np.asarray(relevant_flags)
    hit_positions = np.where(relevant_flags == 1)[0]
    if len(hit_positions) == 0:
        return 0.0
    return 1.0 / (hit_positions[0] + 1)


# --------------------------------------------------------------------------
# Per-query / aggregate computation
# --------------------------------------------------------------------------

def compute_query_metrics(group: pd.DataFrame, k_values, relevance_threshold: int) -> dict:
    group = group.sort_values("rank")
    relevances = group["relevance"].astype(float).to_numpy()
    relevant_flags = (relevances >= relevance_threshold).astype(int)

    total_relevant_in_pool = int(relevant_flags.sum())

    metrics = {
        "num_judged": len(group),
        "num_relevant_in_pool": total_relevant_in_pool,
        "mrr": reciprocal_rank(relevant_flags),
        "map": average_precision(relevant_flags),
    }

    for k in k_values:
        top_k_flags = relevant_flags[:k]
        precision_k = float(top_k_flags.sum() / k) if k > 0 else 0.0
        recall_k = (
            float(top_k_flags.sum() / total_relevant_in_pool)
            if total_relevant_in_pool > 0
            else 0.0
        )
        ndcg_k = ndcg_at_k(relevances, k)

        metrics[f"precision@{k}"] = precision_k
        metrics[f"recall@{k}"] = recall_k
        metrics[f"ndcg@{k}"] = ndcg_k

    return metrics


def build_query_type_lookup(benchmark_df: pd.DataFrame) -> dict:
    """Maps exact query string -> which benchmark column it came from (basic/attribute/natural)."""
    lookup = {}
    for _, row in benchmark_df.iterrows():
        for qtype in ("basic", "attribute", "natural"):
            q = row.get(qtype)
            if isinstance(q, str) and q.strip():
                lookup[q] = qtype
    return lookup


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Compute IR metrics from judgements.csv")
    parser.add_argument("--judgements", required=True, help="Path to judgements.csv")
    parser.add_argument("--pool", default=None, help="Path to pool.csv (recommended, for authoritative rank)")
    parser.add_argument("--benchmark", default=None, help="Path to benchmark.csv (optional, enables per-query-type breakdown)")
    parser.add_argument("--k-values", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--relevance-threshold", type=int, default=1, help="Min relevance score counted as 'relevant' (default: 1)")
    parser.add_argument("--out", default="per_query_metrics.csv", help="Where to save per-query metrics")
    args = parser.parse_args()

    judgements_df = pd.read_csv(args.judgements)

    before = len(judgements_df)
    judgements_df = judgements_df.dropna(subset=["relevance"])
    dropped = before - len(judgements_df)
    if dropped:
        print(f"[info] dropped {dropped} rows with missing/unparseable relevance (out of {before})")

    if args.pool:
        pool_df = pd.read_csv(args.pool)
        judgements_df = attach_rank_from_pool(judgements_df, pool_df)
        print("[info] rank reconstructed from pool.csv (authoritative)")
    else:
        judgements_df = attach_rank_from_file_order(judgements_df)
        print("[warn] no --pool provided; rank inferred from judgements.csv row order. "
              "Pass --pool pool.csv if you're not fully confident row order is intact.")

    max_k = max(args.k_values)
    max_available_rank = judgements_df.groupby("query")["rank"].max().min()
    if max_available_rank < max_k:
        print(f"[warn] some queries have fewer than {max_k} judged candidates "
              f"(min available: {max_available_rank}) — metrics at K > available depth "
              f"will be computed over whatever was judged.")

    # ---- per-query metrics ----
    per_query_rows = []
    for query, group in judgements_df.groupby("query", sort=False):
        row = {"query": query}
        row.update(compute_query_metrics(group, args.k_values, args.relevance_threshold))
        per_query_rows.append(row)

    per_query_df = pd.DataFrame(per_query_rows)

    # ---- optional query-type breakdown ----
    if args.benchmark:
        benchmark_df = pd.read_csv(args.benchmark)
        query_type_lookup = build_query_type_lookup(benchmark_df)
        per_query_df["query_type"] = per_query_df["query"].map(query_type_lookup)
        unmatched = per_query_df["query_type"].isna().sum()
        if unmatched:
            print(f"[warn] {unmatched} queries in judgements.csv did not match any benchmark.csv query column")

    per_query_df.to_csv(args.out, index=False)
    print(f"[info] per-query metrics saved -> {args.out}")

    # ---- aggregate ----
    metric_cols = [c for c in per_query_df.columns if c not in ("query", "query_type", "num_judged", "num_relevant_in_pool")]

    system_label = args.pool if args.pool else args.judgements
    print(f"\n=== Overall metrics — ranked using: {system_label} (mean across all queries) ===")
    overall = per_query_df[metric_cols].mean().sort_index()
    print(overall.to_string(float_format=lambda x: f"{x:.4f}"))

    if args.benchmark and "query_type" in per_query_df.columns:
        print("\n=== Breakdown by query type ===")
        by_type = per_query_df.groupby("query_type")[metric_cols].mean().sort_index()
        print(by_type.to_string(float_format=lambda x: f"{x:.4f}"))

    n_queries = per_query_df["query"].nunique()
    print(f"\n[info] computed over {n_queries} queries, "
          f"{per_query_df['num_judged'].sum()} total judged (query, candidate) pairs")


if __name__ == "__main__":
    main()