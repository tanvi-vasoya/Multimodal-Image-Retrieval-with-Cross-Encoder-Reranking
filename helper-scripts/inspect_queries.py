import pandas as pd

benchmark_df = pd.read_csv("benchmark_queries.csv")

print("Total benchmark rows:", len(benchmark_df))
print()

# 1. NaN/missing cells per column
print("Missing (NaN) counts per query type:")
print(benchmark_df[["basic", "attribute", "natural"]].isna().sum())
print()

# 2. Non-null counts + within-column duplicates
print("Per-column: total non-null vs unique")
for col in ["basic", "attribute", "natural"]:
    vals = benchmark_df[col].dropna()
    dupes = len(vals) - vals.nunique()
    print(f"  {col}: {len(vals)} non-null, {vals.nunique()} unique, {dupes} duplicate(s) within column")
print()

# 3. Overall unique across all three columns combined
all_vals = pd.concat([benchmark_df["basic"], benchmark_df["attribute"], benchmark_df["natural"]]).dropna()
print("Total non-null query strings (all columns):", len(all_vals))
print("Unique query strings overall:", all_vals.nunique())
print("Total duplicates (within + cross-column):", len(all_vals) - all_vals.nunique())