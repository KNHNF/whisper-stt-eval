# Rescore CER from saved ref/hyp columns using the fixed normalize().
# Writes a NEW file; the original result CSVs are not touched.
# python -m src.evaluation.rescore_cer
import os
import pandas as pd
from src.evaluation.cer_utils import compute_cer

RUNS = ["tiny_baseline", "tiny_improved", "small_baseline", "small_improved"]
OUT = "data/evaluation_results_rescored/cer_side_by_side.csv"

rows = []
for r in RUNS:
    d = pd.read_csv(f"data/evaluation_results/{r}_results.csv")
    new = [compute_cer(a, str(b)) for a, b in zip(d["ref"], d["hyp"])]
    rows.append({"run": r, "n": len(d), "cer_reported": round(d["cer"].mean(), 4),
                 "cer_rescored_fixed_normalize": round(sum(new) / len(new), 4)})
os.makedirs(os.path.dirname(OUT), exist_ok=True)
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(out.to_string(index=False))
