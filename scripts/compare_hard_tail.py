from pathlib import Path
import csv
import numpy as np

def load_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({
                "token": row["token"],
                "loss": float(row["loss"]),
                "entropy": float(row["entropy"]),
                "score": float(row["score"]),
            })
    return rows

def summarize(rows, k=50):
    rows = rows[: min(k, len(rows))]
    return {
        "k": len(rows),
        "loss_mean": float(np.mean([r["loss"] for r in rows])),
        "entropy_mean": float(np.mean([r["entropy"] for r in rows])),
        "score_mean": float(np.mean([r["score"] for r in rows])),
    }

def main():
    v1 = load_rows(Path("results") / "hard_cases_val_v1_detailed.csv")
    v2 = load_rows(Path("results") / "hard_cases_val_v2_detailed.csv")

    s1 = summarize(v1, k=50)
    s2 = summarize(v2, k=50)

    print("=== HARD TAIL COMPARISON (top-K) ===")
    print("v1:", s1)
    print("v2:", s2)
    print("Δ loss:", s2["loss_mean"] - s1["loss_mean"])
    print("Δ entropy:", s2["entropy_mean"] - s1["entropy_mean"])
    print("Δ score:", s2["score_mean"] - s1["score_mean"])

if __name__ == "__main__":
    main()
