from pathlib import Path
import csv
import math


def main():
    csv_path = Path("results") / "hard_cases_train_v1_detailed.csv"
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)

    n = len(rows)
    k = int(math.ceil(0.2 * n))
    top = rows[:k]

    out_path = Path("splits") / "hard_train_v1_top20.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in top:
            f.write(row["token"] + "\n")

    print("N train:", n, "K hard:", k)
    print("Wrote:", out_path)


if __name__ == "__main__":
    main()
