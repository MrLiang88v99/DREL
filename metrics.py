"""Compute top-label ECE, selective accuracy, AURC and detection AUROC."""

from pathlib import Path
import csv
import numpy as np


def auroc(negative, positive):
    # Empirical positive > negative probability, with half credit for ties.
    a = np.sort(negative)
    return (
        50
        * (a.searchsorted(positive, "left") + a.searchsorted(positive, "right")).mean()
        / len(a)
    )


def measure(path):
    with np.load(path, allow_pickle=False) as data:
        y, ids = data["y"], data["test"]
        for j, c in enumerate(data["protocol"]):
            a = data["alpha"][j].astype(float)
            u = data["u"][j].astype(float)
            conf = a.max(1) / a.sum(1)
            good = data["pred"][j] == y
            order = np.lexsort((ids, u))
            risk = (~good[order]).cumsum() / np.arange(1, len(y) + 1)
            bins = np.minimum(14, (conf * 15).astype(int))
            ece = np.abs(
                np.bincount(bins, weights=good.astype(float) - conf, minlength=15)
            ).sum() / len(y)
            row = dict(
                dataset=path.parent.name,
                seed=int(path.stem),
                condition=str(c),
                n=len(y),
                acc=100 * good.mean(),
                mean_u=u.mean(),
                auroc=auroc(data["u"][0].astype(float), u) if j else None,
                ece15=ece,
                aurc=risk.mean(),
            )
            for level in [90, 80, 70]:
                n = len(y) * level // 100
                row["acc" + str(level)] = 100 * good[order[:n]].mean() if n else None
            yield row


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    rows = [row for p in sorted(root.glob("*/*.npz")) for row in measure(p)]
    if not rows:
        raise FileNotFoundError(f"No predictions under {root}")
    write(root / "runs.csv", rows)
    output = []
    for ds, c in dict.fromkeys((x["dataset"], x["condition"]) for x in rows):
        group = [x for x in rows if x["dataset"] == ds and x["condition"] == c]
        stats = dict(dataset=ds, condition=c, splits=len(group))
        for name in list(rows[0])[4:]:
            vals = [x[name] for x in group if x[name] is not None]
            stats[name + "_mean"] = np.mean(vals) if vals else None
            stats[name + "_std"] = np.std(vals, ddof=1) if len(vals) > 1 else None
        output.append(stats)
        print(
            ds,
            c,
            "ACC (%)",
            round(stats["acc_mean"], 3),
            "AUROC (%)",
            round(stats["auroc_mean"], 3) if c != "clean" else "-",
        )
    write(root / "summary.csv", output)


if __name__ == "__main__":
    import sys

    summarize(Path(sys.argv[1]))
