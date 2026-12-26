"""Convert the public feature files or generate a tiny synthetic pipeline check."""

from pathlib import Path
import argparse, hashlib, json
import numpy as np

catalog = json.loads(
    Path(__file__).with_name("datasets.json").read_text(encoding="utf-8")
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_mat(path, spec):
    import scipy.io
    from scipy.sparse import issparse

    if sha(path) != spec["source_sha256"]:
        raise ValueError(
            f"Unexpected source hash for {path}. See datasets.json for the exact release."
        )
    mat = scipy.io.loadmat(path)
    labels, y = np.unique(mat.get("gt", mat.get("Y")).ravel(), return_inverse=True)
    y = y.ravel()
    views = [v.toarray() if issparse(v) else v for v in mat["X"].ravel()]
    views = [v if len(v) == len(y) else v.T for v in views]
    views.sort(key=lambda x: spec["dims"].index(x.shape[1]))
    if (
        [x.shape[1] for x in views] != spec["dims"]
        or list(labels) != spec["labels"]
        or len(y) != spec["original_n"]
    ):
        raise ValueError(f"Unexpected view layout or labels in {path}.")
    return y, views


def synthetic():
    rng = np.random.default_rng(43)
    y = np.repeat(np.arange(4), 40)
    z = np.eye(4)[y]
    return y, [
        z @ rng.normal(size=(4, d)) + rng.normal(scale=0.28, size=(len(y), d))
        for d in (12, 18, 24)
    ]


def convert(out, ds, y, views):
    y = np.asarray(y, dtype=np.int64)
    xs = [np.ascontiguousarray(x, dtype=np.float32) for x in views]
    if len(xs) < 2 or any(
        len(x) != len(y) or x.ndim != 2 or not np.isfinite(x).all() for x in xs
    ):
        raise ValueError("Invalid views")
    groups = {}
    for i, row in enumerate(np.hstack(xs)):
        groups.setdefault(row.tobytes(), []).append(i)
    keep = np.ones(len(y), bool)
    for ids in groups.values():
        if len(ids) > 1:
            drop = ids[1:] if len(set(y[ids])) == 1 else ids
            keep[drop] = False
    removed = np.flatnonzero(~keep).tolist()
    if ds in catalog and removed != catalog[ds]["removed_zero_based"]:
        raise ValueError("Different duplicate rows")
    file = out / (ds + ".npz")
    if file.exists():
        raise FileExistsError(file)
    np.savez_compressed(file, y=y[keep], **{f"v{i}": x[keep] for i, x in enumerate(xs)})
    print(ds, int(keep.sum()), "rows,", len(views), "views")
    return dict(
        catalog.get(ds, {}),
        n=int(keep.sum()),
        k=int(y.max() + 1),
        dims=[x.shape[1] for x in xs],
        removed_zero_based=removed,
        npz_sha256=sha(file),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--raw", type=Path, help="Folder of the original .mat files")
    g.add_argument(
        "--demo", action="store_true", help="Make a synthetic dataset named Demo"
    )
    p.add_argument("--sets", nargs="+", choices=list(catalog), default=list(catalog))
    p.add_argument("--out", type=Path, default=Path("data"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "sources.json"
    index = json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else {}
    for ds in ["Demo"] if a.demo else a.sets:
        data = (
            synthetic()
            if a.demo
            else read_mat(a.raw / catalog[ds]["local"], catalog[ds])
        )
        index[ds] = convert(a.out, ds, *data)
        manifest.write_text(json.dumps(index, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
