"""Evaluate one or more trained checkpoints on clean and perturbed test views."""

from pathlib import Path
import argparse, os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch, numpy as np
from metrics import summarize
from relation import Relation

root = Path(__file__).resolve().parent


def heldout(y, seed):
    rng = np.random.default_rng(seed)
    groups = [[], [], []]
    for c in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == c))
        nt = max(1, round(0.2 * len(ids)))
        nv = max(1, round(0.1 * len(ids)))
        for group, part in zip(groups, [ids[nt + nv :], ids[nt : nt + nv], ids[:nt]]):
            group.extend(part)
    return [rng.permutation(q) for q in groups][-1]


def testset(xs, y, seed):
    # Labels are needed to pick test corruption donors, never as predictions' inputs.
    n = len(y)
    rng = np.random.default_rng(seed + 3000)
    v = rng.integers(len(xs), size=n)
    donor = np.empty(n, dtype=int)
    for i in np.unique(y):
        pick = y == i
        donor[pick] = rng.choice(np.flatnonzero(~pick), size=pick.sum())
    assert (y != y[donor]).all()
    noisy = []
    swap = []
    masked = []
    rm = np.random.default_rng(seed + 7000)
    changes = np.zeros(n, int)
    for j, x in enumerate(xs):
        rows = np.flatnonzero(v == j)
        eps = np.zeros(x.shape, dtype=np.float32)
        eps[rows] = rng.normal(size=(len(rows), x.shape[1]))
        noisy.append(x + 0.5 * torch.as_tensor(eps, device=x.device))
        s = x.clone()
        s[rows] = x[donor[rows]]
        swap.append(s)
        m = x.clone()
        for r in rows:
            ix = rm.choice(x.shape[1], x.shape[1] // 2, replace=False)
            m[r, ix] = 0
        changes += (m != x).sum(1).cpu().numpy()
        masked.append(m)
    return [xs, noisy, swap, masked], v, donor, changes


@torch.no_grad()
def run(dataset, seed, model_path, device, save_dir, dataset_data):
    s = Relation(model_path, device)
    assert s.dataset == dataset and s.seed == seed
    raw = [dataset_data["v" + str(i)] for i in range(len(s.dims))]
    ids = heldout(dataset_data["y"], seed)
    x = [v[ids] for v in raw]
    labeled = dataset_data["y"][ids]
    xx = s.normalize(x)
    # Apply test corruption after min-max, just as in the baseline.
    tests, v, donor, changes = testset(xx, labeled, seed)
    f, q, E = [
        torch.stack(vals) for vals in zip(*(s.encoders(tx, parts=True) for tx in tests))
    ]
    a = 1 + f
    assert torch.allclose(q.sum(-1), torch.ones_like(E)) and torch.all(E > 0)
    assert torch.allclose(f.sum(-1), E, rtol=1e-5)
    assert torch.allclose(s.k / a.sum(-1), s.k / (s.k + E), rtol=1e-5)
    assert torch.equal(a[0], s(x)["alpha"])
    assert a.min() >= 1 and torch.isfinite(a).all()
    count = sum(p.numel() for p in s.parameters())
    np.savez_compressed(
        save_dir / (str(seed) + ".npz"),
        protocol=["clean", "noise", "swap", "mask"],
        test=ids,
        y=labeled,
        view=v,
        donor=ids[donor],
        changed=changes,
        E=E.cpu().numpy(),
        q=q.cpu().numpy(),
        alpha=a.cpu().numpy(),
        u=(s.k / a.sum(-1)).cpu().numpy(),
        pred=a.argmax(-1).cpu().numpy(),
        params=count,
    )
    print(dataset, seed, count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=root / "weights")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--sets",
        nargs="+",
        default=["CUB", "HandWritten", "Scene15", "Caltech20-6V", "PIE"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(301, 311)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(torch.__version__, np.__version__, args.device, flush=True)
    for ds in args.sets:
        dataset_data = dict(np.load(args.data / (ds + ".npz")))
        save_dir = args.output / ds
        save_dir.mkdir(exist_ok=False, parents=True)
        for seed in args.seeds:
            run(
                ds,
                seed,
                args.weights / ds / (str(seed) + ".pt"),
                args.device,
                save_dir,
                dataset_data,
            )
    summarize(args.output)
