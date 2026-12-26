"""Train the relation-aware evidential classifier and optionally compare with saved weights."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, hashlib, json, csv
from pathlib import Path
import numpy as np
import torch

from torch.nn import functional as F
from relation import Net

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def seedall(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def split(y, seed):
    rng = np.random.default_rng(seed)
    folds = [[], [], []]
    for c in np.unique(y):
        ix = rng.permutation(np.flatnonzero(y == c))
        nt = max(1, round(0.2 * len(ix)))
        nv = max(1, round(0.1 * len(ix)))
        for f, b in zip(folds, [ix[nt + nv :], ix[nt : nt + nv], ix[:nt]]):
            f.extend(b)
    a = [rng.permutation(f) for f in folds]
    assert len(np.unique(np.concatenate(a))) == len(y) == sum(map(len, a))
    return a


def inject(x, ids, y, seed, device):
    rng = np.random.default_rng(seed)
    v = rng.integers(len(x), size=len(ids))
    labels = y[ids]
    donor = np.empty(len(ids), dtype=int)
    for c in np.unique(labels):
        mask = labels == c
        donor[mask] = rng.choice(np.flatnonzero(~mask), size=mask.sum())
    assert (labels != labels[donor]).all()
    noise = []
    swap = []
    for j, a in enumerate(x):
        mask = v == j
        b = a.clone()
        b[mask] = a[donor[mask]]
        swap.append(b)
        eps = np.zeros(tuple(a.shape), np.float32)
        eps[mask] = rng.normal(size=(mask.sum(), a.shape[1]))
        noise.append(torch.tensor(eps, device=device))
    return (
        (lambda sigma: [a + sigma * e for a, e in zip(x, noise)]),
        swap,
        v,
        ids[donor],
    )


def cat(*xs):
    return [torch.cat(col) for col in zip(*xs)]


def at(x, i):
    return [a[i] for a in x]


def edl(a, y, t):
    k = a.size(-1)
    acc = torch.digamma(a.sum(-1)) - (torch.digamma(a) * y).sum(-1)
    b = 1 + (a - 1) * (1 - y)
    s = b.sum(-1)
    kl = (
        torch.lgamma(s)
        - torch.lgamma(b).sum(-1)
        - torch.lgamma(a.new_tensor(float(k)))
        + ((b - 1) * (torch.digamma(b) - torch.digamma(s.unsqueeze(-1)))).sum(-1)
    )
    return (acc + 0.01 * min(1.0, t / 20) * kl).mean()


def read_training(ds, seed, args):
    D = args.device
    sources = json.loads((args.data / "sources.json").read_text(encoding="utf-8-sig"))
    file = args.data / (ds + ".npz")
    if sha(file) != sources[ds]["npz_sha256"]:
        raise ValueError(f"{file} differs from its manifest. Check the data folder.")
    data = dict(np.load(file))
    y = data["y"]
    k = int(y.max()) + 1
    it, iv, ie = split(y, seed)
    assert not np.intersect1d(it, np.r_[iv, ie]).size
    X = []
    lo = []
    span = []
    for j in range(len(data) - 1):
        raw = data["v" + str(j)][it]
        L = raw.min(0)
        W = raw.max(0) - L
        lo.append(torch.from_numpy(L))
        span.append(torch.from_numpy(W))
        xx = (raw - L) / np.where(W > 0, W, 1)
        xx[:, W == 0] = 0
        X.append(torch.as_tensor(xx, device=D))
    noise, swap, v, donors = inject(X, it, y, seed + 1000, D)
    choice = np.random.default_rng(seed + 4000).random(len(it)) < 0.5
    assert np.isin(donors, it).all() and (y[it] != y[donors]).all()
    aug = noise(0.5)
    for a, b in zip(aug, swap):
        a[choice] = b[choice]
    return (
        [x.shape[1] for x in X],
        k,
        it,
        lo,
        span,
        cat(X, aug),
        F.one_hot(torch.tensor(y[it], device=D), k).float(),
    )


def run(ds, seed, args):
    D = args.device
    dims, k, it, lo, span, x, y = read_training(ds, seed, args)
    seedall(seed + 5000)
    net = Net(dims, k).to(D)
    opt = torch.optim.Adam(net.parameters(), lr=0.003, weight_decay=1e-5)
    logs = []
    for t in range(1, 41):
        warm = min(1.0, max(0.0, (t - 10) / 10))
        ls = []
        for ix in torch.randperm(len(it), device=D).split(256):
            n = len(ix)
            idx = torch.cat([ix, ix + len(it)])
            f, v, E_rank = net(at(x, idx), True)
            # EDL uses clean inputs only. Ranking uses both halves of the batch.
            obj = edl(1 + torch.cat([v[:, :n], f[:n].unsqueeze(0)]), y[ix], t)
            u = k / (k + E_rank)
            if t == 1 and not ls:
                assert torch.allclose(u, k / (k + f.sum(-1)), rtol=1.0e-5)
                params = list(net.enc.parameters()) + list(net.readout.parameters())
                gradients = torch.autograd.grad(
                    u.sum(),
                    params
                    + list(net.pairs.parameters())
                    + list(net.strength.parameters()),
                    allow_unused=True,
                    retain_graph=True,
                )
                assert all(g is None for g in gradients[: len(params)])
                assert all(
                    g is not None and torch.isfinite(g).all()
                    for g in gradients[len(params) :]
                )
            rank = F.relu(0.2 + u[:n] - u[n:]).mean()
            loss = obj + warm * (0.5 * rank)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ls.append(torch.stack([z.detach() for z in (obj, rank, loss)]))
        logs.append(torch.stack(ls).mean(0))
    logs = torch.stack(logs).cpu().numpy()
    assert np.isfinite(logs).all()
    net.eval()
    model = dict(
        net=net.state_dict(), lo=lo, span=span, dims=dims, k=k, dataset=ds, seed=seed
    )
    key = Path(ds) / (str(seed) + ".pt")
    if args.verify:
        archived = torch.load(args.verify / key, map_location="cpu", weights_only=True)
        for field in ("dims", "k", "dataset", "seed"):
            assert model[field] == archived[field]
        for field in ("lo", "span"):
            assert len(model[field]) == len(archived[field]) and all(
                torch.equal(a, b) for a, b in zip(model[field], archived[field])
            )
        assert set(archived["net"]) == set(model["net"])
        err = max(
            (val.cpu() - archived["net"][name]).abs().max().item()
            for name, val in model["net"].items()
        )
        print(ds, seed, err, sha(args.verify / key), flush=True)
    else:
        dest = args.output / key
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open("xb") as fp:
            torch.save(model, fp)
        with dest.with_suffix(".csv").open("x", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(["epoch", "edl", "rank", "total"])
            writer.writerows([[i, *row] for i, row in enumerate(logs, 1)])
        print(ds, seed, sha(dest), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(301, 311)))
    parser.add_argument(
        "--sets",
        nargs="+",
        default=["PIE", "CUB", "HandWritten", "Scene15", "Caltech20-6V"],
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--verify",
        type=Path,
        help="Folder with archived weights. No checkpoints are written.",
    )
    mode.add_argument(
        "--output", type=Path, help="Empty destination for a fresh training run."
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    D = args.device
    print(
        torch.__version__,
        np.__version__,
        torch.cuda.get_device_name() if D.startswith("cuda") else D,
    )
    for seed in args.seeds:
        for ds in args.sets:
            run(ds, seed, args)


if __name__ == "__main__":
    main()
