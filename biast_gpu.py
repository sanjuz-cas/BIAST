"""BIAST study on GPU: fixed vs leave-one-out ridge lambda (PyTorch).

Kaggle, both T4s (run in one notebook cell):
    !python biast_gpu.py /kaggle/input/YOUR_FOLDER --out /kaggle/working

DATA_FOLDER holds
  *.csv / *.data : tabular, label in last column (or --target), random 80/20
  *.npz          : arrays X_train, y_train, X_test, y_test (official splits)
One worker is started per GPU; each takes different (dataset, seed) jobs.
Rerunning with the same --out skips finished jobs.
"""
import argparse, glob, os, subprocess, sys
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHUNK = 2048
F64 = torch.float64


def dev(x, dtype=torch.float32):
    return torch.as_tensor(x).to(DEV, dtype)


# ---------------------------------------------------------------- linear algebra
def gram(H):
    """H^T H if features <= samples, else H H^T. float64 on DEV, in chunks."""
    n, f = H.shape
    primal = f <= n
    m = min(n, f)
    G = torch.zeros((m, m), dtype=F64, device=DEV)
    for i in range(0, max(n, f), CHUNK):
        if primal:
            c = dev(H[i:i + CHUNK], F64)
            G.addmm_(c.T, c)
        else:
            c = dev(H[:, i:i + CHUNK], F64)
            G.addmm_(c, c.T)
    return G, primal


def times(H, V):
    """H @ V with H possibly on the CPU; result on DEV."""
    return torch.cat([dev(H[i:i + CHUNK], F64) @ V
                      for i in range(0, len(H), CHUNK)])


def t_times(H, V):
    """H^T @ V."""
    out = 0
    for i in range(0, len(H), CHUNK):
        out = out + dev(H[i:i + CHUNK], F64).T @ V[i:i + CHUNK]
    return out


def ridge_eval(Ha, Y, Hb, yb, lams, fixed=0.01):
    """One eigendecomposition gives both the fixed-lambda and the LOO result.
    Returns [(rule, lambda, test_accuracy), ...]."""
    G, primal = gram(Ha)
    e, V = torch.linalg.eigh(G)
    del G
    e = e.clamp_min(0)
    if primal:
        P2 = torch.cat([(dev(Ha[i:i + CHUNK], F64) @ V).square()
                        for i in range(0, len(Ha), CHUNK)])
        T = V.T @ t_times(Ha, Y)
    else:
        P2 = V.square()
        T = V.T @ Y
    best_err, best_lam = float("inf"), None
    for lam in lams:
        if primal:
            d = 1.0 / (e + lam)
            fit = times(Ha, V @ (d[:, None] * T))
        else:
            d = e / (e + lam)
            fit = V @ (d[:, None] * T)
        h = P2 @ d
        err = ((Y - fit) / (1 - h).clamp_min(1e-8)[:, None]).square().mean().item()
        if err < best_err:
            best_err, best_lam = err, float(lam)
    del P2
    out = []
    for rule, lam in (("fixed_0.01", fixed), ("loo", best_lam)):
        W = V @ (T / (e + lam)[:, None])
        if not primal:
            W = t_times(Ha, W)
        acc = (times(Hb, W).argmax(1) == yb).double().mean().item()
        out.append((rule, lam, acc))
    return out


# ---------------------------------------------------------------- BIAST
def asc_fit(X, tau):
    n, d = X.shape
    mean = X.mean(0)
    Xc = (X - mean).double()
    C = (Xc.T @ Xc if n >= d else Xc @ Xc.T) / n
    e, V = torch.linalg.eigh(C)
    e, V = e.flip(0).clamp_min(0), V.flip(1)
    k = int(torch.searchsorted(e.cumsum(0) / e.sum(), tau).item()) + 1
    k = min(k, len(e))
    V = V[:, :k]
    if n < d:
        V = Xc.T @ V
        V = V / V.norm(dim=0).clamp_min(1e-12)
    return mean, V.float()


def bsr_fit(Z, seed, M, lam, delta, max_layers):
    rng = np.random.RandomState(seed)
    W = dev((rng.randn(Z.shape[1], M) / np.sqrt(Z.shape[1])).astype(np.float32))
    layers, prev = [], None
    for _ in range(max_layers):
        H = torch.relu(Z @ W)
        G, primal = gram(H)
        G.diagonal().add_(lam)
        if primal:
            Wd = torch.linalg.solve(G, H.double().T @ Z.double()).float()
        else:
            Wd = (H.double().T @ torch.linalg.solve(G, Z.double())).float()
        Zh = H @ Wd
        J = (Zh - Z).double().square().sum().item()
        layers.append((W, Wd))
        Z, W = Zh, Wd.T
        if prev is not None and (prev - J) / (prev + 1e-12) < delta:
            break
        prev = J
    return layers


def features(Z, layers, both=True):
    """Feature matrix, built in chunks and kept in CPU memory."""
    width = sum(W.shape[1] + (Wd.shape[1] if both else 0) for W, Wd in layers)
    out = torch.empty((len(Z), width))
    for i in range(0, len(Z), CHUNK):
        z, j = Z[i:i + CHUNK], 0
        for W, Wd in layers:
            H = torch.relu(z @ W)
            z = H @ Wd
            for part in ((H, z) if both else (H,)):
                out[i:i + len(part), j:j + part.shape[1]] = part.cpu()
                j += part.shape[1]
    return out


# ---------------------------------------------------------------- data and jobs
def load(path, target, seed):
    if path.endswith(".npz"):
        z = np.load(path)
        a, b = (z[k].reshape(len(z[k]), -1).astype(np.float32)
                for k in ("X_train", "X_test"))
        _, codes = np.unique(np.r_[z["y_train"], z["y_test"]].ravel(),
                             return_inverse=True)
        return a, b, codes[:len(a)], codes[len(a):]
    first = pd.read_csv(path, nrows=1, header=None).iloc[0]
    has_header = pd.to_numeric(first, errors="coerce").isna().sum() > 1
    df = pd.read_csv(path, header=0 if has_header else None,
                     na_values=["?"], skipinitialspace=True)
    col = target if target is not None else df.columns[-1]
    y = pd.factorize(df[col])[0]
    if (y < 0).any():
        raise ValueError(f"{path}: missing labels")
    X = pd.get_dummies(df.drop(columns=[col])).to_numpy(dtype=np.float32)
    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=seed,
                                  stratify=y)
    med = np.nan_to_num(np.nanmedian(a, axis=0))
    return np.where(np.isnan(a), med, a), np.where(np.isnan(b), med, b), c, d


def run_job(path, seed, args):
    a, b, c, d = load(path, args.target, seed)
    sc = StandardScaler().fit(a)
    a, b = sc.transform(a).astype(np.float32), sc.transform(b).astype(np.float32)
    rows = []
    if not path.endswith(".npz"):
        lr = LogisticRegression(max_iter=5000).fit(a, c)
        rows.append(("logistic_regression", "", "", lr.score(b, d)))

    a, b = dev(a), dev(b)
    mean, V = asc_fit(a, 0.95)
    Za, Zb = (a - mean) @ V, (b - mean) @ V
    k = Za.shape[1]
    Q, _ = np.linalg.qr(np.random.RandomState(seed).randn(k, k))
    Za, Zb = Za @ dev(Q), Zb @ dev(Q)
    del a, b

    Y = dev(np.eye(max(c.max(), d.max()) + 1)[c], F64)
    yb = torch.as_tensor(d).to(DEV)
    layers = bsr_fit(Za, seed, args.M, 0.01, 0.01, args.max_layers)
    L = len(layers)
    lams = np.logspace(-2, 4, 25)
    variants = [(f"depth_{n}", True, n) for n in sorted({1, min(2, L), L})]
    variants.append(("forward_only", False, L))
    for name, both, n in variants:
        Ha = features(Za, layers[:n], both)
        Hb = features(Zb, layers[:n], both)
        label = "full_depth" if name == f"depth_{L}" else name
        for rule, lam, acc in ridge_eval(Ha, Y, Hb, yb, lams):
            rows.append((f"{label}|{rule}", n, lam, acc))
        del Ha, Hb
    return rows


def jobs(args):
    files = sorted(f for ext in ("csv", "data", "npz")
                   for f in glob.glob(os.path.join(args.folder, f"*.{ext}")))
    if not files:
        raise SystemExit("no .csv, .data or .npz files found")
    return [(f, s) for f in files for s in args.seeds]


def worker(args, rank, world):
    for path, seed in jobs(args)[rank::world]:
        name = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(args.out, f"res_{name}_seed{seed}.csv")
        if os.path.exists(out):
            continue
        try:
            rows = run_job(path, seed, args)
        except Exception as ex:  # one failed job must not stop the others
            print(f"[gpu {rank}] FAILED {name} seed {seed}: {ex}", flush=True)
            torch.cuda.empty_cache()
            continue
        pd.DataFrame([(name, seed, *r) for r in rows], columns=[
            "dataset", "seed", "method", "layers", "lambda", "accuracy"
        ]).to_csv(out, index=False)
        print(f"[gpu {rank}] done {name} seed {seed}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--out", default=".")
    p.add_argument("--target")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--M", type=int, default=1024)
    p.add_argument("--max-layers", type=int, default=20)
    p.add_argument("--rank", type=int)
    p.add_argument("--world", type=int, default=1)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.rank is not None:  # child process: sees exactly one GPU
        worker(args, args.rank, args.world)
        return

    n = torch.cuda.device_count()
    print(f"GPUs found: {n}", flush=True)
    if n > 1:
        procs = [subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), *sys.argv[1:],
             "--rank", str(i), "--world", str(n)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)})
            for i in range(n)]
        for proc in procs:
            proc.wait()
    else:
        worker(args, 0, 1)

    done = glob.glob(os.path.join(args.out, "res_*_seed*.csv"))
    if not done:
        raise SystemExit("no job finished")
    r = pd.concat(pd.read_csv(f) for f in done)
    r.to_csv(os.path.join(args.out, "results.csv"), index=False)
    table = r.groupby(["dataset", "method"], sort=False).accuracy.agg(
        ["mean", "std", "count"]).round(4)
    print(table.to_string())
    table.to_csv(os.path.join(args.out, "summary.csv"))


if __name__ == "__main__":
    main()
