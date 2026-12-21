"""Fixed vs automatic (leave-one-out) ridge lambda for BIAST, on identical splits.

Usage:  python run_study.py DATA_FOLDER [--target COLUMN] [--seeds 0 1 2 3 4]
DATA_FOLDER holds one .csv or .data file per dataset. The label is the last
column unless --target is given. Needs biast_model_loo.py in the same folder.
Results go to results.csv; rerunning skips what is already done.
"""
import argparse, contextlib, csv, glob, io, os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import biast_model_loo as B


def load(path, target):
    first = pd.read_csv(path, nrows=1, header=None).iloc[0]
    has_header = pd.to_numeric(first, errors="coerce").isna().sum() > 1
    df = pd.read_csv(path, header=0 if has_header else None,
                     na_values=["?"], skipinitialspace=True)
    col = target if target is not None else df.columns[-1]
    y = pd.factorize(df[col])[0]
    if (y < 0).any():
        raise ValueError(f"{path}: missing labels")
    X = pd.get_dummies(df.drop(columns=[col])).to_numpy(dtype=np.float32)
    return X, y


def run_seed(X, y, seed):
    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=seed,
                                  stratify=y)
    med = np.nan_to_num(np.nanmedian(a, axis=0))  # from training rows only
    a = np.where(np.isnan(a), med, a)
    b = np.where(np.isnan(b), med, b)
    Y = np.eye(y.max() + 1)[c]

    sc = StandardScaler().fit(a)
    lr = LogisticRegression(max_iter=5000).fit(sc.transform(a), c)
    yield "logistic_regression", "", "", lr.score(sc.transform(b), d)

    with contextlib.redirect_stdout(io.StringIO()):
        m = B.BIAST(seed=seed)
        Za = m._preprocess(a, fit=True)
        m.bsr.fit(Za, Y)
        Zb = m._preprocess(b)

    L = m.bsr.L
    variants = [(f"depth_{n}", "full", n) for n in sorted({1, min(2, L), L})]
    variants.append(("forward_only", "sup_only", L))
    for name, mode, n in variants:
        Ha = m.bsr.build_features(Za, mode=mode, feature_layers=n)
        Hb = m.bsr.build_features(Zb, mode=mode, feature_layers=n)
        for rule, lams in (("fixed_0.01", [0.01]),
                           ("loo", np.logspace(-2, 4, 25))):
            W, lam = B.ridge_loo(Ha, Y, lams=lams)
            acc = float(((Hb @ W).argmax(1) == d).mean())
            label = "full_depth" if name == f"depth_{L}" else name
            yield f"{label}|{rule}", n, lam, acc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--target")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = p.parse_args()

    fields = ["dataset", "seed", "method", "layers", "lambda", "accuracy"]
    done = set()
    if os.path.exists("results.csv"):
        r = pd.read_csv("results.csv")
        done = set(zip(r.dataset.astype(str), r.seed))
    files = sorted(glob.glob(os.path.join(args.folder, "*.csv")) +
                   glob.glob(os.path.join(args.folder, "*.data")))
    if not files:
        raise SystemExit("no .csv or .data files found")

    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        X, y = load(path, args.target)
        print(f"{name}: {X.shape[0]} rows, {X.shape[1]} features, "
              f"{y.max() + 1} classes", flush=True)
        for seed in args.seeds:
            if (name, seed) in done:
                continue
            # write a whole seed at once so an interrupted run resumes cleanly
            rows = [dict(zip(fields, (name, seed, *r)))
                    for r in run_seed(X, y, seed)]
            new = not os.path.exists("results.csv")
            with open("results.csv", "a", newline="") as f:
                w = csv.DictWriter(f, fields)
                if new:
                    w.writeheader()
                w.writerows(rows)
            print(f"  seed {seed} done", flush=True)

    r = pd.read_csv("results.csv")
    table = r.groupby(["dataset", "method"], sort=False).accuracy.agg(
        ["mean", "std", "count"]).round(4)
    print(table.to_string())
    table.to_csv("summary.csv")


if __name__ == "__main__":
    main()
