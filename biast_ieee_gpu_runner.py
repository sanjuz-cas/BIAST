# =============================================================================
# BIAST IEEE EXPERIMENT RUNNER — GPU VERSION
# - BIAST ASC/GRP/BSR on CUDA
# - Ridge + exact LOO readout on CUDA (float64, chunked)
# - ELM / RVFL / DeepRVFL-style random features on CUDA
# - Classical sklearn baselines on CPU (scikit-learn estimators are CPU here)
# - One independent dataset/seed worker per GPU (e.g. both Kaggle Tesla T4s)
# =============================================================================

import os, sys, json, time, math, glob, warnings, platform, traceback, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Set thread limits before importing numerical libraries when possible.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import numpy as np
import pandas as pd
import torch
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from scipy.stats import friedmanchisquare, wilcoxon

try:
    from threadpoolctl import threadpool_limits
    _THREADPOOL_LIMITER = threadpool_limits(limits=1)
except Exception:
    _THREADPOOL_LIMITER = None

# ----------------------------- CONFIG ----------------------------------------
# Edit DATA_DIR if automatic discovery does not find your datasets.
_DATA_CANDIDATES = [
    Path('/kaggle/working/BIAST/datasets'),
    Path('/kaggle/working/BIAST_run/datasets'),
    Path('/kaggle/input'),
    Path('./datasets'),
]
def _contains_data(p):
    return p.exists() and any(p.rglob(f'*.{ext}') for ext in ('csv', 'data', 'npz'))

DATA_DIR = next((p for p in _DATA_CANDIDATES if _contains_data(p)), None)
if DATA_DIR is None:
    raise FileNotFoundError('Set DATA_DIR to the folder containing CSV/DATA/NPZ datasets.')
DATA_DIR = Path(DATA_DIR)

OUT_DIR = Path('/kaggle/working/BIAST_IEEE_GPU_RUN')
SEEDS = list(range(10))
TEST_SIZE = 0.20
INNER_FOLDS = 3
M = 1024
TAU = 0.95
LAMBDA_RECON = 0.01
DELTA = 0.01
MAX_LAYERS = 20
RIDGE_FIXED = 0.01
RIDGE_GRID = np.logspace(-2, 4, 25)
CHUNK = 2048
RUN_CLASSICAL_BASELINES = True
BASELINE_SEARCH = True
RUN_NO_GRP_ABLATION = True
RUN_NO_ASC_NO_GRP_ABLATION = True
RUN_INDEPENDENT_ENCODER_ABLATION = True
MAX_NO_ASC_FEATURES = 20000
MAX_DATASETS = None                 # set to 1 for a quick smoke test
TARGET_COLUMN_OVERRIDES = {}        # e.g. {'dataset_stem': 'target_column'}
HEADER_OVERRIDES = {}               # e.g. {'dataset_stem': True or False}
REQUIRE_CUDA = True                 # do not silently run a supposedly-GPU experiment on CPU
MAX_GPUS = 2                        # Kaggle dual T4 setup

# ----------------------------- DEVICE / REPRO --------------------------------
NGPU = torch.cuda.device_count()
if REQUIRE_CUDA and NGPU == 0:
    raise RuntimeError('CUDA GPU not detected. In Kaggle, select Accelerator = GPU.')
NWORKERS = max(1, min(NGPU, MAX_GPUS))
DEVICE_NAMES = [torch.cuda.get_device_name(i) for i in range(NGPU)] if NGPU else []
torch.set_num_threads(1)
if hasattr(torch, 'set_num_interop_threads'):
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass


def _onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=False)


def _as_frame(X):
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    return pd.DataFrame(arr, columns=[f'x{i}' for i in range(arr.shape[1])])


def _make_preprocessor(Xframe):
    num_cols = Xframe.select_dtypes(include=[np.number, 'bool']).columns.tolist()
    cat_cols = [c for c in Xframe.columns if c not in num_cols]
    transformers = []
    if num_cols:
        num_pipe = Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
        ])
        transformers.append(('num', num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('onehot', _onehot_encoder()),
            ('scale', StandardScaler()),
        ])
        transformers.append(('cat', cat_pipe, cat_cols))
    if not transformers:
        raise ValueError('No usable feature columns after removing target.')
    return ColumnTransformer(transformers, remainder='drop', sparse_threshold=0)


def _read_dataset(path):
    """Read CSV/DATA (last column is target by default) or fixed-split NPZ."""
    path = Path(path)
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as z:
            required = {'X_train', 'y_train', 'X_test', 'y_test'}
            if not required.issubset(z.files):
                raise ValueError(f'{path.name}: NPZ needs keys {sorted(required)}')
            Xtr = np.asarray(z['X_train']).reshape(len(z['X_train']), -1)
            Xte = np.asarray(z['X_test']).reshape(len(z['X_test']), -1)
            ytr_raw = np.asarray(z['y_train']).ravel()
            yte_raw = np.asarray(z['y_test']).ravel()
        classes = np.unique(np.concatenate([ytr_raw, yte_raw]))
        mapping = {v: i for i, v in enumerate(classes.tolist())}
        ytr = np.asarray([mapping[v] for v in ytr_raw], dtype=np.int64)
        yte = np.asarray([mapping[v] for v in yte_raw], dtype=np.int64)
        return 'official', _as_frame(Xtr), _as_frame(Xte), ytr, yte

    raw = pd.read_csv(path, header=None, na_values=['?'], skipinitialspace=True)
    first = raw.iloc[0]
    non_numeric = int((first.notna() & pd.to_numeric(first, errors='coerce').isna()).sum())
    threshold = max(1, int(math.ceil(raw.shape[1] * 0.50)))
    has_header = non_numeric >= threshold
    if path.stem in HEADER_OVERRIDES:
        has_header = bool(HEADER_OVERRIDES[path.stem])
    df = pd.read_csv(path, header=0 if has_header else None,
                     na_values=['?'], skipinitialspace=True)
    if df.shape[1] < 2:
        raise ValueError(f'{path.name}: expected at least one feature and one target column')
    target_col = TARGET_COLUMN_OVERRIDES.get(path.stem, df.columns[-1])
    if target_col not in df.columns:
        raise KeyError(f'{path.name}: target column {target_col!r} not found')
    y = pd.factorize(df[target_col], sort=True)[0]
    valid = y >= 0
    X = df.loc[valid].drop(columns=[target_col]).reset_index(drop=True)
    y = y[valid].astype(np.int64)
    if len(np.unique(y)) < 2:
        raise ValueError(f'{path.name}: fewer than two classes')
    return 'csv', X, None, y, None


def _metrics(y_true, scores):
    pred = np.asarray(scores).argmax(axis=1) if np.asarray(scores).ndim == 2 else np.asarray(scores)
    return {
        'accuracy': float(accuracy_score(y_true, pred)),
        'macro_f1': float(f1_score(y_true, pred, average='macro', zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, pred)),
    }


def _fit_preprocessed(Xtr_raw, Xte_raw):
    Xtr_raw, Xte_raw = _as_frame(Xtr_raw), _as_frame(Xte_raw)
    prep = _make_preprocessor(Xtr_raw)
    A = np.asarray(prep.fit_transform(Xtr_raw), dtype=np.float32)
    B = np.asarray(prep.transform(Xte_raw), dtype=np.float32)
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    B = np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)
    return A, B

# ----------------------------- GPU RIDGE / LOO -------------------------------
def _torch_array(x, device, dtype=torch.float64):
    return torch.as_tensor(x, dtype=dtype, device=device)


def _gpu_gram(H_cpu, device):
    n, f = H_cpu.shape
    primal = f <= n
    dim = f if primal else n
    G = torch.zeros((dim, dim), dtype=torch.float64, device=device)
    if primal:
        for i in range(0, n, CHUNK):
            h = _torch_array(H_cpu[i:i + CHUNK], device)
            G.addmm_(h.T, h)
    else:
        # Dual Gram H H^T must include cross-row interactions. Chunk columns,
        # not rows, and accumulate H[:, j:j+CHUNK] @ H[:, j:j+CHUNK].T.
        for j in range(0, f, CHUNK):
            h = _torch_array(H_cpu[:, j:j + CHUNK], device)
            G.addmm_(h, h.T)
    return G, primal


def _gpu_t_times(H_cpu, V, device):
    out = torch.zeros((H_cpu.shape[1], V.shape[1]), dtype=torch.float64, device=device)
    for i in range(0, len(H_cpu), CHUNK):
        h = _torch_array(H_cpu[i:i + CHUNK], device)
        out.add_(h.T @ V[i:i + CHUNK])
    return out


def _gpu_test_scores(Hte_cpu, W, device):
    chunks = []
    for i in range(0, len(Hte_cpu), CHUNK):
        h = _torch_array(Hte_cpu[i:i + CHUNK], device)
        chunks.append((h @ W).cpu())
    return torch.cat(chunks, dim=0).numpy()


def _gpu_ridge_loo(Htr_cpu, ytr, Hte_cpu, device,
                   lams=RIDGE_GRID, fixed=RIDGE_FIXED):
    """Exact ridge LOO selection and test scoring; eigensolve and readout on CUDA.
    Inputs/features are kept in CPU RAM; matrix operations are streamed to the GPU.
    No intercept, matching the existing BIAST readout.
    """
    Htr_cpu = np.asarray(Htr_cpu, dtype=np.float32)
    Hte_cpu = np.asarray(Hte_cpu, dtype=np.float32)
    n, f = Htr_cpu.shape
    nclass = int(np.max(ytr)) + 1
    Y = torch.as_tensor(np.eye(nclass, dtype=np.float64)[np.asarray(ytr, dtype=int)],
                        dtype=torch.float64, device=device)
    G, primal = _gpu_gram(Htr_cpu, device)
    eig, V = torch.linalg.eigh(G)
    del G
    eig = eig.clamp_min(0.0)
    if primal:
        T = V.T @ _gpu_t_times(Htr_cpu, Y, device)
    else:
        T = V.T @ Y

    best_mse, best_lam = float('inf'), None
    for lam0 in lams:
        lam = float(lam0)
        if primal:
            d = 1.0 / (eig + lam)
            sse, count = 0.0, 0
            for i in range(0, n, CHUNK):
                h = _torch_array(Htr_cpu[i:i + CHUNK], device)
                proj = h @ V
                fit = proj @ (d[:, None] * T)
                leverage = (proj.square() @ d).clamp(max=1.0 - 1e-12)
                residual = (Y[i:i + len(h)] - fit) / (1.0 - leverage).clamp_min(1e-8)[:, None]
                sse += float(residual.square().sum().item())
                count += residual.numel()
            loo_mse = sse / max(count, 1)
        else:
            d = eig / (eig + lam)
            fit = V @ (d[:, None] * T)
            leverage = (V.square() @ d).clamp(max=1.0 - 1e-12)
            residual = (Y - fit) / (1.0 - leverage).clamp_min(1e-8)[:, None]
            loo_mse = float(residual.square().mean().item())
        if loo_mse < best_mse:
            best_mse, best_lam = loo_mse, lam

    results = []
    for rule, lam in [('fixed_0.01', float(fixed)), ('loo', float(best_lam))]:
        if primal:
            W = V @ (T / (eig + lam)[:, None])
        else:
            alpha = V @ (T / (eig + lam)[:, None])
            W = _gpu_t_times(Htr_cpu, alpha, device)
        pred_t0 = time.perf_counter()
        scores = _gpu_test_scores(Hte_cpu, W, device)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        pred_seconds = time.perf_counter() - pred_t0
        results.append((rule, lam, scores, best_mse if rule == 'loo' else np.nan, pred_seconds))
        del W
    del eig, V, T, Y
    return results

# ----------------------------- BIAST CORE ON GPU -----------------------------
def _asc_transform(Xtr, Xte, tau, device):
    a = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    b = torch.as_tensor(Xte, dtype=torch.float32, device=device)
    mean = a.mean(dim=0)
    ac = (a - mean).double()
    n, d = ac.shape
    C = (ac.T @ ac if n >= d else ac @ ac.T) / max(n, 1)
    eig, V = torch.linalg.eigh(C)
    eig = eig.flip(0).clamp_min(0)
    V = V.flip(1)
    total = eig.sum()
    if float(total.item()) <= 1e-20:
        k = 1
        V = torch.zeros((d, 1), dtype=torch.float64, device=device)
        V[0, 0] = 1.0
    else:
        threshold = torch.tensor(float(tau), dtype=torch.float64, device=device)
        k = int(torch.searchsorted(eig.cumsum(0) / total, threshold).item()) + 1
        k = max(1, min(k, len(eig)))
        V = V[:, :k]
        if n < d:
            V = ac.T @ V
            V = V / V.norm(dim=0, keepdim=True).clamp_min(1e-12)
    Za = ((a - mean).double() @ V).float()
    Zb = ((b - mean).double() @ V).float()
    return Za, Zb, int(k)


def _bsr_fit(Z0, seed, M, lam, delta, max_layers, device, tie_encoder=True):
    rng = np.random.RandomState(int(seed))
    Z = Z0
    W = torch.as_tensor((rng.randn(Z.shape[1], M) / np.sqrt(max(Z.shape[1], 1))).astype(np.float32),
                        dtype=torch.float32, device=device)
    layers, history, prev = [], [], None
    for layer_idx in range(max_layers):
        H = torch.relu(Z @ W)
        n, m = H.shape
        if m <= n:
            G = H.double().T @ H.double()
            G.diagonal().add_(float(lam))
            Wd = torch.linalg.solve(G, H.double().T @ Z.double()).float()
        else:
            G = H.double() @ H.double().T
            G.diagonal().add_(float(lam))
            Wd = (H.double().T @ torch.linalg.solve(G, Z.double())).float()
        Znew = H @ Wd
        J = float((Znew.double() - Z.double()).square().sum().item())
        energy = float(Z.double().square().sum().item())
        relative = np.nan if prev is None else float((prev - J) / (prev + 1e-12))
        history.append({'layer': layer_idx + 1,
                        'reconstruction_sse': J,
                        'normalized_reconstruction_error': J / max(energy, 1e-12),
                        'relative_improvement': relative})
        layers.append((W, Wd))
        Z = Znew
        if tie_encoder:
            W = Wd.T.contiguous()
        else:
            W = torch.as_tensor((rng.randn(Z.shape[1], M) / np.sqrt(max(Z.shape[1], 1))).astype(np.float32),
                                dtype=torch.float32, device=device)
        if prev is not None and relative < delta:
            break
        prev = J
    return layers, history


def _build_features(Z0, layers, n_layers, both=True):
    """GPU feature construction, streamed to CPU RAM to limit T4 VRAM use."""
    width = sum(W.shape[1] + (Wd.shape[1] if both else 0)
                for W, Wd in layers[:n_layers])
    out = np.empty((len(Z0), width), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(Z0), CHUNK):
            z = Z0[i:i + CHUNK]
            j = 0
            for W, Wd in layers[:n_layers]:
                H = torch.relu(z @ W)
                z = H @ Wd
                h_width = H.shape[1]
                out[i:i + len(H), j:j + h_width] = H.detach().cpu().numpy()
                j += h_width
                if both:
                    z_width = z.shape[1]
                    out[i:i + len(z), j:j + z_width] = z.detach().cpu().numpy()
                    j += z_width
    return out


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _run_biast_variant(Xtr, Xte, ytr, yte, seed, device,
                       use_asc=True, use_grp=True, tie_encoder=True,
                       method_prefix='BIAST', max_layers_override=None,
                       force_fixed_depth=False):
    t0 = time.perf_counter()
    if use_asc:
        Za, Zb, k = _asc_transform(Xtr, Xte, TAU, device)
    else:
        Za = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
        Zb = torch.as_tensor(Xte, dtype=torch.float32, device=device)
        k = Za.shape[1]
    if use_grp:
        # Full-dimensional random orthogonal projection, matching the current implementation.
        rng = np.random.RandomState(int(seed))
        Q, _ = np.linalg.qr(rng.randn(k, k))
        Q = torch.as_tensor(Q.astype(np.float32), dtype=torch.float32, device=device)
        Za, Zb = Za @ Q, Zb @ Q
    run_max_layers = int(max_layers_override or MAX_LAYERS)
    run_delta = -1e9 if force_fixed_depth else DELTA
    layers, history = _bsr_fit(Za, seed, M, LAMBDA_RECON, run_delta,
                               run_max_layers, device, tie_encoder=tie_encoder)
    L = len(layers)
    configs = []
    if L > 1:
        configs.append((f'{method_prefix}_depth_1', 1, True))
    if L > 2:
        configs.append((f'{method_prefix}_depth_2', 2, True))
    # Full depth is emitted exactly once. If L=2 it represents the 2-layer model.
    configs.append((f'{method_prefix}_full', L, True))
    configs.append((f'{method_prefix}_forward_only', L, False))
    _sync(device)
    representation_seconds = time.perf_counter() - t0
    rows = []
    for name, n_layers, both in configs:
        train_t0 = time.perf_counter()
        Ha = _build_features(Za, layers, n_layers, both)
        _sync(device)
        train_feature_seconds = time.perf_counter() - train_t0
        test_t0 = time.perf_counter()
        Hb = _build_features(Zb, layers, n_layers, both)
        _sync(device)
        test_feature_seconds = time.perf_counter() - test_t0
        head_t0 = time.perf_counter()
        outputs = _gpu_ridge_loo(Ha, ytr, Hb, device)
        head_total = time.perf_counter() - head_t0
        pred_seconds = sum(x[4] for x in outputs)
        head_fit_seconds = max(0.0, head_total - pred_seconds)
        for rule, lam, scores, loo_mse, pred in outputs:
            rows.append({'method': f'{name}|{rule}', 'layers': n_layers,
                         'lambda': lam, **_metrics(yte, scores),
                         'loo_mse': loo_mse,
                         'fit_seconds': representation_seconds + train_feature_seconds + head_fit_seconds,
                         'predict_seconds': test_feature_seconds + pred,
                         'device': str(device), 'asc': use_asc, 'grp': use_grp,
                         'tied_encoder': tie_encoder})
        del Ha, Hb, outputs
    del layers, Za, Zb
    return rows, history, L, k

# -------------------------- RANDOM FEATURES ON GPU ---------------------------
def _random_features_gpu(Xtr, Xte, seed, M, device, kind):
    rng = np.random.RandomState(int(seed))
    A = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    B = torch.as_tensor(Xte, dtype=torch.float32, device=device)
    d = A.shape[1]
    build_t0 = time.perf_counter()
    if kind in ('ELM', 'RVFL'):
        W = torch.as_tensor((rng.randn(d, M) / np.sqrt(max(d, 1))).astype(np.float32), device=device)
        bias = torch.as_tensor(rng.uniform(-1.0, 1.0, size=M).astype(np.float32), device=device)
        Htr = torch.relu(A @ W + bias)
        Hte = torch.relu(B @ W + bias)
        if kind == 'ELM':
            Ftr, Fte = Htr, Hte
        else:
            Ftr, Fte = torch.cat([A, Htr], 1), torch.cat([B, Hte], 1)
    elif kind == 'DeepRVFL_style':
        tr_prev, te_prev = A, B
        tr_parts, te_parts = [A], [B]
        for _ in range(3):
            Wd = torch.as_tensor((rng.randn(tr_prev.shape[1], M) /
                                  np.sqrt(max(tr_prev.shape[1], 1))).astype(np.float32), device=device)
            bd = torch.as_tensor(rng.uniform(-1.0, 1.0, size=M).astype(np.float32), device=device)
            tr_prev = torch.relu(tr_prev @ Wd + bd)
            te_prev = torch.relu(te_prev @ Wd + bd)
            tr_parts.append(tr_prev)
            te_parts.append(te_prev)
        Ftr, Fte = torch.cat(tr_parts, 1), torch.cat(te_parts, 1)
    else:
        raise ValueError(kind)
    _sync(device)
    build_seconds = time.perf_counter() - build_t0
    Ftr_cpu = Ftr.detach().cpu().numpy().astype(np.float32, copy=False)
    Fte_cpu = Fte.detach().cpu().numpy().astype(np.float32, copy=False)
    del A, B, Ftr, Fte
    if device.type == 'cuda': torch.cuda.empty_cache()
    return Ftr_cpu, Fte_cpu, build_seconds


def _run_randomized_baselines_gpu(Xtr, Xte, ytr, yte, seed, device):
    rows = []
    for method in ('ELM', 'RVFL', 'DeepRVFL_style'):
        Atr, Ate, build_seconds = _random_features_gpu(Xtr, Xte, seed, M, device, method)
        head_t0 = time.perf_counter()
        outputs = _gpu_ridge_loo(Atr, ytr, Ate, device)
        head_total = time.perf_counter() - head_t0
        pred_total = sum(x[4] for x in outputs)
        head_fit = max(0.0, head_total - pred_total)
        for rule, lam, scores, loo_mse, pred in outputs:
            rows.append({'method': f'{method}|{rule}', 'layers': 1 if method == 'ELM' else (3 if method == 'DeepRVFL_style' else 1),
                         'lambda': lam, **_metrics(yte, scores), 'loo_mse': loo_mse,
                         'fit_seconds': build_seconds + head_fit,
                         'predict_seconds': pred, 'device': str(device),
                         'asc': False, 'grp': False, 'tied_encoder': False})
        del Atr, Ate, outputs
    return rows

# ----------------------------- CLASSICAL CPU BASELINES -----------------------
def _baseline_search(Xtr_raw, Xte_raw, ytr, yte, seed):
    rows = []
    Xtr_raw, Xte_raw = _as_frame(Xtr_raw), _as_frame(Xte_raw)
    min_class = int(pd.Series(ytr).value_counts().min())
    cv_n = min(INNER_FOLDS, min_class)
    if cv_n < 2:
        print('    [baseline note] Inner CV skipped: at least one class has fewer than 2 training rows.')
        return rows
    cv = StratifiedKFold(n_splits=cv_n, shuffle=True, random_state=seed)
    specs = [
        ('LogisticRegression', LogisticRegression(max_iter=4000),
         {'clf__C': [0.1, 1.0, 10.0]}),
        ('RBF_SVM', SVC(),
         {'clf__C': [0.1, 1.0, 10.0], 'clf__gamma': ['scale', 'auto']}),
        ('RandomForest', RandomForestClassifier(n_estimators=300, random_state=seed,
                                                n_jobs=1, class_weight='balanced'),
         {'clf__max_features': ['sqrt', 0.5], 'clf__min_samples_leaf': [1, 2]}),
        ('ExtraTrees', ExtraTreesClassifier(n_estimators=300, random_state=seed,
                                            n_jobs=1, class_weight='balanced'),
         {'clf__max_features': ['sqrt', 0.5], 'clf__min_samples_leaf': [1, 2]}),
        ('MLP', MLPClassifier(max_iter=400, early_stopping=True,
                              n_iter_no_change=15, random_state=seed),
         {'clf__hidden_layer_sizes': [(64,), (128,), (128, 64)],
          'clf__alpha': [1e-4, 1e-3]}),
    ]
    for name, estimator, grid in specs:
        t0 = time.perf_counter()
        try:
            pipe = Pipeline([('prep', _make_preprocessor(Xtr_raw)), ('clf', estimator)])
            if BASELINE_SEARCH:
                search = GridSearchCV(pipe, grid, scoring='accuracy', cv=cv,
                                      refit=True, n_jobs=1, error_score='raise')
                search.fit(Xtr_raw, ytr)
                model = search.best_estimator_
                params = json.dumps(search.best_params_, default=str)
            else:
                model = pipe.fit(Xtr_raw, ytr)
                params = '{}'
            tf = time.perf_counter()
            pred = model.predict(Xte_raw)
            tp = time.perf_counter()
            rows.append({'method': name, 'layers': np.nan, 'lambda': np.nan,
                         **_metrics(yte, pred), 'loo_mse': np.nan,
                         'fit_seconds': tf - t0, 'predict_seconds': tp - tf,
                         'device': 'cpu', 'asc': False, 'grp': False,
                         'tied_encoder': False, 'best_params': params})
        except Exception as ex:
            print(f'    [baseline warning] {name}: {ex}', flush=True)
    # RBF Kernel Ridge with one-hot multi-output targets; CPU sklearn implementation.
    try:
        nclass = int(np.max(ytr)) + 1
        Ytr = np.eye(nclass, dtype=np.float64)[ytr]
        prep = _make_preprocessor(Xtr_raw)
        pipe = Pipeline([('prep', prep), ('clf', KernelRidge(kernel='rbf'))])
        def scorer(estimator, Xval, Yval):
            ps = estimator.predict(Xval)
            return accuracy_score(np.asarray(Yval).argmax(axis=1), np.asarray(ps).argmax(axis=1))
        t0 = time.perf_counter()
        search = GridSearchCV(pipe,
            {'clf__alpha': [0.001, 0.01, 0.1, 1.0],
             'clf__gamma': [0.001, 0.01, 0.1, 1.0]},
            scoring=scorer, cv=list(cv.split(Xtr_raw, ytr)), refit=True,
            n_jobs=1, error_score='raise')
        search.fit(Xtr_raw, Ytr)
        tf = time.perf_counter()
        scores = search.predict(Xte_raw)
        tp = time.perf_counter()
        rows.append({'method': 'KernelRidge_RBF', 'layers': np.nan, 'lambda': np.nan,
                     **_metrics(yte, scores), 'loo_mse': np.nan,
                     'fit_seconds': tf - t0, 'predict_seconds': tp - tf,
                     'device': 'cpu', 'asc': False, 'grp': False,
                     'tied_encoder': False,
                     'best_params': json.dumps(search.best_params_, default=str)})
    except Exception as ex:
        print(f'    [baseline warning] KernelRidge_RBF: {ex}', flush=True)
    return rows

# ----------------------------- SELF-CHECKS -----------------------------------
def _self_check(device):
    # Test exact LOO identity in primal/dual on GPU versus explicit refits.
    rng = np.random.RandomState(123)
    for n, f in [(17, 5), (7, 12)]:
        H = rng.randn(n, f).astype(np.float32)
        y = np.resize(np.arange(3, dtype=np.int64), n)
        out = _gpu_ridge_loo(H, y, H[:2], device, lams=[0.7], fixed=0.7)
        fast_mse = float(out[1][3])
        Y = np.eye(3)[y]
        explicit = []
        for i in range(n):
            keep = np.arange(n) != i
            Hm, Ym = H[keep].astype(np.float64), Y[keep]
            beta = np.linalg.solve(Hm.T @ Hm + 0.7 * np.eye(f), Hm.T @ Ym)
            explicit.append((Y[i] - H[i:i+1] @ beta) ** 2)
        exact_mse = float(np.mean(np.asarray(explicit)))
        if not np.isclose(fast_mse, exact_mse, rtol=2e-5, atol=2e-7):
            raise AssertionError(f'GPU ridge LOO check failed: fast={fast_mse}, exact={exact_mse}')
    # CPU/GPU BSR parity on a tiny fixed-depth input using identical RNG draws.
    z_np = rng.randn(32, 8).astype(np.float32)
    z_cpu = torch.as_tensor(z_np, dtype=torch.float32, device='cpu')
    z_gpu = torch.as_tensor(z_np, dtype=torch.float32, device=device)
    cpu_layers, _ = _bsr_fit(z_cpu, 321, 12, 0.01, -1e9, 3, torch.device('cpu'))
    gpu_layers, _ = _bsr_fit(z_gpu, 321, 12, 0.01, -1e9, 3, device)
    if len(cpu_layers) != len(gpu_layers):
        raise AssertionError('CPU/GPU BSR layer count differs.')
    for (wc, dc), (wg, dg) in zip(cpu_layers, gpu_layers):
        if not np.allclose(wc.numpy(), wg.detach().cpu().numpy(), rtol=5e-3, atol=5e-4):
            raise AssertionError('CPU/GPU BSR encoder weights differ.')
        if not np.allclose(dc.numpy(), dg.detach().cpu().numpy(), rtol=5e-3, atol=5e-4):
            raise AssertionError('CPU/GPU BSR decoder weights differ.')
    print('GPU self-checks passed: primal/dual exact LOO and CPU/GPU BSR parity.', flush=True)

# ----------------------------- ONE DATASET/SEED ------------------------------
def _run_one(path, seed, gpu_id):
    dataset = Path(path).stem
    device = torch.device(f'cuda:{gpu_id}')
    torch.cuda.set_device(gpu_id)
    torch.cuda.reset_peak_memory_stats(gpu_id)
    print(f'\n[{dataset} seed={seed}] assigned {torch.cuda.get_device_name(gpu_id)}', flush=True)
    kind, X, Xofficial_test, y, yofficial_test = _read_dataset(path)
    if kind == 'official':
        Xtr_raw, Xte_raw = X, Xofficial_test
        ytr, yte = y, yofficial_test
        train_indices = np.arange(len(ytr), dtype=np.int64)
        test_indices = np.arange(len(yte), dtype=np.int64)
        split_type = 'official_fixed_split_npz'
    else:
        train_indices, test_indices = train_test_split(
            np.arange(len(y)), test_size=TEST_SIZE, random_state=seed, stratify=y)
        Xtr_raw = X.iloc[train_indices].reset_index(drop=True)
        Xte_raw = X.iloc[test_indices].reset_index(drop=True)
        ytr, yte = y[train_indices], y[test_indices]
        split_type = 'seeded_stratified_holdout'
    if set(np.unique(ytr)) != set(np.unique(yte)):
        raise ValueError('Train/test class sets differ; cannot evaluate all test classes safely.')
    if len(np.unique(ytr)) < 2:
        raise ValueError('Training split has fewer than two classes.')
    np.savez_compressed(OUT_DIR / f'split_{dataset}__seed{seed}.npz',
                        train_indices=train_indices, test_indices=test_indices,
                        split_type=np.asarray(split_type))

    prep_t0 = time.perf_counter()
    Xtr, Xte = _fit_preprocessed(Xtr_raw, Xte_raw)
    prep_seconds = time.perf_counter() - prep_t0
    out = []
    if RUN_CLASSICAL_BASELINES:
        out.extend(_baseline_search(Xtr_raw, Xte_raw, ytr, yte, seed))
    # ELM/RVFL random maps and ridge/LOO heads are all evaluated on this GPU.
    out.extend(_run_randomized_baselines_gpu(Xtr, Xte, ytr, yte, seed, device))

    main_rows, history, L, k = _run_biast_variant(
        Xtr, Xte, ytr, yte, seed, device, use_asc=True, use_grp=True,
        method_prefix='BIAST')
    out.extend(main_rows)
    recon_rows = [dict(dataset=dataset, seed=seed, **h) for h in history]

    if RUN_NO_GRP_ABLATION:
        rows, hist, L2, k2 = _run_biast_variant(
            Xtr, Xte, ytr, yte, seed, device, use_asc=True, use_grp=False,
            method_prefix='BIAST_no_GRP')
        out.extend(rows)
    if RUN_NO_ASC_NO_GRP_ABLATION and Xtr.shape[1] <= MAX_NO_ASC_FEATURES:
        rows, hist, L3, k3 = _run_biast_variant(
            Xtr, Xte, ytr, yte, seed, device, use_asc=False, use_grp=False,
            method_prefix='BIAST_no_ASC_no_GRP')
        out.extend(rows)
    elif RUN_NO_ASC_NO_GRP_ABLATION:
        print(f'    [ablation note] no-ASC skipped: {Xtr.shape[1]} raw features exceeds cap {MAX_NO_ASC_FEATURES}.', flush=True)
    if RUN_INDEPENDENT_ENCODER_ABLATION:
        rows, hist, L4, k4 = _run_biast_variant(
            Xtr, Xte, ytr, yte, seed, device, use_asc=True, use_grp=True,
            tie_encoder=False, method_prefix='BIAST_independent_encoder',
            max_layers_override=L, force_fixed_depth=True)
        out.extend(rows)

    torch.cuda.synchronize(gpu_id)
    peak_mb = float(torch.cuda.max_memory_allocated(gpu_id) / (1024 ** 2))
    for row in out:
        row.setdefault('selected_biast_layers', int(L))
        row.setdefault('asc_components', int(k))
        row.setdefault('preprocessing_seconds', prep_seconds)
        row.setdefault('end_to_end_fit_seconds', row.get('fit_seconds', np.nan) + prep_seconds)
        row.update({'dataset': dataset, 'seed': seed, 'split_type': split_type,
                    'n_train': len(ytr), 'n_test': len(yte),
                    'n_features': int(Xtr.shape[1]),
                    'n_classes': int(len(np.unique(np.r_[ytr, yte]))),
                    'gpu_id': gpu_id, 'gpu_name': torch.cuda.get_device_name(gpu_id),
                    'gpu_peak_mb': peak_mb})
    del Xtr, Xte
    torch.cuda.empty_cache()
    return out, recon_rows

# ----------------------------- RESULT STATISTICS -----------------------------
def _holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted


def _aggregate_and_report():
    result_files = sorted(OUT_DIR.glob('job_*.csv'))
    if not result_files:
        raise RuntimeError('No experiment jobs completed. Inspect failures.csv.')
    results = pd.concat([pd.read_csv(p) for p in result_files], ignore_index=True)
    results.to_csv(OUT_DIR / 'results.csv', index=False)
    summary = (results.groupby(['dataset', 'method'], dropna=False)
               .agg(accuracy_mean=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'),
                    macro_f1_mean=('macro_f1', 'mean'), macro_f1_std=('macro_f1', 'std'),
                    balanced_acc_mean=('balanced_accuracy', 'mean'),
                    fit_seconds_mean=('fit_seconds', 'mean'),
                    predict_seconds_mean=('predict_seconds', 'mean'),
                    gpu_peak_mb_mean=('gpu_peak_mb', 'mean'),
                    layers_mean=('layers', 'mean'), lambda_mean=('lambda', 'mean'),
                    runs=('seed', 'nunique')).reset_index())
    summary.to_csv(OUT_DIR / 'summary_by_dataset.csv', index=False)
    wide = summary.pivot(index='dataset', columns='method', values='accuracy_mean')
    complete = [c for c in wide.columns if wide[c].notna().all()]
    stat_rows = []
    if len(complete) >= 3 and len(wide) >= 3:
        try:
            stat, pval = friedmanchisquare(*[wide[c].values for c in complete])
            stat_rows.append({'test': 'Friedman', 'comparison': 'all_complete_methods',
                              'n_datasets': len(wide), 'statistic': float(stat),
                              'p_value': float(pval), 'p_holm': np.nan})
        except Exception as ex:
            print('Friedman test skipped:', ex)
    ref = 'BIAST_full|loo'
    if ref not in wide.columns and 'BIAST_depth_2|loo' in wide.columns:
        ref = 'BIAST_depth_2|loo'
    pairs = []
    if ref in wide.columns:
        for method in wide.columns:
            if method == ref: continue
            pair = wide[[ref, method]].dropna()
            if len(pair) < 3: continue
            try:
                stat, pval = wilcoxon(pair[ref], pair[method], alternative='two-sided',
                                      zero_method='wilcox', method='auto')
                dif = pair[ref].to_numpy() - pair[method].to_numpy()
                pairs.append({'test': 'Wilcoxon', 'comparison': f'{ref} vs {method}',
                              'n_datasets': len(pair), 'statistic': float(stat),
                              'p_value': float(pval), 'mean_accuracy_difference': float(dif.mean()),
                              'median_accuracy_difference': float(np.median(dif)),
                              'wins': int((dif > 1e-12).sum()),
                              'ties': int((np.abs(dif) <= 1e-12).sum()),
                              'losses': int((dif < -1e-12).sum())})
            except Exception:
                pass
    if pairs:
        adj = _holm_adjust([x['p_value'] for x in pairs])
        for x, p_adj in zip(pairs, adj): x['p_holm'] = float(p_adj)
        stat_rows.extend(pairs)
    pd.DataFrame(stat_rows).to_csv(OUT_DIR / 'statistical_tests.csv', index=False)
    if len(complete) >= 2 and len(wide) >= 2:
        ranks = wide[complete].rank(axis=1, ascending=False, method='average')
        ranks.index.name = 'dataset'
        ranks.to_csv(OUT_DIR / 'ranks_by_dataset.csv')
        ranks.mean(axis=0).sort_values().rename('average_rank').to_csv(OUT_DIR / 'average_ranks.csv')
    best = (summary.sort_values(['dataset', 'accuracy_mean'], ascending=[True, False])
            .groupby('dataset').head(1))
    best.to_csv(OUT_DIR / 'best_method_per_dataset.csv', index=False)
    recon_files = sorted(OUT_DIR.glob('recon_*.csv'))
    if recon_files:
        pd.concat([pd.read_csv(p) for p in recon_files], ignore_index=True).to_csv(
            OUT_DIR / 'reconstruction_history.csv', index=False)
    print('\n================ BIAST GPU EXPERIMENT SUMMARY ================')
    print(summary.sort_values(['dataset', 'accuracy_mean'], ascending=[True, False])
          [['dataset', 'method', 'accuracy_mean', 'accuracy_std', 'macro_f1_mean', 'runs']]
          .to_string(index=False))
    print('\nBest method per dataset (descriptive only):')
    print(best[['dataset', 'method', 'accuracy_mean', 'accuracy_std']].to_string(index=False))
    print('\nStatistical tests:')
    print(pd.DataFrame(stat_rows).to_string(index=False) if stat_rows else 'Not enough complete data.')
    print(f'\nOutputs: {OUT_DIR}')

# ----------------------------- MAIN -------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
if NGPU < 1:
    raise RuntimeError('This runner requires CUDA. No CPU fallback is allowed.')

# Self-check on GPU 0 before launching the experiment workers.
_self_check(torch.device('cuda:0'))

files = sorted([p for ext in ('csv', 'data', 'npz') for p in DATA_DIR.rglob(f'*.{ext}')
                if OUT_DIR not in p.parents])
if MAX_DATASETS is not None:
    files = files[:MAX_DATASETS]
if not files:
    raise FileNotFoundError(f'No CSV/DATA/NPZ datasets found under {DATA_DIR}')

config = {
    'runner_version': 'GPU-1.0', 'data_dir': str(DATA_DIR), 'seeds': SEEDS,
    'test_size': TEST_SIZE, 'inner_folds': INNER_FOLDS, 'M': M, 'tau': TAU,
    'lambda_recon': LAMBDA_RECON, 'delta': DELTA, 'max_layers': MAX_LAYERS,
    'ridge_fixed': RIDGE_FIXED, 'ridge_grid': [float(x) for x in RIDGE_GRID],
    'chunk': CHUNK, 'run_classical_baselines': RUN_CLASSICAL_BASELINES,
    'baseline_search': BASELINE_SEARCH, 'run_no_grp': RUN_NO_GRP_ABLATION,
    'run_no_asc_no_grp': RUN_NO_ASC_NO_GRP_ABLATION,
    'run_independent_encoder': RUN_INDEPENDENT_ENCODER_ABLATION,
    'max_no_asc_features': MAX_NO_ASC_FEATURES,
    'target_overrides': TARGET_COLUMN_OVERRIDES, 'header_overrides': HEADER_OVERRIDES,
    'datasets': [{'path': str(p), 'bytes': p.stat().st_size,
                  'mtime_ns': p.stat().st_mtime_ns} for p in files],
}
RUN_SIGNATURE = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
meta_path = OUT_DIR / 'run_metadata.json'
if meta_path.exists():
    old = json.loads(meta_path.read_text())
    if old.get('run_signature') != RUN_SIGNATURE:
        raise RuntimeError('Output folder contains a different experiment configuration. Change OUT_DIR before running.')
metadata = {
    'run_signature': RUN_SIGNATURE, 'config': config,
    'torch': torch.__version__, 'sklearn': sklearn.__version__,
    'numpy': np.__version__, 'python': platform.python_version(),
    'platform': platform.platform(), 'gpu_count_visible': NGPU,
    'gpu_names': DEVICE_NAMES, 'gpu_jobs_workers': NWORKERS,
    'notes': ('BIAST and randomized feature baselines use CUDA; scikit-learn classical baselines use CPU. '
              'Ridge LOO is computed exactly from the training hat matrix, using one-hot squared-error selection. '
              'No test labels are used for hyperparameter selection. BIAST reconstruction lambda/delta/tau/M are fixed. '
              'This run is an exploratory benchmark; complete confirmatory tuning and reproduce published baselines before submission.')
}
meta_path.write_text(json.dumps(metadata, indent=2))

jobs = [(str(p), s) for p in files for s in SEEDS]
completed = {p.stem.replace('job_', '') for p in OUT_DIR.glob('job_*.csv')}
todo = []
for path, seed in jobs:
    key = f'{Path(path).stem}__seed{seed}'
    if key not in completed:
        todo.append((path, seed, key))
print(f'DATA_DIR: {DATA_DIR}')
print(f'Datasets: {len(files)} | Seeds: {len(SEEDS)} | Jobs: {len(jobs)} | Remaining: {len(todo)}')
print(f'Visible GPUs: {NGPU} {DEVICE_NAMES} | active GPU workers: {NWORKERS}')
print('BIAST, ELM, RVFL, DeepRVFL-style and ridge/LOO: GPU. Classical sklearn models: CPU.')

_failures = []

def _worker(rank, assigned):
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')
    for path, seed, key in assigned:
        try:
            rows, recon = _run_one(path, seed, rank)
            pd.DataFrame(rows).to_csv(OUT_DIR / f'job_{key}.csv', index=False)
            if recon:
                pd.DataFrame(recon).to_csv(OUT_DIR / f'recon_{key}.csv', index=False)
            print(f'[{key}] DONE: {len(rows)} result rows on GPU {rank}', flush=True)
        except Exception as ex:
            _failures.append({'dataset': Path(path).stem, 'seed': seed,
                              'gpu_id': rank, 'error': repr(ex),
                              'traceback': traceback.format_exc()})
            print(f'[{key}] FAILED on GPU {rank}: {ex}', flush=True)
            traceback.print_exc()
            try: torch.cuda.empty_cache()
            except Exception: pass

if todo:
    buckets = [todo[i::NWORKERS] for i in range(NWORKERS)]
    with ThreadPoolExecutor(max_workers=NWORKERS) as pool:
        futures = [pool.submit(_worker, i, buckets[i]) for i in range(NWORKERS)]
        for future in as_completed(futures): future.result()
if _failures:
    pd.DataFrame(_failures).to_csv(OUT_DIR / 'failures.csv', index=False)
elif (OUT_DIR / 'failures.csv').exists():
    (OUT_DIR / 'failures.csv').unlink()

_aggregate_and_report()
print('\nGPU run finished. Inspect failures.csv (if present), then verify fairness and reproducibility before paper claims.')
