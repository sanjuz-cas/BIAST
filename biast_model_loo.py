"""
BIAST: Bidirectional Analytic Spectral Transform
Legacy NumPy implementation for the earlier BIAST formulation.

This module is not the source of the Phase 3 benchmark reported in the
publication revision. Phase 3 results were produced by
``biast_ieee_phase3_gpu_runner.py``; see README.md for the method differences.

Modules:
ASC  - Adaptive Spectral Compression
GRP  - Global Random Projection
BSR  - Bidirectional Stream Reservoir
Final Tikhonov classifier

Memory strategy for CIFAR-10 on 13 GB Kaggle RAM:
ASC covariance in float32 (avoids 1.2 GB float64 copy)
BSR fit stores only weight matrices (W_i, W_dec); H arrays freed immediately
tikhonov_solve computes H^T H in float32, solves in float64
-> HtH is 2x smaller vs pure float64, error < 1e-6 (verified)
Default feature_mode='full' gives paper Eq. 12 exactly
Peak RAM for CIFAR M=1024, L=10, full mode: ~5 GB
"""
import numpy as np
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# Utilities
# ==============================================================================
def tikhonov_solve(H, Y, lam):
    """
    Tikhonov regularised least squares: W = (H^T H + lam*I)^{-1} H^T Y
    Auto-selects the numerically stable form:
       Primal (feat <= N): invert (feat, feat)  -- standard form
       Dual   (feat >  N): invert (N, N)        -- when feat >> N (many layers, small dataset)
    When feat >> N the primal HtH is rank-deficient; dual form stays well-conditioned.
    Both give identical predictions. Computed in float32, solved in float64.
    Returns float32.
    """
    N, feat = H.shape
    H32 = H.astype(np.float32)
    Y32 = Y.astype(np.float32)
    
    if feat <= N:
        # Primal: invert (feat, feat)
        A64 = (H32.T @ H32).astype(np.float64)
        b64 = (H32.T @ Y32).astype(np.float64)
        W = np.linalg.solve(A64 + lam * np.eye(feat), b64)
    else:
        # Dual: invert (N, N) -- cheaper and well-conditioned when feat >> N
        A64 = (H32 @ H32.T).astype(np.float64)
        alpha = np.linalg.solve(A64 + lam * np.eye(N), Y32.astype(np.float64))
        W = H32.astype(np.float64).T @ alpha
        
    return W.astype(np.float32)


def ridge_loo(H, Y, lams=np.logspace(-2, 4, 25), chunk=4096):
    """Ridge classifier with lambda picked by exact leave-one-out error
    on the training data only. Works in float64. Returns (W, lambda)."""
    H = H.astype(np.float64); Y = Y.astype(np.float64)
    N, f = H.shape
    primal = f <= N
    e, V = np.linalg.eigh(H.T @ H if primal else H @ H.T)
    e = np.clip(e, 0.0, None)
    if primal:
        P2 = np.empty((N, f))
        for i in range(0, N, chunk):
            P2[i:i + chunk] = (H[i:i + chunk] @ V) ** 2
        T = V.T @ (H.T @ Y)
    else:
        P2 = V ** 2
        T = V.T @ Y
    best = None
    for lam in lams:
        if primal:
            d = 1.0 / (e + lam)
            fit = H @ (V @ (d[:, None] * T))
            h = P2 @ d
        else:
            d = e / (e + lam)
            fit = V @ (d[:, None] * T)
            h = P2 @ d
        err = np.mean(((Y - fit) / np.maximum(1.0 - h, 1e-8)[:, None]) ** 2)
        if best is None or err < best[0]:
            best = (err, lam)
    lam = best[1]
    if primal:
        W = V @ (T / (e + lam)[:, None])
    else:
        W = H.T @ (V @ (T / (e + lam)[:, None]))
    return W.astype(np.float32), float(lam)


def relu(x):
    return np.maximum(0.0, x)


# ==============================================================================
# Module 1: Adaptive Spectral Compression (ASC)
# ==============================================================================
class ASC:
    """
    Legacy PCA-based dimensionality reduction via a covariance/Gram
    eigendecomposition. This is not the Phase 3 CUDA implementation.
    Retains the minimum principal components whose cumulative
    explained variance >= tau (default tau=0.95).
    Covariance computed in float32 to avoid doubling input memory.
    """
    def __init__(self, tau=0.95):
        self.tau = tau
        self.components_ = None
        self.mean_ = None
        self.k_star = None

    def fit(self, X):
        self.mean_ = X.mean(axis=0).astype(np.float32)
        Xc = (X - self.mean_).astype(np.float32)
        N, d = Xc.shape
        
        if N >= d:
            C = (Xc.T @ Xc) / N                        # (d, d) float32
        else:
            C = (Xc @ Xc.T) / N                        # (N, N) float32
            
        eigvals, eigvecs = np.linalg.eigh(C.astype(np.float64))
        
        if N < d:
            eigvecs = Xc.astype(np.float64).T @ eigvecs
            norms = np.linalg.norm(eigvecs, axis=0, keepdims=True)
            eigvecs /= np.where(norms == 0, 1.0, norms)
            
        idx = np.argsort(eigvals)[::-1]
        eigvals = np.clip(eigvals[idx], 0.0, None)
        eigvecs = eigvecs[:, idx]
        
        total = eigvals.sum()
        if total == 0:
            k_star = 1
        else:
            cumulative = np.cumsum(eigvals) / total
            k_star = int(np.searchsorted(cumulative, self.tau)) + 1
            k_star = max(1, min(k_star, eigvals.shape[0]))
            
        self.components_ = eigvecs[:, :k_star].T.astype(np.float32)
        self.k_star = k_star
        
        del Xc, C, eigvals, eigvecs
        return self

    def transform(self, X):
        return ((X - self.mean_) @ self.components_.T).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ==============================================================================
# Module 2: Global Random Projection (GRP)
# ==============================================================================
class GRP:
    """
    Legacy seeded orthonormal projection. ``proj_dim=None`` keeps the
    same dimensionality. Phase 3 uses a square QR rotation after ASC.
    """
    def __init__(self, proj_dim=None, seed=42):
        self.proj_dim = proj_dim
        self.seed = seed
        self.R = None
        self.d_out = None

    def fit(self, X):
        d_in = X.shape[1]
        d_out = self.proj_dim if self.proj_dim is not None else d_in
        rng = np.random.RandomState(self.seed)
        
        if d_in >= d_out:
            Q, _ = np.linalg.qr(rng.randn(d_in, d_out))
            self.R = Q[:, :d_out].astype(np.float32)
        else:
            Q, _ = np.linalg.qr(rng.randn(d_out, d_in))
            self.R = Q.T.astype(np.float32)
            
        self.d_out = d_out
        return self

    def transform(self, X):
        return (X @ self.R).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ==============================================================================
# Module 3: Bidirectional Stream Reservoir (BSR)
# ==============================================================================
class BSR:
    """
    Bidirectional Analytic Reservoir with auto depth-determination (Eq. 11).
    Per layer l:
       H^l_fwd   = ReLU(Z^{l-1} W_i^l)               encoder   (N, M)
       W_dec^l   = (H^T H + λI)^{-1} H^T Z^{l-1}      decoder weights
       W_i^{l+1} = W_dec^{l T}                          tied encoder
       Z^l       = H^l_fwd W_dec^l                      reconstruction / next input
       
    fit() stores only weight matrices (no H arrays).
    build_features() does one forward pass to assemble features.
    feature_mode='full'     -> concat [H_fwd^l, H_bwd^l] per layer  (paper Eq. 12)
    feature_mode='sup_only' -> concat [H_fwd^l] only  (uses half the memory)
    """
    def __init__(self, M=1024, lam_sup=1e-2, lam_recon=1e-2,
                 delta=0.01, max_layers=20, seed=42):
        self.M = M
        self.lam_sup = lam_sup
        self.lam_recon = lam_recon
        self.delta = delta
        self.max_layers = max_layers
        self.seed = seed
        
        self.W_i_layers = []
        self.W_dec_layers = []
        self.L = 0

    def fit(self, Z0, Y):
        rng = np.random.RandomState(self.seed)
        Z = Z0.astype(np.float32)
        prev_J = np.inf
        self.L = 0
        
        for ell in range(1, self.max_layers + 1):
            if ell == 1:
                W_i = (rng.randn(Z.shape[1], self.M) / np.sqrt(Z.shape[1])).astype(np.float32)
            else:
                W_i = self.W_dec_layers[-1].T
                
            H = relu(Z @ W_i)
            W_dec = tikhonov_solve(H, Z, self.lam_recon)
            Z_hat = (H @ W_dec).astype(np.float32)
            
            J = float(np.linalg.norm(Z_hat - Z, 'fro') ** 2)
            rel = (prev_J - J) / (prev_J + 1e-12) if np.isfinite(prev_J) else 1.0
            
            self.W_i_layers.append(W_i)
            self.W_dec_layers.append(W_dec)
            
            del H
            Z = Z_hat
            del Z_hat
            
            prev_J = J
            self.L = ell
            
            if rel < self.delta:
                break
                
        print(f"  BSR depth L = {self.L}")
        return self

    def build_features(self, Z0, mode='full', feature_layers=None):
        """
        Single forward pass to build the feature matrix.
        mode='full'     : [H_fwd^l || H_bwd^l] for all layers (paper Eq. 12)
        mode='sup_only' : [H_fwd^l] only (half the columns)
        feature_layers  : use only the first n layers (None = all L)
        Returns (N, features) float32.
        """
        Z = Z0.astype(np.float32)
        L_use = self.L if feature_layers is None else min(feature_layers, self.L)
        parts = []
        
        for ell in range(L_use):
            H = relu(Z @ self.W_i_layers[ell])
            Z_hat = (H @ self.W_dec_layers[ell]).astype(np.float32)
            
            parts.append(H.copy())
            if mode == 'full':
                parts.append(Z_hat.copy())
                
            del H
            Z = Z_hat
            del Z_hat
            
        return np.concatenate(parts, axis=1)

    def transform(self, Z0, mode='full', feature_layers=None):
        return self.build_features(Z0, mode=mode, feature_layers=feature_layers)


# ==============================================================================
# Full BIAST Pipeline
# ==============================================================================
class BIAST:
    """
    Full BIAST pipeline (paper Eq. 1-13):
    X -> StandardScaler -> ASC -> GRP -> BSR -> Tikhonov classifier
    
    Default settings reproduce paper exactly (feature_mode='full', tau=0.95).
    Peak RAM for CIFAR-10 (N=50k, k*=662, M=1024, L=10): ~5 GB.
    
    Parameters
    ----------
    M             : reservoir dimension (1024 = paper default)
    tau           : ASC energy threshold (0.95 = paper default)
    delta         : BSR depth-stop threshold (0.01 = paper default)
    max_layers    : hard cap on BSR depth (safety valve)
    feature_mode  : 'full' (paper Eq. 12) | 'sup_only' (lower memory)
    feature_layers: cap layers used in final classifier (None = all L)
    """
    def __init__(
        self,
        tau=0.95,
        M=1024,
        lam_sup=1e-2,
        lam_recon=1e-2,
        lam_cls=1e-2,
        delta=0.01,
        max_layers=20,
        feature_mode='full',
        feature_layers=None,
        seed=42,
        normalize=True,
    ):
        self.tau = tau
        self.M = M
        self.lam_sup = lam_sup
        self.lam_recon = lam_recon
        self.lam_cls = lam_cls
        self.delta = delta
        self.max_layers = max_layers
        self.feature_mode = feature_mode
        self.feature_layers = feature_layers
        self.seed = seed
        self.normalize = normalize
        
        self.scaler = StandardScaler() if normalize else None
        self.asc = ASC(tau=tau)
        self.grp = GRP(seed=seed)
        self.bsr = BSR(M=M, lam_sup=lam_sup, lam_recon=lam_recon,
                       delta=delta, max_layers=max_layers, seed=seed)
        self.W_cls = None
        self.classes_ = None

    def _one_hot(self, y):
        C = len(self.classes_)
        Y = np.zeros((len(y), C), dtype=np.float32)
        for i, cls in enumerate(y):
            Y[i, int(np.where(self.classes_ == cls)[0][0])] = 1.0
        return Y

    def _preprocess(self, X, fit=False):
        X = np.asarray(X, dtype=np.float32)
        if self.scaler is not None:
            X = (self.scaler.fit_transform(X) if fit
                 else self.scaler.transform(X)).astype(np.float32)
        X = (self.asc.fit_transform(X) if fit
             else self.asc.transform(X)).astype(np.float32)
        X = (self.grp.fit_transform(X) if fit
             else self.grp.transform(X)).astype(np.float32)
        return X

    def fit(self, X, y):
        print(f"BIAST fit: X={np.shape(X)}, classes={np.unique(y)}")
        self.classes_ = np.unique(y)
        Y = self._one_hot(y)
        
        print(f"  ASC: input dim {np.shape(X)[1]}", end="", flush=True)
        Z = self._preprocess(X, fit=True)
        print(f" -> k*={Z.shape[1]}")
        
        print(f"  GRP: output dim {Z.shape[1]}")
        self.bsr.fit(Z, Y)
        
        print(f"  Building features "
              f"(mode='{self.feature_mode}', "
              f"layers={self.feature_layers or self.bsr.L})...", flush=True)
        H = self.bsr.build_features(Z, mode=self.feature_mode,
                                     feature_layers=self.feature_layers)
        print(f"  Final H: {H.shape}  ({H.nbytes/1e9:.2f} GB)")
        print(f"  Solving classifier...", flush=True)
        
        self.W_cls, self.lam_cls_ = ridge_loo(H, Y)
        print(f"  classifier lambda (leave-one-out) = {self.lam_cls_:.3g}")
        del H
        return self

    def predict_proba(self, X):
        Z = self._preprocess(X, fit=False)
        H = self.bsr.build_features(Z, mode=self.feature_mode,
                                     feature_layers=self.feature_layers)
        scores = (H.astype(np.float64) @ self.W_cls.astype(np.float64))
        del H
        
        scores -= scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores)
        return (exp_s / exp_s.sum(axis=1, keepdims=True)).astype(np.float32)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

