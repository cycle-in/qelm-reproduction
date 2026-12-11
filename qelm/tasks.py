"""qelm.tasks -- NARMA 时间序列 / 滚动窗口 / 岭回归读出 / 局部特征任务.

NARMA-n [论文附录 A, 式(A2)]:
    y_{t+1} = 0.2 y_t + 0.04 (sum_{i=0}^{n-1} y_{t-i})
              + 1.5 u_{t-(n-1)} u_t + 0.001,   u_t ~ Unif(0, 0.5)
    喂给模型的是 u~ = 2u - 1 ~ Unif(-1, 1);
    滚动窗口 L = N/2 [式(A1)]; R^2 = 1 - MSE / Var[y].

局部特征任务 [论文附录 A "Local eigentasks analysis", 源自 Hu et al. PRX]:
    对每个局域子集 S (单比特 {i} 或近邻对 {i,i+1}), 用随机 Pauli 基测量
    (经典阴影) 得到概率向量 p~(u) in R^K, K = 2^|S|:
        V = E_u[Cov(p~(u) - p(u))]   (噪声协方差; 泊松采样 => diag(p)/S)
        G = E_u[p(u) p(u)^T]         (信号 Gram)
    解广义特征问题 V h = beta^2 G h [式(A6)]:
        特征向量 h = 特征任务方向, NSR = beta^2; 截断 beta^2 <= S [式(A4)].
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import eigh


# ------------------------------------------------------------------ NARMA
def narma_series(n: int, T: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """NARMA-n 参考序列 [式(A2)], 返回 (u (T,), y (T,))."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 0.5, T)
    y = np.zeros(T)
    for t in range(n - 1, T - 1):
        s = sum(y[t - i] for i in range(n))
        y[t + 1] = 0.2 * y[t] + 0.04 * s + 1.5 * u[t - (n - 1)] * u[t] + 0.001
    return u, y


def make_windows(u_tilde: np.ndarray, L: int) -> np.ndarray:
    """滚动窗口 [式(A1)]: (T,) -> (T-L+1, L), 第 t 行 = (u_t, ..., u_{t-L+1})."""
    T = len(u_tilde)
    W = np.zeros((T - L + 1, L))
    for k in range(L):
        W[:, k] = u_tilde[L - 1 - k: T - k]
    return W


def narma_task(res, n_order: int, L: Optional[int] = None,
               T_init: int = 100, T_train: int = 250, T_test: int = 250,
               lam: float = 1e-6, seed: int = 0):
    """完整 NARMA-n 评测 [论文 III 节协议], 返回 (R2_train, R2_test, y_test, yhat)."""
    L = L if L is not None else res.N // 2
    u, y = narma_series(n_order, T_init + T_train + T_test + L, seed)
    ut = 2 * u - 1
    W = make_windows(ut, L)
    # 窗口行 k 对应时刻 t = k + L - 1, 目标 = y_{t+1} = y[k + L]
    Yt = y[L: L + len(W)]
    n_valid = min(len(W), len(Yt))
    W, Yt = W[:n_valid], Yt[:n_valid]
    W, Yt = W[T_init:], Yt[T_init:]
    F = res.run(W)
    n_tr = min(T_train, len(F))
    Ftr, Ytr = F[:n_tr], Yt[:n_tr]
    Fte, Yte = F[n_tr:n_tr + T_test], Yt[n_tr:n_tr + T_test]
    A = np.hstack([np.ones((len(Ftr), 1)), Ftr])
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Ytr)
    Ate = np.hstack([np.ones((len(Fte), 1)), Fte])
    yhat = Ate @ w
    r2 = 1 - np.mean((Yte - yhat) ** 2) / np.var(Yte)
    r2tr = 1 - np.mean((Ytr - A @ w) ** 2) / np.var(Ytr)
    return r2tr, r2, Yte, yhat


# ------------------------------------------------------- 随机 Pauli 基测量
def rotated_probs(psi: np.ndarray, bases: Sequence[int]) -> np.ndarray:
    """把态矢量旋转到各比特所选 Pauli 基, 返回计算基概率向量 (2^N,).

    bases: 0 = X 基 (H), 1 = Y 基 (S^dagger 后 H), 2 = Z 基 (不动).

    【修复记录】旧版两个 bug:
      (a) 就地写入 reshape 视图 => 修改调用方的态 (别名副作用):
          local_eigentasks 逐样本测量会渐进破坏共享 res.state,
          全部本地特征任务数字作废; 现在先 copy.
      (b) Y 基门序错: H 后加 S^dagger 相位对 Z 基概率不可观测 =>
          实际测的是 X 基; 正确顺序是先 S^dagger 再 H
          (硬件侧 build_qelm_qprog 一直是对的: RZ(-pi/2) -> H).
    """
    N = len(bases)
    T = np.array(psi, dtype=complex).reshape((2,) * N)   # copy, 防别名副作用
    for q in range(N):
        if bases[q] == 1:          # Y 基: 先 S^dagger (相位), 再 H
            T2 = np.moveaxis(T, q, 0)
            a0, a1 = T2[0].copy(), T2[1].copy()
            T2[0] = a0
            T2[1] = -1j * a1                      # S^dagger
        if bases[q] in (0, 1):     # X 基: 仅 H; Y 基: S^dagger 后补 H
            T2 = np.moveaxis(T, q, 0)
            a0, a1 = T2[0].copy(), T2[1].copy()
            T2[0] = (a0 + a1) / np.sqrt(2)
            T2[1] = (a0 - a1) / np.sqrt(2)
    return (np.abs(T) ** 2).reshape(-1)


def marginal(p_full: np.ndarray, N: int, S: Sequence[int]) -> np.ndarray:
    """全概率向量 (2^N,) -> 子集 S 上的边缘分布 (2^|S|,).

    比特 q 在 S 中的位置取该比特取值, 其余比特求和.
    """
    K = 2 ** len(S)
    Tp = p_full.reshape((2,) * N)
    marg = np.zeros(K)
    for pos in range(K):
        bits = format(pos, f"0{len(S)}b")
        sel = tuple(int(bits[S.index(q)]) if q in S else slice(None)
                    for q in range(N))
        marg[pos] = Tp[sel].sum()
    return marg


# ------------------------------------------------------------------ 特征任务
def local_eigentasks(res, n_samples: int = 200, shots: int = 1000,
                     seed: int = 0,
                     subsets: Optional[List[Sequence[int]]] = None) -> List[dict]:
    """在局域子集上解广义特征问题 V h = beta^2 G h [论文附录 A / 式(A6)].

    每样本每比特独立随机选 Pauli 基 (经典阴影); 概率从精确态得出,
    噪声口径 = 泊松采样 (V = diag(p)/shots).
    返回 list of dict(subset, h (K,K 列=特征任务), beta2 (K,), G, V),
    按 beta2 升序排列.
    """
    rng = np.random.default_rng(seed)
    N = res.N
    if subsets is None:
        subsets = [(i,) for i in range(N)] + [(i, (i + 1) % N) for i in range(N)]
    L = N // 2
    U = rng.uniform(-1, 1, (n_samples, L))
    res.run(U)
    T = res.state                       # (2,)*N + (B,)
    bases = rng.integers(0, 3, size=(n_samples, N))
    probs = [rotated_probs(T[..., s], bases[s]) for s in range(n_samples)]
    results = []
    for S in subsets:
        K = 2 ** len(S)
        p = np.stack([marginal(probs[s], N, S) for s in range(n_samples)])
        V = np.diag(p.mean(axis=0) / shots)
        G = (p[:, :, None] * p[:, None, :]).mean(axis=0)
        beta2, h = eigh(V, G)
        order = np.argsort(beta2)
        results.append(dict(subset=S, h=h[:, order], beta2=beta2[order],
                            G=G, V=V))
    return results


def eigentask_features(res, et_results: List[dict], U: np.ndarray,
                       shots: int = 1000, seed: int = 0) -> np.ndarray:
    """特征任务投影特征矩阵 (B, K_total): p~(u) 经 h 投影 [论文附录 A].

    每样本: 随机 Pauli 基 -> 子集边缘分布 -> 泊松采样 -> h^T p~.
    """
    rng = np.random.default_rng(seed)
    N = res.N
    res.run(U)
    T = res.state
    bases = rng.integers(0, 3, size=(len(U), N))
    feats = []
    for s in range(len(U)):
        pr = rotated_probs(T[..., s], bases[s])
        row = []
        for et in et_results:
            S = et["subset"]
            marg = marginal(pr, N, S)
            counts = rng.multinomial(shots, marg / marg.sum())
            row.append(et["h"].T @ (counts / shots))
        feats.append(np.concatenate(row))
    return np.stack(feats)


def nsr_cutoff(et_results: List[dict], shots: int) -> List[dict]:
    """NSR 截断 [论文式(A4)]: 只保留 beta2 <= shots 的特征任务."""
    out = []
    for et in et_results:
        keep = et["beta2"] <= shots
        out.append(dict(subset=et["subset"], h=et["h"][:, keep],
                        beta2=et["beta2"][keep]))
    return out


__all__ = ["narma_series", "make_windows", "narma_task", "rotated_probs",
           "marginal", "local_eigentasks", "eigentask_features", "nsr_cutoff"]
