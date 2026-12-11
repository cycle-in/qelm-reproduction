"""qelm.tests.test_tasks -- NARMA / 窗口 / 特征任务数学性质."""
from __future__ import annotations

import numpy as np

from qelm.reservoir import KickedIsingReservoir
from qelm.tasks import (local_eigentasks, make_windows, marginal,
                        narma_series, rotated_probs)
from qelm.tests.util import check


def test_narma_series():
    """式(A2) 自洽: 逐点重放递推."""
    n, T, seed = 3, 300, 7
    u, y = narma_series(n, T, seed)
    ok = True
    for t in range(n - 1, T - 1):
        s = sum(y[t - i] for i in range(n))
        ref = 0.2 * y[t] + 0.04 * s + 1.5 * u[t - (n - 1)] * u[t] + 0.001
        ok &= np.isclose(y[t + 1], ref)
    check("NARMA 递推自洽 (式 A2)", ok)
    check("u ~ Unif(0, 0.5)", u.min() >= 0 and u.max() <= 0.5)


def test_make_windows():
    """窗口第 t 行 = (u_t, u_{t-1}, ..., u_{t-L+1}) [式(A1)]."""
    u = np.arange(10, dtype=float)
    W = make_windows(u, 3)
    check("窗口首行 = (u2, u1, u0)", np.allclose(W[0], [2, 1, 0]))
    check("窗口末行 = (u9, u8, u7)", np.allclose(W[-1], [9, 8, 7]))
    check("窗口行数 = T-L+1", W.shape == (8, 3))


def test_rotated_probs_marginal():
    """基旋转正确性 (已知态) + 无别名副作用 + 边缘化归一."""
    N = 4
    # |+y> 单比特: Y 基应确定 [1,0]; X/Z 基各 [0.5,0.5]
    psi_y = np.array([np.sqrt(0.5), 1j * np.sqrt(0.5)], dtype=complex)
    check("Y 基旋转: |+y> -> [1,0] (S^dagger 后 H)",
          np.allclose(rotated_probs(psi_y, [1]), [1.0, 0.0]),
          f"{rotated_probs(psi_y, [1]).round(4)}")
    check("X 基旋转: |+y> -> [0.5,0.5]",
          np.allclose(rotated_probs(psi_y, [0]), [0.5, 0.5]))
    # 别名副作用: 输入态不得被修改
    psi = np.random.default_rng(3).normal(size=2 ** N) + 0j
    psi /= np.linalg.norm(psi)
    psi_backup = psi.copy()
    for bases in ([0] * N, [1] * N, [2] * N, [0, 1, 2, 1]):
        rotated_probs(psi, bases)
    check("无别名副作用: 输入态不变", np.allclose(psi, psi_backup))
    bases = [0, 1, 2, 1]
    pr = rotated_probs(psi, bases)
    check("旋转后概率归一", np.isclose(pr.sum(), 1.0))
    # 手工对照: 逐比特旋转矩阵作用
    ref = psi.copy().reshape((2,) * N)
    for q, b in enumerate(bases):
        T2 = np.moveaxis(ref, q, 0)
        a0, a1 = T2[0].copy(), T2[1].copy()
        if b == 1:
            a1 = -1j * a1            # S^dagger 先
        if b in (0, 1):
            T2[0] = (a0 + a1) / np.sqrt(2)
            T2[1] = (a0 - a1) / np.sqrt(2)
    check("与手工逐门对照一致", np.allclose(pr, (np.abs(ref) ** 2).reshape(-1)))
    marg = marginal(pr, N, (1, 2))
    check("边缘分布归一", np.isclose(marg.sum(), 1.0))
    check("边缘分布非负", np.all(marg >= -1e-12))


def test_eigentasks_math():
    """特征任务: V h = beta^2 G h 成立 + h 按 G 正交归一."""
    res = KickedIsingReservoir(4, seed=0)
    ets = local_eigentasks(res, n_samples=40, shots=1000)
    ok_eig = True
    ok_orth = True
    for et in ets:
        V, G, h, beta2 = et["V"], et["G"], et["h"], et["beta2"]
        for l in range(h.shape[1]):
            resid = V @ h[:, l] - beta2[l] * (G @ h[:, l])
            ok_eig &= float(np.abs(resid).max()) < 1e-8
        gram = h.T @ G @ h
        # scipy.linalg.eigh(A, B) 的归一化: h^T B h = I (G-正交归一)
        ok_orth &= np.allclose(gram, np.eye(h.shape[1]), atol=1e-8)
    check("广义特征方程 V h = beta^2 G h 成立", ok_eig)
    check("h 按 G 正交归一 (h^T G h = I)", ok_orth)
    b1 = np.concatenate([e["beta2"] for e in ets if len(e["subset"]) == 1])
    check("1-local NSR 中位数 < 2-local (低权重更可分辨)",
          np.median(b1) < np.median(
              np.concatenate([e["beta2"] for e in ets if len(e["subset"]) == 2])))


def main() -> int:
    test_narma_series()
    test_make_windows()
    test_rotated_probs_marginal()
    test_eigentasks_math()
    from qelm.tests.util import finish
    return finish("test_tasks")


if __name__ == "__main__":
    raise SystemExit(main())
