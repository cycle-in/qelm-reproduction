"""qelm.tests.test_reservoir -- 储备池基本正确性."""
from __future__ import annotations

import numpy as np

from qelm.reservoir import (KickedIsingReservoir, ReservoirHyperparams,
                            variability)
from qelm.tests.util import check


def test_bell_state():
    """Bell 对初态: 归一化 + 每对比特 (00+11)/sqrt2."""
    res = KickedIsingReservoir(4, seed=0)
    T = res._bell_state(3)
    norms = np.linalg.norm(T.reshape(-1, 3), axis=0)
    check("Bell 初态归一化", np.allclose(norms, 1.0))
    # 只允许 |0000>, |0011>? 不对: 每对独立 => |00>(x)|00, |00(x)11, |11(x)00, |11(x)11
    nz = np.count_nonzero(np.abs(T.reshape(-1, 3)[:, 0]) > 1e-12)
    check("Bell 初态支撑集 = 2^{N/2} = 4", nz == 4, f"nz={nz}")
    amps = T.reshape(-1, 3)[:, 0]
    expect = [0.5, 0, 0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0.5]
    # 支撑: |0000>(idx0), |0011>? 注意轴序: 轴0..3 = 比特0..3, 对 (0,1),(2,3)
    # 非零基矢: (0,0,0,0),(0,0,1,1),(1,1,0,0),(1,1,1,1) => 索引 0, 3, 12, 15
    ref = np.zeros(16)
    ref[[0, 3, 12, 15]] = 0.5
    check("Bell 初态振幅 = 每对 (|00>+|11>)/2 的张量积",
          np.allclose(amps, ref))


def test_unitarity():
    """kicked-Ising 块都是幺正 => 演化保范数."""
    res = KickedIsingReservoir(6, seed=3)
    U = np.random.default_rng(5).uniform(-1, 1, (7, 3))
    res.run(U)
    nrm = np.linalg.norm(res.state.reshape(-1, 7), axis=0)
    check("演化保范数 (块幺正性)", np.allclose(nrm, 1.0))


def test_observables_known_state():
    """Bell 对初态上直接读观测: X 均值 = 1 (每对比特 X_a X_b=1, 单比特 <X>=0)."""
    res = KickedIsingReservoir(4, seed=0)
    res.state = res._bell_state(2)
    F = res.observables()
    # 6N = 24 列: [X0,Y0,Z0, X1,Y1,Z1, ..., XX,YY,ZZ x 4]
    xs = F[:, 0:12:3].mean(axis=0)      # 单比特 <X>: Bell 对内两比特相反 => 0
    check("Bell 初态单比特 <X> = 0", np.allclose(xs, 0.0, atol=1e-12))
    # 6N=24 列: 前 12 列单比特 (X,Y,Z x 4), 后 12 列两比特 (XX,YY,ZZ x 4 边)
    zzs = F[:, 14:24:3].mean(axis=0)    # 边 (0,1),(1,2),(2,3),(3,0) 的 <ZZ>
    # 对 (0,1) 与 (2,3) 是 Bell 对 => ZZ = +1; 交错边无关 => 0
    check("Bell 对内 <ZZ> = 1, 交错边 = 0",
          np.allclose(zzs, [1.0, 0.0, 1.0, 0.0], atol=1e-12),
          f"zz={zzs.round(3)}")


def test_hyperparams_guard():
    """h 均值低于可积极限触发守卫 (逐样本截断在 _block_params)."""
    try:
        ReservoirHyperparams(h0=0.05)
        check("可积极限守卫触发", False)
    except ValueError:
        check("可积极限守卫触发", True)


def test_variability_positive():
    res = KickedIsingReservoir(4, seed=0)
    v = variability(res, n_samples=50)
    check("变异性非负且有限", np.all(v >= 0) and np.all(np.isfinite(v)))


def main() -> int:
    test_bell_state()
    test_unitarity()
    test_observables_known_state()
    test_hyperparams_guard()
    test_variability_positive()
    from qelm.tests.util import finish
    return finish("test_reservoir")


if __name__ == "__main__":
    raise SystemExit(main())
