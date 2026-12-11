"""qelm.reservoir -- kicked-Ising 量子储备池模拟器 [论文 I 节, 式(2)].

电路结构 (论文 Fig.1 / I 节):
    * 初态: 相邻比特 Bell 对 (|00> + |11>)/sqrt(2), 环形拓扑.
    * 每层 N/2 个两比特块, 砖墙布局:
        偶数层配对 (0,1), (2,3), ...;  奇数层 (1,2), (3,4), ..., (N-1, 0).
    * 每块实现 kicked-Ising 一步演化 (式(2): H0 = J ZZ + h Z, HK = b X):
        块 = RX(b)/2 各比特 . RZZ(J) . RZ(h)/2 各比特
        (静态部分 RZ(h) + RZZ(J), 踢 = RX(b); 每层 = 一次踢).
    * 层序列: [1 编码层 + 3 动力学层] * ceil(N/8)  (论文 I 节: 1+3 交替,
      N/2 层; n_dyn 可降为 1 适配真机深度预算).
    * 超参数 (论文表 I): a_in=0.2, b ~ N(0.707, 0.031),
      h ~ N(0.683, 0.034), J ~ N(0.237, 0.038), 每块独立采样后冻结;
      h 截断到 > 0.1 避开可积极限 (h=0 的横场 Ising 可 Jordan-Wigner 求解).
    * 编码块: b = a_in * u[i] (每块喂一个输入元素); 动力学块: b ~ N(b0, db).
    * 观测量: 单比特 X/Y/Z + 环形近邻 XX/YY/ZZ, 共 M = 6N.

比特约定: MSB 张量轴 (轴 q = 比特 q), 复振幅态矢量.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class ReservoirHyperparams:
    """论文表 I 超参数 (默认值 = 论文选定的工作点)."""
    a_in: float = 0.2
    b0: float = 0.707
    db: float = 0.031
    h0: float = 0.683
    dh: float = 0.034
    J0: float = 0.237
    dJ: float = 0.038
    h_floor: float = 0.1      # h 下限 (避开可积极限)

    def __post_init__(self):
        # 论文只要求逐样本 h > 0.1 (由 Reservoir._block_params 的 maximum 实现);
        # 分布级守卫仅拦均值本身贴近可积极限的配置 (如 h0=0).
        if self.h0 < self.h_floor:
            raise ValueError("h 均值低于可积极限 h_floor, 参数不合理")


PAPER_HYPERPARAMS = ReservoirHyperparams()
"""论文表 I 的选定工作点 (所有实验共用, 见论文 II 节)."""


class KickedIsingReservoir:
    """kicked-Ising 储备池: run(U) -> 观测量矩阵 (B, 6N)."""

    def __init__(self, N: int, hp: ReservoirHyperparams = PAPER_HYPERPARAMS,
                 seed: int = 0):
        if N % 2 != 0:
            raise ValueError(f"N 须为偶数 (Bell 对配对), 得到 N={N}")
        if N < 2:
            raise ValueError("N >= 2 要求")
        self.N = N
        self.hp = hp
        self.rng = np.random.default_rng(seed)
        self.state: Optional[np.ndarray] = None       # (2,)*N + (B,)
        self._param_cache: Dict[int, Tuple[np.ndarray, ...]] = {}

    # -------------------------------------------------------------- 拓扑与参数
    def _pairs(self, layer_idx: int) -> List[Tuple[int, int]]:
        """砖墙配对: 偶数层 (0,1),(2,3)...; 奇数层 (1,2),(3,4)...(N-1,0)."""
        N = self.N
        if layer_idx % 2 == 0:
            return [(i, i + 1) for i in range(0, N, 2)]
        return [((i + 1) % N, (i + 2) % N) for i in range(0, N, 2)]

    def _block_params(self, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """第 k 层的 (J, h, b_dyn) 数组 (每块独立, 采样后冻结缓存)."""
        if k not in self._param_cache:
            rng = self.rng
            nb = self.N // 2
            J = rng.normal(self.hp.J0, self.hp.dJ, nb)
            h = np.maximum(rng.normal(self.hp.h0, self.hp.dh, nb), self.hp.h_floor)
            b = rng.normal(self.hp.b0, self.hp.db, nb)
            self._param_cache[k] = (J, h, b)
        return self._param_cache[k]

    # -------------------------------------------------------------- 态矢量门
    def _bell_state(self, B: int) -> np.ndarray:
        """Bell 对环形初态: (|00>+|11>)_{(0,1)} (x) (|00>+|11>)_{(2,3)} ..."""
        N = self.N
        T = np.zeros((2,) * N + (B,), dtype=np.complex128)
        amp = 2.0 ** (-(N // 2) / 2.0)
        for bits in product((0, 1), repeat=N // 2):
            idx = tuple(b for pair in bits for b in (pair, pair))
            T[idx] = amp
        return T

    @staticmethod
    def _rx(T: np.ndarray, q: int, ang) -> np.ndarray:
        """RX(ang) = exp(-i ang X / 2); ang 可为 (B,) 逐样本 (编码块)."""
        c, s = np.cos(np.asarray(ang) / 2), np.sin(np.asarray(ang) / 2)
        T2 = np.moveaxis(T, q, 0)
        a0, a1 = T2[0].copy(), T2[1].copy()
        T2[0] = c * a0 - 1j * s * a1
        T2[1] = -1j * s * a0 + c * a1
        return T

    @staticmethod
    def _rz(T: np.ndarray, q: int, ang) -> np.ndarray:
        T2 = np.moveaxis(T, q, 0)
        T2[0] *= np.exp(-0.5j * np.asarray(ang))
        T2[1] *= np.exp(0.5j * np.asarray(ang))
        return T

    def _apply_block(self, T: np.ndarray, a: int, b: int, J, h, bx, by
                     ) -> np.ndarray:
        """两比特块: RX(b)/2 各比特 -> RZZ(J) -> RZ(h)/2 各比特 [式(2)].

        RZZ(J): |00>,|11> 相位 e^{-iJ}; |01>,|10> 相位 e^{+iJ}.
        常数相位不影响观测量, 故不含全局相位项.
        """
        T = self._rx(T, a, bx)
        T = self._rx(T, b, by)
        T2 = np.moveaxis(T, [a, b], [0, 1])
        T2[0, 0] *= np.exp(-1j * np.asarray(J))
        T2[1, 1] *= np.exp(-1j * np.asarray(J))
        T2[0, 1] *= np.exp(1j * np.asarray(J))
        T2[1, 0] *= np.exp(1j * np.asarray(J))
        T = self._rz(T, a, h)
        T = self._rz(T, b, h)
        return T

    # -------------------------------------------------------------- 前向
    def run(self, U: np.ndarray, n_dyn: int = 3) -> np.ndarray:
        """前向: 输入矩阵 -> 观测量矩阵 (B, 6N).

        Parameters
        ----------
        U : (B, L) 输入, L <= N/2 (每编码层元素数; 论文 A1: L = N/2).
        n_dyn : 每个编码层后的动力学层数 (论文 = 3; 真机深度预算可降为 1).

        输入元素在编码层按块分配: 第 i 块得 U[:, i mod L] (循环).
        """
        B, L = U.shape
        T = self._bell_state(B)
        n_rep = int(np.ceil(self.N / 8))
        for r in range(n_rep):
            plan = [("enc", 4 * r)] + [("dyn", 4 * r + 1 + d)
                                        for d in range(n_dyn)]
            for kind, k in plan:
                pairs = self._pairs(k)
                J, h, b_dyn = self._block_params(k)
                for g, (a, b) in enumerate(pairs):
                    if kind == "enc":
                        u = U[:, g % L] * self.hp.a_in
                        bx = by = u
                    else:
                        bx = by = np.full(B, b_dyn[g])
                    T = self._apply_block(T, a, b,
                                          np.full(B, J[g]), np.full(B, h[g]),
                                          bx, by)
        self.state = T
        return self.observables()

    # -------------------------------------------------------------- 观测量
    def observables(self) -> np.ndarray:
        """(B, 6N): 每比特 X/Y/Z + 环形近邻对 XX/YY/ZZ [论文 I 节 / 附录 A]."""
        if self.state is None:
            raise RuntimeError("先调用 run()")
        T = self.state
        N, B = self.N, T.shape[-1]
        feats: List[np.ndarray] = []
        for q in range(N):
            T2 = np.moveaxis(T, q, 0)
            a0 = T2[0].reshape(-1, B)
            a1 = T2[1].reshape(-1, B)
            feats.append(2 * (a0 * a1.conj()).real.sum(0))          # <X>
            feats.append(-2 * (a0 * a1.conj()).imag.sum(0))         # <Y>
            feats.append(((np.abs(a0) ** 2).sum(0)
                          - (np.abs(a1) ** 2).sum(0)))              # <Z>
        for q in range(N):
            r = (q + 1) % N
            T2 = np.moveaxis(T, [q, r], [0, 1])
            a00 = T2[0, 0].reshape(-1, B)
            a01 = T2[0, 1].reshape(-1, B)
            a10 = T2[1, 0].reshape(-1, B)
            a11 = T2[1, 1].reshape(-1, B)
            xx = 2 * (a00 * a11.conj() + a01 * a10.conj()).real.sum(0)
            # <Y_a Y_b> = -2 Re(a00 a11*) + 2 Re(a01 a10*) (Y(x)Y 实矩阵)
            yy = 2 * (a01 * a10.conj() - a00 * a11.conj()).real.sum(0)
            # <Z_a Z_b> = |a00|^2 - |a01|^2 - |a10|^2 + |a11|^2
            # (旧实现此处写成 (|a00|^2+|a01|^2)-(|a10|^2+|a11|^2) = <Z_a>,
            #  是单比特期望的重复而非关联子 -- 已修复, 见讲解III bug 复盘)
            zz = ((np.abs(a00) ** 2 - np.abs(a01) ** 2).sum(0)
                  - (np.abs(a10) ** 2 - np.abs(a11) ** 2).sum(0))
            feats.extend([xx, yy, zz])
        return np.stack(feats, axis=1)


def variability(res: KickedIsingReservoir, n_samples: int = 200,
                seed: int = 0) -> np.ndarray:
    """论文式(3): Var_u[<R_i>(u)], u ~ Unif(-1, 1); 返回每观测量 (6N,)."""
    rng = np.random.default_rng(seed)
    L = res.N // 2
    U = rng.uniform(-1, 1, (n_samples, L))
    return res.run(U).var(axis=0)


__all__ = ["KickedIsingReservoir", "ReservoirHyperparams", "PAPER_HYPERPARAMS",
           "variability"]
