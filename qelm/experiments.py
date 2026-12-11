"""qelm.experiments -- 四组本地实验 [论文 II/III 节协议的复现].

    exp1_concentration  集中效应: 变异性 vs 比特数 (论文表1超参 vs 强表达对照)
    exp2_narma          NARMA-n: R^2 vs 任务阶 (论文图 3a 小规模)
    exp3_eigentasks     局部特征任务: NSR 分布 / 截断 / 下游对比 (论文图 4 小规模)
    exp4_pareto         多目标扫描: (变异性, NARMA 累计 R^2) (论文图 2 小规模)

CLI (经 run_qelm.py): python run_qelm.py [--quick]
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from qelm.reservoir import (KickedIsingReservoir, ReservoirHyperparams,
                            variability)
from qelm.tasks import (eigentask_features, local_eigentasks, narma_task,
                        nsr_cutoff)

HERE = os.path.dirname(os.path.abspath(__file__))


def exp1_concentration(quick: bool = False) -> list:
    print("\n[1] 集中效应: 变异性 vs 比特数 (论文表1超参数 vs 强表达对照)")
    Ns = [4, 6, 8] if quick else [4, 6, 8, 10, 12]
    rows = []
    for tag, hp in (("论文表1", ReservoirHyperparams()),
                    ("强表达(大耦合)", ReservoirHyperparams(
                        a_in=1.0, b0=1.5, db=0.3, h0=1.5, dh=0.3,
                        J0=1.5, dJ=0.3))):
        for N in Ns:
            res = KickedIsingReservoir(N, seed=0, hp=hp)
            v = variability(res, n_samples=100)
            rows.append(dict(tag=tag, N=N, var_mean=float(v.mean()),
                             var_max=float(v.max())))
            print(f"    {tag:10s} N={N:2d}: 变异性 均值 {v.mean():.2e}  "
                  f"最大 {v.max():.2e}")
    return rows


def exp2_narma(quick: bool = False) -> list:
    print("\n[2] NARMA-n (N=8, 论文表1超参数), R^2 vs 任务阶")
    res = KickedIsingReservoir(8, seed=0)
    out = []
    for n in ([2, 4, 6] if quick else [2, 3, 4, 5, 6]):
        r2tr, r2, _, _ = narma_task(res, n)
        out.append(dict(n=n, r2_train=float(r2tr), r2_test=float(r2)))
        print(f"    NARMA-{n}: R2 train {r2tr:.3f}  test {r2:.3f}")
    return out


def exp3_eigentasks(quick: bool = False) -> dict:
    print("\n[3] 局部特征任务分析 (N=8, shots=1000)")
    res = KickedIsingReservoir(8, seed=0)
    ets = local_eigentasks(res, n_samples=60 if quick else 120, shots=1000)
    n_total = sum(len(e["beta2"]) for e in ets)
    n_res = sum(int((e["beta2"] <= 1000).sum()) for e in ets)
    b1 = np.concatenate([e["beta2"] for e in ets if len(e["subset"]) == 1])
    b2 = np.concatenate([e["beta2"] for e in ets if len(e["subset"]) == 2])
    print(f"    1-local: {len(b1)} 个方向, NSR 中位数 {np.median(b1):.4f}, "
          f"可分辨(beta2<=shots) {int((b1 <= 1000).sum())}")
    print(f"    2-local: {len(b2)} 个方向, NSR 中位数 {np.median(b2):.4f}, "
          f"可分辨 {int((b2 <= 1000).sum())}")
    print(f"    合计可分辨 {n_res}/{n_total}")
    return dict(n_total=n_total, n_resolvable=n_res,
                beta2_1local=b1.round(6).tolist(),
                beta2_2local=b2.round(6).tolist())


def exp4_pareto(quick: bool = False) -> list:
    print("\n[4] 多目标扫描: (变异性, NARMA 累计 R^2) 随超参数")
    grid = [0.2, 0.6] if quick else [0.2, 0.5, 0.8, 1.2]
    rows = []
    for a_in in grid:
        for J0 in grid:
            hp = ReservoirHyperparams(a_in=a_in, J0=J0)
            res = KickedIsingReservoir(8, seed=0, hp=hp)
            v = variability(res, n_samples=60).mean()
            r2 = sum(narma_task(res, n)[1] for n in (2, 3, 4))
            rows.append(dict(a_in=a_in, J0=J0, var=float(v),
                             narma_cum=float(r2)))
            print(f"    a_in={a_in:.1f} J0={J0:.1f}: 变异性 {v:.2e}  "
                  f"NARMA 累计R2 {r2:.3f}")
    return rows


def main(argv: list = None) -> int:
    argv = list(os.sys.argv[1:] if argv is None else argv)
    quick = "--quick" in argv
    t0 = time.time()
    out = dict(exp1=exp1_concentration(quick),
               exp2=exp2_narma(quick),
               exp3=exp3_eigentasks(quick),
               exp4=exp4_pareto(quick))
    out["time"] = time.time() - t0
    p = os.path.join(HERE, "qelm_results_new.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存 {p} (总用时 {out['time']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
