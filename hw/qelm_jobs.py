"""hw.qelm_jobs -- QELM 储备池 -> 本源悟空真机 (第三步采集).

流程 [论文 III/附录 A 的真机协议, 按悟空预算缩减]:
    1. 浅深度 QELM (1 编码 + n_dyn 动力学层), N=4/8;
    2. 随机 Pauli 三基测量 (X/Y/Z 基变换后测 Z), 每样本 3 条电路;
    3. 逐样本落盘 + 增量续采 (npz), 中断不丢数据、不重烧额度;
    4. 真机数据上的局部特征任务 (V h = beta^2 G h) + NSR 截断
       + 信息检索对比 (本地精确 / 真机原始 / 特征任务全保留 / 截断).

本地干跑 (零真机消耗, 铁律第 2 条): python run_hw.py qelm-dry
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.linalg import eigh

from hw import client
from qelm.reservoir import KickedIsingReservoir

HERE = Path(__file__).resolve().parent


def build_qelm_qprog(res: KickedIsingReservoir, u: np.ndarray,
                     n_dyn: int = 1, basis: str = "Z"):
    """与 res.run(u, n_dyn) 逐门一致的 QProg + 测量基变换.

    basis: 'Z' 直测; 'X' 测前加 H; 'Y' 测前加 RZ(-pi/2) 再 H (= S^dagger H).
    块门顺序 (与 reservoir._apply_block 一致): RX(b) -> RZZ(2J) -> RZ(h).
    """
    from pyqpanda3.core import CNOT, H, RZ, RX, RZZ, QProg, measure
    N = res.N
    prog = QProg()
    for i in range(0, N, 2):
        prog << H(i) << CNOT(i, i + 1)
    n_rep = int(np.ceil(N / 8))
    for r in range(n_rep):
        plan = [("enc", 4 * r)] + [("dyn", 4 * r + 1 + d) for d in range(n_dyn)]
        for kind, k in plan:
            pairs = res._pairs(k)
            J, h, b_dyn = res._block_params(k)
            for g, (a, b) in enumerate(pairs):
                bb = (res.hp.a_in * u[g % len(u)] if kind == "enc"
                      else float(b_dyn[g]))
                prog << RX(a, float(bb)) << RX(b, float(bb))
                prog << RZZ(a, b, float(2 * J[g]))
                prog << RZ(a, float(h[g])) << RZ(b, float(h[g]))
    if basis == "X":
        for i in range(N):
            prog << H(i)
    elif basis == "Y":
        for i in range(N):
            prog << RZ(i, -np.pi / 2)
            prog << H(i)
    for i in range(N):
        prog << measure(i, i)
    return prog


def marginal(p_full: np.ndarray, N: int, subset) -> np.ndarray:
    """全分布 -> 子集边缘 (2^|S|,). 轴 q = 串倒数第 q+1 位 (cbit0 最右)."""
    Tp = p_full.reshape((2,) * N)
    axes = tuple(N - 1 - q for q in subset)
    Tm = np.moveaxis(Tp, axes, tuple(range(len(subset))))
    rest = tuple(range(len(subset), N))
    return Tm.sum(axis=rest).reshape(-1)


def local_exact_features(res, U, n_dyn):
    """本地精确观测量 (与真机同一集合): 单比特 X/Y/Z + 相邻对 XX/YY/ZZ."""
    F = res.run(U, n_dyn=n_dyn)       # (B, 6N)
    N = res.N
    x1 = F[:, 0::3][:, :N]
    y1 = F[:, 1::3][:, :N]
    z1 = F[:, 2::3][:, :N]
    xx = F[:, N * 3 + 0::3]
    yy = F[:, N * 3 + 1::3]
    zz = F[:, N * 3 + 2::3]
    return x1, y1, z1, xx, yy, zz


def ridge_r2(F: np.ndarray, y: np.ndarray, n_tr: int, lam: float = 1e-3) -> float:
    A = np.hstack([np.ones((len(F), 1)), F])
    w = np.linalg.solve(A[:n_tr].T @ A[:n_tr] + lam * np.eye(A.shape[1]),
                        A[:n_tr].T @ y[:n_tr])
    yh = A[n_tr:] @ w
    return float(1 - np.mean((y[n_tr:] - yh) ** 2) / np.var(y[n_tr:]))


def analyze_hw(N: int, hw: np.ndarray, U: np.ndarray, shots: int,
               n_samples: int) -> Dict:
    """真机原始分布 -> 特征任务 + 信息检索 [论文附录 A]."""
    hx = np.zeros((n_samples, N))
    hy = np.zeros((n_samples, N))
    hz = np.zeros((n_samples, N))
    for s in range(n_samples):
        hx[s] = client.z_bits_from_full(hw[s, 0], N)
        hy[s] = client.z_bits_from_full(hw[s, 1], N)
        hz[s] = client.z_bits_from_full(hw[s, 2], N)
    # 多项分布"和为 1"约束 => 每基保留前 K-1 个独立分量 (G 秩亏防坑 12)
    subsets = [(q,) for q in range(N)] + [(q, (q + 1) % N) for q in range(N)]
    et_list = []
    for S in subsets:
        K = 2 ** len(S)
        Kr = K - 1
        P = np.zeros((n_samples, 3 * Kr))
        for s in range(n_samples):
            for bi in range(3):
                cnt = hw[s, bi] * shots
                full_m = marginal(cnt, N, S)
                # Jeffreys 平滑: 防小概率结局为 0 导致 G 零列 (坑 12)
                p_sm = (full_m + 0.5) / (shots + 0.5 * K)
                P[s, bi * Kr:(bi + 1) * Kr] = p_sm[:Kr]
        V = np.zeros((3 * Kr, 3 * Kr))
        for bi in range(3):
            blk = slice(bi * Kr, (bi + 1) * Kr)
            for s in range(n_samples):
                p = P[s, blk]
                V[blk, blk] += (np.diag(p) - np.outer(p, p)) / shots
        V /= n_samples
        G = (P[:, :, None] * P[:, None, :]).mean(axis=0)
        G = G + 1e-8 * np.trace(G) / G.shape[0] * np.eye(G.shape[0])
        beta2, H = eigh(V, G)
        order = np.argsort(beta2)
        et_list.append(dict(subset=S, H=H[:, order], beta2=beta2[order], P=P))
    n_total = sum(len(e["beta2"]) for e in et_list)
    n_res = sum(int((e["beta2"] <= shots).sum()) for e in et_list)
    med1 = np.median([b for e in et_list if len(e["subset"]) == 1
                      for b in e["beta2"]])
    med2 = np.median([b for e in et_list if len(e["subset"]) == 2
                      for b in e["beta2"]])
    target = U[:, 0]
    n_tr = int(n_samples * 0.7)
    # (a) 真机原始 Pauli; (c) 特征任务全保留; (d) NSR 截断
    r2_hw = ridge_r2(np.hstack([hx, hy, hz]), target, n_tr)
    Fet_all = np.hstack([e["P"] @ e["H"] for e in et_list])
    r2_et_all = ridge_r2(Fet_all, target, n_tr)
    cols, n_kept = [], 0
    for e in et_list:
        keep = e["beta2"] <= shots
        n_kept += int(keep.sum())
        cols.append(e["P"] @ e["H"][:, keep])
    r2_et_cut = ridge_r2(np.hstack(cols), target, n_tr)
    return dict(var_hw_mean=float(hz.var(0).mean()), mad=float(
        np.abs(hz - hz).mean()),
        eigentask=dict(n_total=n_total, n_resolvable=n_res,
                       median_nsr_1local=float(med1),
                       median_nsr_2local=float(med2)),
        downstream=dict(r2_hw_raw=r2_hw, r2_et_all=r2_et_all,
                        r2_et_cutoff=r2_et_cut, n_kept=n_kept))


def run_N(N: int, n_samples: int, shots: int, svc, backend: str,
          n_dyn: int = 1, seed: int = 0, dry_run: bool = False) -> Dict:
    """单规模采集 + 分析. dry_run=True 时云端模拟器替代真机 (零额度消耗)."""
    print(f"\n===== N={N} (1 编码 + {n_dyn} 动力学层, 每样本 3 基 x {shots} shots, "
          f"{'干跑' if dry_run else '真机'}) =====", flush=True)
    res = KickedIsingReservoir(N, seed=seed)
    rng = np.random.default_rng(1)
    U = rng.uniform(-1, 1, (n_samples, N // 2))
    x1, y1, z1, xx, yy, zz = local_exact_features(res, U, n_dyn)
    var_loc = z1.var(0)
    print(f"本地 <Z> 变异性均值 {var_loc.mean():.2e}", flush=True)

    target_backend = "full_amplitude" if dry_run else backend
    # 防呆门: 云端模拟器交叉验证第一个样本三个基 (干跑模式同样执行)
    progs = [build_qelm_qprog(res, U[0], n_dyn=n_dyn, basis=b)
             for b in ("Z", "X", "Y")]
    client.cross_validate_gate(svc, progs, [z1[0], x1[0], y1[0]], N)

    if not dry_run:
        n_online = client.online_qubits(svc, backend)
        print(f"{backend} 在线比特 {n_online}", flush=True)

    hw = np.zeros((n_samples, 3, 1 << N))
    hw_path = HERE.parent / "qelm" / f"hw_raw_N{N}_s{n_samples}_sh{shots}.npz"
    jobs: List[str] = []
    start_s = 0
    if hw_path.exists():
        hw = np.load(hw_path)["hw"]
        done = {s for s in range(n_samples) if np.any(hw[s] != 0)}
        todo = [s for s in range(n_samples) if s not in done]
        print(f"  [增量续采] 已有 {len(done)}/{n_samples} 样本, "
              f"补齐缺失 {[s for s in todo][:8]}{'...' if len(todo) > 8 else ''}",
              flush=True)
    else:
        todo = list(range(n_samples))
    if not dry_run:
        client.report_budget(3 * len(todo), shots, backend)
    t0 = time.time()
    qpu = svc.backend(target_backend)
    for s in todo:
        for bi, basis in enumerate(("X", "Y", "Z")):
            prog = build_qelm_qprog(res, U[s], n_dyn=n_dyn, basis=basis)
            rec = client.submit(svc, target_backend, prog, shots,
                                label=f"qelm-N{N}-s{s}-{basis}")
            jobs.append(rec["job_id"])
            if rec["probs"] is None:
                raise SystemExit(f"任务失败 (样本{s} 基{basis}): {rec['error']}")
            hw[s, bi] = client.probs_to_full(rec["probs"], N)
        np.savez_compressed(hw_path, hw=hw)
        print(f"  样本{s}/3 基 完成 ({time.time()-t0:.0f}s 累计, 已落盘)",
              flush=True)

    out = analyze_hw(N, hw, U, shots, n_samples)
    # 本地精确参照 (同一观测量集, 无噪声)
    F_exact = np.hstack([x1, y1, z1])
    n_tr = int(n_samples * 0.7)
    out["downstream"]["r2_local_exact"] = ridge_r2(F_exact, U[:, 0], n_tr)
    out.update(N=N, n_dyn=n_dyn, shots=shots, n_samples=n_samples, jobs=jobs,
               var_local_mean=float(var_loc.mean()),
               noise_floor=1.0 / shots, dry_run=dry_run)
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("Ns", nargs="?", default="4,8")
    ap.add_argument("n_samples", nargs="?", type=int, default=16)
    ap.add_argument("shots", nargs="?", type=int, default=4000)
    ap.add_argument("backend", nargs="?", default="WK_C180_2")
    ap.add_argument("--dry-run", action="store_true",
                    help="云端模拟器替代真机 (零额度)")
    args = ap.parse_args(argv)
    svc, _ = client.connect()
    outs = [run_N(int(N), args.n_samples, args.shots, svc, args.backend,
                  dry_run=args.dry_run)
            for N in args.Ns.split(",")]
    # 逐 N 独立文件 (修复多进程竞态: 并行跑不同 N 不再互覆);
    # 合并文件仅当本次进程跑了多个 N 时才写.
    for out in outs:
        p = HERE.parent / "qelm" / f"qelm_hw_N{out['N']}.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"已保存 {p}")
    if len(outs) > 1:
        combined = HERE.parent / "qelm" / "qelm_hw_new.json"
        with open(combined, "w", encoding="utf-8") as f:
            json.dump(outs, f, ensure_ascii=False, indent=2)
        print(f"已保存合并文件 {combined}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
