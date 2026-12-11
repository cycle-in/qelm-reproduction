"""hw.client -- 本源悟空云客户端 (key / 后端 / 提交轮询 / 台账 / 防呆门).

比特序约定 (已用云端 X(0) 校准, 见坑 11):
    云端返回的比特串 k = "b_{N-1}...b_0", 最右位 = qubit 0;
    整数 x = int(k, 2) 的第 q 位 = qubit q 的取值: bit_q = (x >> q) & 1.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
WS = HERE.parent

#: 模拟器交叉验证中止门 (偏差 > 此值禁止提交真机) [额度铁律].
XVAL_TOL = 0.15

#: 默认 key 文件 (不进代码、不进日志、不交付).
KEY_FILES = (WS / "qml_hl" / "wukong_key.txt", WS / "qcloud_key.txt")

#: 机时台账 (job id + 元数据, 追加写).
LEDGER = HERE / "ledger.jsonl"


def load_key() -> str:
    """读 API key: 环境变量 QPANDA_API_KEY > qml_hl/wukong_key.txt > qcloud_key.txt."""
    env = os.environ.get("QPANDA_API_KEY")
    if env:
        return env.strip()
    for p in KEY_FILES:
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    raise SystemExit("未找到 API key (设 QPANDA_API_KEY, 或放 qml_hl/wukong_key.txt)")


def connect():
    """连接 QCloudService, 返回 (service, 后端可用性 dict)."""
    from pyqpanda3.qcloud import QCloudService
    svc = QCloudService(load_key())
    try:
        backends = svc.backends()
    except Exception:
        backends = {}
    return svc, backends


def online_qubits(svc, backend_name: str) -> int:
    """后端在线比特数 (32 比特电路自动回退判据)."""
    return len(svc.backend(backend_name).chip_info().available_qubits())


def default_options():
    """生产推荐配置: 映射 / 优化 / 修正全开."""
    from pyqpanda3.qcloud import QCloudOptions
    opts = QCloudOptions()
    for setter in ("set_mapping", "set_optimization", "set_amend"):
        if hasattr(opts, setter):
            getattr(opts, setter)(True)
    return opts


def ledger_append(job_id: str, **meta) -> None:
    """机时台账: 追加一条 job 记录 (可审计, 绝不静默丢)."""
    rec = dict(job_id=job_id, ts=time.strftime("%Y-%m-%d %H:%M:%S"), **meta)
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def ledger_summary() -> List[Dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in
            LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def submit(svc, backend_name: str, prog, shots: int,
           opts=None, label: str = "") -> Dict:
    """提交单个任务并阻塞轮询到完结.

    返回 dict(job_id, status, probs, error); probs 为 {比特串: 概率} 或 None.
    注意: 真机上 get_counts() 返回空, 真实数据在 get_probs() 里 (坑 2).
    """
    from pyqpanda3.qcloud import JobStatus
    qpu = svc.backend(backend_name) if isinstance(backend_name, str) else backend_name
    t0 = time.time()
    if opts is None:
        job = qpu.run(prog, shots)          # 模拟器不接受 QCloudOptions
    else:
        job = qpu.run(prog, shots, opts)    # QPU: 生产推荐配置
    jid = job.job_id()
    ledger_append(jid, backend=backend_name if isinstance(backend_name, str)
                  else "backend", shots=shots, label=label)
    # 2026-12-11: 1800 -> 7200. 当天 WK_C180_3 队列高峰期单任务排队 >30min,
    # 轮询超时被误判为失败 (任务实际 FINISHED, 台账 job 可查). 队列慢时段
    # 必须等够; 提交后真失败会由 FAILED 状态捕获.
    deadline = time.time() + 7200
    status = None
    while time.time() < deadline:
        try:
            status = job.status()
        except Exception:
            time.sleep(5)
            continue
        if status in (JobStatus.FINISHED, JobStatus.FAILED):
            break
        time.sleep(5)
    rec = dict(job_id=jid, status=str(status), elapsed=round(time.time() - t0),
               probs=None, error=None)
    try:
        res = job.result()
        if status == JobStatus.FINISHED:
            rec["probs"] = dict(res.get_probs())
        else:
            rec["error"] = res.error_message()
    except Exception as e:
        rec["error"] = str(e)
    return rec


def submit_free_sim(svc, prog, shots: int, label: str = "") -> Dict:
    """免费云端模拟器提交 (full_amplitude, 不消耗真机额度)."""
    return submit(svc, "full_amplitude", prog, shots, label=label)


def probs_to_full(probs_dict, N: int) -> np.ndarray:
    """{比特串: 概率} -> 全概率向量 (2^N,), 归一化; 异常键跳过."""
    p = np.zeros(1 << N)
    for k, v in probs_dict.items():
        k = "".join(ch for ch in str(k) if ch in "01")
        if len(k) == N:
            p[int(k, 2)] += float(v)
    s = p.sum()
    return p / s if s > 0 else p


def z_bits_from_full(p_full: np.ndarray, N: int) -> np.ndarray:
    """全概率向量 -> 每比特 <Z_q>.

    约定: x 的第 q 位 = qubit q (bit_q = (x >> q) & 1).
    (曾写反成 (x >> (N-1-q)) 导致逐比特反转的假偏差 -- 坑 11.)
    """
    out = np.zeros(N)
    for x in range(1 << N):
        w = p_full[x]
        if w == 0:
            continue
        for q in range(N):
            bit = (x >> q) & 1
            out[q] += (1.0 if bit == 0 else -1.0) * w
    return out


def z_from_bitstrings(probs_dict, N: int) -> np.ndarray:
    """直接从 {比特串: 概率} 累加每比特 <Z_q>, 不展开 2^N 向量.

    大 N (如 32 比特, 2^32 结果) 必须走这条路 -- probs_to_full 会 OOM
    (本审计发现的 bug: bf 32q 解析曾因此崩溃).
    比特串最右位 = q0; 比特 q = 串倒数第 q+1 位.
    """
    out = np.zeros(N)
    tot = 0.0
    for k, v in probs_dict.items():
        k = "".join(ch for ch in str(k) if ch in "01")
        if len(k) != N:
            continue
        v = float(v)
        tot += v
        for q in range(N):
            bit = int(k[N - 1 - q])
            out[q] += (1.0 if bit == 0 else -1.0) * v
    return out / tot if tot > 0 else out


def cross_validate_gate(svc, progs, local_refs, N: int,
                        tol: float = XVAL_TOL, shots: int = 4000) -> float:
    """额度防呆门: 云端模拟器交叉验证, 不过关抛 SystemExit.

    probs/local 一一对应; 返回最大偏差. 采样噪声级应 << tol.
    """
    errs = []
    for prog, ref in zip(progs, local_refs):
        rec = submit_free_sim(svc, prog, shots, label="xval")
        if rec["probs"] is None:
            raise SystemExit(f"【中止】模拟器任务失败: {rec['error']}")
        p = probs_to_full(rec["probs"], N)
        errs.append(float(np.abs(z_bits_from_full(p, N) - ref).max()))
    worst = max(errs)
    print(f"  [防呆门] 云端模拟器交叉验证 最大偏差 {worst:.4f} (门限 {tol})",
          flush=True)
    if worst > tol:
        raise SystemExit(f"【中止】交叉验证偏差 {worst:.3f} > {tol}, "
                         "电路翻译与本地不一致 -- 不提交真机, 先修翻译层")
    return worst


def report_budget(n_jobs: int, shots: int, backend: str) -> None:
    """启动前打印预算 [额度铁律第 4 条]."""
    print(f"  [预算] 将向 {backend} 提交 {n_jobs} 个任务 x {shots} shots; "
          "逐样本落盘, Ctrl+C 可随时中断, 已采数据不丢", flush=True)


__all__ = ["load_key", "connect", "online_qubits", "default_options",
           "ledger_append", "ledger_summary", "submit", "submit_free_sim",
           "probs_to_full", "z_bits_from_full", "cross_validate_gate",
           "report_budget", "XVAL_TOL"]
