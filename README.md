[![tests](https://github.com/cycle-in/qelm-reproduction/actions/workflows/tests.yml/badge.svg)](https://github.com/cycle-in/qelm-reproduction/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
[![arXiv:2603.13005](https://img.shields.io/badge/arXiv-2603.13005-b31b1b.svg)](https://arxiv.org/abs/2603.13005)

# QELM 论文复现（arXiv:2603.13005）

[English](README.en.md) | 简体中文

独立复现论文 **Breaking concentration barriers for quantum extreme learning on
digital quantum processors**（Dao, Yilmaz, Shehzad, …, Woerner, Tacchino；
IBM Research Zurich 等，[arXiv:2603.13005](https://arxiv.org/abs/2603.13005)）
的核心结论：kicked-Ising 量子储备池、集中效应与超参工作点、特征任务
（eigentask）分析，并延伸到**真实超导芯片上的三规模验证**。

特点：

- **本地零量子 SDK 依赖**：储备池、任务、特征任务全部 numpy/scipy 精确模拟；
- **真机管线完整开源**：本源悟空（Origin Wukong）云客户端（提交/轮询/台账）
  加三基测量、逐样本落盘、增量续采与提交前模拟器交叉验证门——额度铁律
  全部工程化；
- **三规模真机数据随仓库发布**：N=4/8（180-2 芯片，各 20 样本）+ N=16
  （180-3 芯片，29/40 终版——多次额度墙增量续采后按边际收益收口，
  20→24→29 样本递增轨迹数据一并发布）；
- 重写过程中抓出并修复了旧实现两个观测量 bug：ZZ 列从未算过关联子
  （一直在重复单比特 ⟨Z⟩）、YY 符号反。

## 复现结果

### 论文表 I 超参数 —— 完全一致

| 超参 | 论文 | 复现（ReservoirHyperparams 默认值） |
|---|---|---|
| a_in | 0.2 | 0.2 ✓ |
| b | N(0.707, 0.031) | N(0.707, 0.031) ✓ |
| h | N(0.683, 0.034) | N(0.683, 0.034) ✓（h>0.1 截断同） |
| J | N(0.237, 0.038) | N(0.237, 0.038) ✓ |

### NARMA 记忆上限（论文图 3a）—— 崩点精确复现

论文：R² 维持到任务阶 n ≈ L = N/2（有效记忆 = 窗口长度）。本地精确复现
（N=8 → L=4，论文同款协议 T_init=100 / T_train=250 / T_test=250）：

| n | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| R² (test) | 0.999 | 0.986 | 0.936 | **0.377** | 0.396 |

**崩点精确落在 n = L+1 = 5**——论文"记忆容量上界 = N/2"在本规模精确复现。

### 真机三规模（本源悟空，3 基 × 4000 shots；N=4/8 各 20 样本，N=16 终版 29 样本）

| 指标 | N=4（180-2） | N=8（180-2） | N=16（180-3，29/40 终版） |
|---|---|---|---|
| 变异性 var_hw（本地参照） | 2.30e-3（1.7e-3） | 1.97e-3（1.9e-3） | **1.50e-2（6.9e-3）** |
| 特征任务可分辨 | 48/48 | 96/96 | 192/192 |
| NSR 中位 1-local / 2-local | 0.0048 / 0.052 | 0.154 / 0.323 | 0.0136 / 0.0186 |
| 检索 R²（本地精确 / 原始 Pauli / 特征任务） | 1.000 / −0.167 / **+0.135** | 1.000 / **+0.80** / −0.92 | 0.994 / −2.80 / −2.08 |

N=16 样本递增轨迹（训练样本 14→16→20，全部随仓库发布）：

| | 20 样本 | 24 样本 | 29 样本 |
|---|---|---|---|
| R² 原始 Pauli | −3.02 | −4.86 | −2.80 |
| R² 特征任务 | −1.10 | −3.00 | **−2.08** |
| R² 本地精确 | 0.970 | 0.981 | 0.994 |

结论（诚实口径）：

1. **NSR 排序 1-local < 2-local 三个规模全部成立**（论文图 4 的定性主张）；
2. **变异性三规模全部存活**——N=16 真机散布是本地的 2.2 倍，噪声放大信号
   而非杀死它；
3. **ET vs 原始 Pauli 三个区域互有胜场**：N=4（噪声主导）特征任务转正胜；
   N=8（96 维特征 vs 14 训练样本）原始胜；N=16（192 维 vs 20 训练样本，
   深度欠定）双负但特征任务相对胜。论文的 ET 收益在其 860 样本规模才
   兑现——样本递增轨迹（训练 14→16→20 后 R² 仍深度负值）表明这是
   **30 倍量级的鸿沟，不是差几个样本的事**，如实标注；
4. NSR 截断规则在 N=16 完全未触发（好芯片+强信号下形同虚设，欠定才是
   真瓶颈）。

跨芯片标注：N=4/8 采于 180-2，N=16 采于新芯片 180-3（读出 2% / 2q 门
0.86%，明显更好）——NSR 绝对值更低部分归因于芯片差异。

![hardware](fig/hardware_three_scales.png)

（图可用 `python scripts/make_figure.py` 从仓库自带数据重新生成，需 matplotlib。）

## 工程亮点（真机额度铁律）

- **提交前云端模拟器交叉验证**：每规模开跑先用免费模拟器对拍本地精确值，
  偏差 > 0.15 直接中止，不烧额度；
- **逐样本落盘 + 增量续采**：撞额度墙/断电/中断零数据损失，续跑自动跳过
  已采样本；
- **机时台账**：hw/ledger.jsonl 全部 job id 可审计（本仓库含 262 条历史
  qelm/xval 记录）；
- **轮询超时教训**：队列高峰期单任务排队 > 30 分钟，曾把"没等到"误判为
  "没跑成"——轮询上限已提到 2 小时，报错前先查台账 job 状态。

## 代码结构

| 文件 | 职责 |
|---|---|
| `qelm/reservoir.py` | kicked-Ising 储备池 + 表 I 超参 dataclass + 观测量 |
| `qelm/tasks.py` | NARMA / 窗口化 / 本地特征任务（V h = β²G h） |
| `qelm/experiments.py` | 四组本地实验（超参一致性/记忆上限/集中效应/工作点） |
| `qelm/tests/` | 单元测试（Bell 初态、幺正性、已知态观测量、NARMA、特征任务数学） |
| `hw/client.py` | 云客户端：key 加载/连接/提交轮询/台账/防呆门 |
| `hw/qelm_jobs.py` | 储备池 → QProg 翻译 + 真机采集 + 真机版特征任务分析 |
| `scripts/make_figure.py` | 从仓库自带数据重新生成 fig/hardware_three_scales.png |
| `run_qelm.py` / `run_hw.py` / `run_tests.py` | 启动器 |

数据文件：`qelm/qelm_hw_new.json`（N=4/8）、`qelm/qelm_hw_N16.json`（N=16
终版 29 样本）、`qelm/qelm_hw_N16_s20.json` 与 `qelm/qelm_hw_N16_s24_partial.json`
（样本递增轨迹的前两个检查点）、`qelm/hw_raw_N*_sh4000.npz`（逐样本全概率
向量原始数据，N=16 为 29 样本干净版）、`qelm/console_export_conclusion.md`
（一次数据对号取证的事后调查记录）。

## 运行

```bash
pip install numpy scipy          # 本地实验与测试只需这两个
python run_tests.py              # 单元测试
python run_qelm.py               # 四组本地实验

# 真机（可选，需要 pyqpanda3 + 本源悟空云 key）:
pip install pyqpanda3
export QPANDA_API_KEY=...        # Windows: set QPANDA_API_KEY=...
python run_hw.py qelm 4,8 20 4000 WK_C180_2   # 先小规模
python run_hw.py qelm 16 40 4000 WK_C180_3    # N=16（40 槽位；前 29 路电路与仓库数据同源）
python run_hw.py qelm 4,8 20 4000 WK_C180_2 --dry-run   # 零额度干跑
```

## 姊妹仓库

同一作者的其他论文复现：

- [nbfnet-low-vram-reproduction](https://github.com/cycle-in/nbfnet-low-vram-reproduction)
  —— NBFNet（NeurIPS 2021）单张 6GB 矿卡对齐官方 4×V100 数字，含崩溃取证；
- [butterfly-reproduction](https://github.com/cycle-in/butterfly-reproduction)
  —— Butterfly 量子神经网络训练复现（arXiv:2606.03517），32 比特精确模拟，
  同一平台（本源悟空）上验证电路翻译正确性。

## 引用

如需引用本复现，请使用仓库根目录的 [`CITATION.cff`](CITATION.cff)（GitHub 侧栏 "Cite this repository" 可直接导出 BibTeX）。

## License

MIT。
