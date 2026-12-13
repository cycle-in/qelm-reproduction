[![tests](https://github.com/cycle-in/qelm-reproduction/actions/workflows/tests.yml/badge.svg)](https://github.com/cycle-in/qelm-reproduction/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
[![arXiv:2603.13005](https://img.shields.io/badge/arXiv-2603.13005-b31b1b.svg)](https://arxiv.org/abs/2603.13005)

# QELM paper reproduction (arXiv:2603.13005)

English | [简体中文](README.md)

Independent reproduction of **Breaking concentration barriers for quantum
extreme learning on digital quantum processors** (Dao, Yilmaz, Shehzad, …,
Woerner, Tacchino; IBM Research Zurich et al.,
[arXiv:2603.13005](https://arxiv.org/abs/2603.13005)): the kicked-Ising
reservoir, concentration/hyperparameter workpoint analysis, eigentask
analysis — extended to a **three-scale validation on real superconducting
hardware**.

Highlights:

- **Zero quantum-SDK dependency for the local core**: reservoir, tasks and
  eigentasks run on exact numpy/scipy simulation;
- **Full hardware pipeline open-sourced**: Origin Wukong cloud client
  (submit/poll/ledger), three-basis measurement, per-sample checkpointing,
  incremental resume and a pre-submission simulator cross-validation gate;
- **Three-scale hardware data bundled**: N=4/8 (180-2 chip) + N=16 (the new
  180-3 chip, full 20/20 samples);
- The rewrite caught two observable bugs in the legacy implementation: the
  ZZ column never computed correlations (it duplicated single-qubit ⟨Z⟩)
  and the YY sign was flipped.

## Results

### Paper Table I hyperparameters — exact match

| hyper | paper | reproduction (ReservoirHyperparams defaults) |
|---|---|---|
| a_in | 0.2 | 0.2 ✓ |
| b | N(0.707, 0.031) | N(0.707, 0.031) ✓ |
| h | N(0.683, 0.034) | N(0.683, 0.034) ✓ (same h>0.1 truncation) |
| J | N(0.237, 0.038) | N(0.237, 0.038) ✓ |

### NARMA memory bound (paper Fig. 3a) — breakpoint reproduced exactly

Paper: R² holds up to task order n ≈ L = N/2. Local exact reproduction
(N=8 → L=4, same protocol T_init=100 / T_train=250 / T_test=250):

| n | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| R² (test) | 0.999 | 0.986 | 0.936 | **0.377** | 0.396 |

**The collapse lands exactly at n = L+1 = 5** — the paper's "memory capacity
= N/2" reproduces exactly at this scale.

### Real hardware, three scales (Origin Wukong, 20 samples × 3 bases × 4000 shots per scale)

| metric | N=4 (180-2) | N=8 (180-2) | N=16 (180-3) |
|---|---|---|---|
| variability var_hw (local ref) | 2.30e-3 (1.7e-3) | 1.97e-3 (1.9e-3) | **1.39e-2 (6.8e-3)** |
| eigentasks resolvable | 48/48 | 96/96 | 192/192 |
| NSR median 1-local / 2-local | 0.0048 / 0.052 | 0.154 / 0.323 | 0.0133 / 0.0221 |
| retrieval R² (local exact / raw Pauli / eigentask) | 1.000 / −0.167 / **+0.135** | 1.000 / **+0.80** / −0.92 | 0.970 / −3.02 / −1.10 |

Conclusions (honest framing):

1. **NSR ordering 1-local < 2-local holds at all three scales** (the paper's
   qualitative claim, Fig. 4 discussion);
2. **Variability survives at all three scales** — at N=16 the hardware spread
   is 2× the local reference: noise amplifies the signal rather than killing
   it;
3. **ET vs raw Pauli has three regimes**: N=4 (noise-dominated) eigentask
   turns positive and wins; N=8 (96 features vs 14 training samples,
   dimension-dominated) raw wins; N=16 (192 features vs 14 samples, deeply
   underdetermined) both negative but eigentask relatively wins. The paper's
   ET gains materialize at its 860-sample scale — **the 20-sample budget is
   the honest boundary between this reproduction and the paper**;
4. The NSR truncation rule never triggered at N=16 (all 192 kept) — on a
   good chip with strong signal the cutoff is inert; underdetermination is
   the real bottleneck.

Cross-chip note: N=4/8 were collected on 180-2; N=16 on the new 180-3 chip
(2% readout, 0.86% two-qubit error — noticeably better), so the lower
absolute NSR is partly a chip effect.

![hardware](fig/hardware_three_scales.png)

(The figure regenerates from the bundled data via `python
scripts/make_figure.py`, requires matplotlib.)

## Engineering (quota-discipline as code)

- **Pre-submission simulator cross-validation**: each scale starts by
  validating circuits against the free cloud simulator; deviation > 0.15
  aborts before any paid submission;
- **Per-sample checkpointing + incremental resume**: quota walls, power
  loss or interrupts lose zero data; resume skips collected samples;
- **Machine-time ledger**: hw/ledger.jsonl, every job id auditable (220
  historical qelm/xval records bundled);
- **Poll-timeout lesson**: during queue peaks a single task can wait > 30
  minutes; "not yet returned" was once misreported as "failed" — the poll
  deadline is now 2 hours, and the ledger is checked before declaring
  failure.

## Code layout

| file | role |
|---|---|
| `qelm/reservoir.py` | kicked-Ising reservoir + Table I dataclass + observables |
| `qelm/tasks.py` | NARMA / windowing / local eigentasks (V h = β²G h) |
| `qelm/experiments.py` | four local experiments (hyperparams / memory / concentration / workpoint) |
| `qelm/tests/` | unit tests (Bell init, unitarity, known-state observables, NARMA, eigentask math) |
| `hw/client.py` | cloud client: key load / connect / submit+poll / ledger / safety gates |
| `hw/qelm_jobs.py` | reservoir → QProg translation + hardware collection + hardware eigentask analysis |
| `scripts/make_figure.py` | regenerates fig/hardware_three_scales.png from bundled data |
| `run_qelm.py` / `run_hw.py` / `run_tests.py` | launchers |

Data files: `qelm/qelm_hw_new.json` (N=4/8), `qelm/qelm_hw_N16.json` (N=16),
`qelm/hw_raw_N*_s20_sh4000.npz` (raw per-sample full probability vectors),
`qelm/console_export_conclusion.md` (a data-forensics postmortem).

## Running

```bash
pip install numpy scipy          # local experiments & tests need only these
python run_tests.py              # unit tests
python run_qelm.py               # four local experiments

# hardware (optional; needs pyqpanda3 + an Origin QCloud key):
pip install pyqpanda3
export QPANDA_API_KEY=...        # Windows: set QPANDA_API_KEY=...
python run_hw.py qelm 4,8 20 4000 WK_C180_2   # small scales first
python run_hw.py qelm 16 20 4000 WK_C180_3    # incremental resume skips collected
python run_hw.py qelm 4,8 20 4000 WK_C180_2 --dry-run   # zero-quota dry run
```

## Sister repositories

Other paper reproductions by the same author:

- [nbfnet-low-vram-reproduction](https://github.com/cycle-in/nbfnet-low-vram-reproduction)
  — NBFNet (NeurIPS 2021) on a single 6 GB mining GPU matching the official
  4×V100 numbers, with crash forensics;
- [butterfly-reproduction](https://github.com/cycle-in/butterfly-reproduction)
  — Butterfly QNN-training reproduction (arXiv:2606.03517), exact 32-qubit
  simulation, circuit-translation validation on the same platform
  (Origin Wukong).

## Citation

To cite this reproduction, use [`CITATION.cff`](CITATION.cff) at the repo
root (GitHub exposes it via the "Cite this repository" button with BibTeX
export).

## License

MIT.
