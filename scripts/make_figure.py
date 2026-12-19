"""scripts/make_figure.py -- regenerate fig/hardware_three_scales.png
from bundled data (qelm/qelm_hw_new.json + qelm/qelm_hw_N16.json).

Run from the repo root:
    python scripts/make_figure.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    with open(os.path.join(ROOT, "qelm", "qelm_hw_new.json"),
              encoding="utf-8") as f:
        entries = json.load(f)
    with open(os.path.join(ROOT, "qelm", "qelm_hw_N16.json"),
              encoding="utf-8") as f:
        entries.append(json.load(f))
    return sorted(entries, key=lambda e: e["N"])


def main():
    es = load()
    Ns = [e["N"] for e in es]
    chips = ["180-2", "180-2", "180-3"]
    var_hw = [e["var_hw_mean"] for e in es]
    var_lo = [e["var_local_mean"] for e in es]
    nsr1 = [e["eigentask"]["median_nsr_1local"] for e in es]
    nsr2 = [e["eigentask"]["median_nsr_2local"] for e in es]
    r2 = [(e["downstream"]["r2_local_exact"],
           e["downstream"]["r2_hw_raw"],
           e["downstream"]["r2_et_all"]) for e in es]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    x = np.arange(len(Ns))
    labels = [f"N={n}\n({c})" for n, c in zip(Ns, chips)]

    # Panel 1: variability
    ax = axes[0]
    w = 0.36
    ax.bar(x - w / 2, var_hw, w, label="hardware", color="#1f77b4")
    ax.bar(x + w / 2, var_lo, w, label="local exact", color="#b8b8b8")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("variability of <Z> (log)")
    ax.set_title("signal variability survives at all scales")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: NSR ordering
    ax = axes[1]
    ax.bar(x - w / 2, nsr1, w, label="1-local", color="#2ca02c")
    ax.bar(x + w / 2, nsr2, w, label="2-local", color="#ff7f0e")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("median NSR (log)")
    ax.set_title("1-local < 2-local holds at all three scales")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: retrieval R2
    ax = axes[2]
    r2 = np.array(r2)
    for i, (lab, c) in enumerate((("local exact", "#b8b8b8"),
                                  ("raw Pauli", "#1f77b4"),
                                  ("eigentasks", "#d62728"))):
        ax.bar(x + (i - 1) * w, r2[:, i], w, label=lab, color=c)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("downstream R2 (u[0] target)")
    ax.set_title("retrieval R2: three regimes")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("QELM reproduction on real superconducting hardware "
                 "(3 bases x 4000 shots; N=4/8: 20 samples, N=16: 29 final)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(ROOT, "fig")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "hardware_three_scales.png"), dpi=150)
    print("wrote fig/hardware_three_scales.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
