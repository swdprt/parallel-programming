#!/usr/bin/env python3
"""Обработка results.csv лабораторной работы №4 (метод Якоби, CUDA).

Использование: python3 analyze.py [results.csv]

Создаёт:
  results_summary.csv - сводка по конфигурациям (медиана, минимум, максимум);
  results_tables.md   - таблицы в формате Markdown для отчёта;
  results_plot.png    - графики.

Во всех таблицах приводится МЕДИАНА по запускам (запусков по 3, в отдельных
конфигурациях один запуск заметно выбивается, среднее при этом искажается).
"""
import csv
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results.csv")

groups = defaultdict(lambda: defaultdict(list))
with open(SRC, newline="") as f:
    for r in csv.DictReader(f):
        key = (r["series"], r["mode"], int(r["n"]), int(r["block"]))
        g = groups[key]
        g["grid"].append(int(r["grid"]))
        g["iters"].append(int(r["iterations"]))
        g["loop"].append(float(r["loop_ms"]))
        g["total"].append(float(r["total_ms"]))
        g["res"].append(float(r["residual"]))
        g["err"].append(float(r["max_err"]))


def med(key, field):
    return st.median(groups[key][field])


def has(key):
    return key in groups


# --- results_summary.csv ---------------------------------------------------
with open(os.path.join(HERE, "results_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["series", "mode", "n", "block", "grid", "iterations", "runs",
                "loop_ms_median", "loop_ms_min", "loop_ms_max",
                "total_ms_median", "total_ms_min", "total_ms_max",
                "residual_max", "max_err_max"])
    for key in sorted(groups, key=lambda k: (k[0], k[2], k[1], k[3])):
        g = groups[key]
        w.writerow([key[0], key[1], key[2], key[3], g["grid"][0], g["iters"][0],
                    len(g["loop"]),
                    f"{st.median(g['loop']):.4f}", f"{min(g['loop']):.4f}", f"{max(g['loop']):.4f}",
                    f"{st.median(g['total']):.4f}", f"{min(g['total']):.4f}", f"{max(g['total']):.4f}",
                    f"{max(g['res']):.3e}", f"{max(g['err']):.3e}"])

sizes = sorted({k[2] for k in groups if k[0] == "size"})
cpu_sizes = [n for n in sizes if has(("size", "cpu", n, 0))]
BLOCKS = [32, 64, 128, 256, 512, 1024]
MODES = ("row_thread", "row_block")

# --- таблицы Markdown --------------------------------------------------------
md = []
md.append("### 5.1 Время выполнения в зависимости от размера задачи (block = 256), мс\n")
md.append("| n | Итераций | CPU | row_thread: цикл | row_thread: всего | row_block: цикл | row_block: всего |")
md.append("|---|---|---|---|---|---|---|")
for n in sizes:
    cpu = f"{med(('size', 'cpu', n, 0), 'loop'):.2f}" if n in cpu_sizes else "—"
    it = groups[("size", "row_block", n, 256)]["iters"][0]
    t, b = ("size", "row_thread", n, 256), ("size", "row_block", n, 256)
    md.append(f"| {n} | {it} | {cpu} | {med(t, 'loop'):.2f} | {med(t, 'total'):.2f} | "
              f"{med(b, 'loop'):.2f} | {med(b, 'total'):.2f} |")

md.append("\n### 5.2 Ускорение относительно CPU-версии, S = T_cpu / T_gpu\n")
md.append("| n | row_thread: цикл | row_block: цикл | row_thread: всего | row_block: всего |")
md.append("|---|---|---|---|---|")
for n in cpu_sizes:
    c = med(("size", "cpu", n, 0), "loop")
    t, b = ("size", "row_thread", n, 256), ("size", "row_block", n, 256)
    md.append(f"| {n} | {c / med(t, 'loop'):.2f} | {c / med(b, 'loop'):.2f} | "
              f"{c / med(t, 'total'):.2f} | {c / med(b, 'total'):.2f} |")

for idx, n in enumerate((4096, 1024), start=3):
    md.append(f"\n### 5.{idx} Влияние размера блока, n = {n} (время цикла, мс)\n")
    md.append("| block | row_thread: блоков в сетке | row_thread | row_block (сетка = n блоков) |")
    md.append("|---|---|---|---|")
    for blk in BLOCKS:
        t, b = ("block", "row_thread", n, blk), ("block", "row_block", n, blk)
        md.append(f"| {blk} | {groups[t]['grid'][0]} | {med(t, 'loop'):.2f} | {med(b, 'loop'):.2f} |")

all_res = [x for g in groups.values() for x in g["res"]]
all_err = [x for g in groups.values() for x in g["err"]]
md.append(f"\nМаксимальная невязка по всем замерам: {max(all_res):.2e}; "
          f"максимальная ошибка относительно известного решения: {max(all_err):.2e}.")
with open(os.path.join(HERE, "results_tables.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")
print("\n".join(md))

# --- графики ----------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
colors = {"cpu": "#555555", "row_thread": "#1f77b4", "row_block": "#d62728"}
labels = {"cpu": "CPU (последовательно)", "row_thread": "row_thread", "row_block": "row_block"}

a = ax[0][0]
a.plot(cpu_sizes, [med(("size", "cpu", n, 0), "loop") for n in cpu_sizes], "o-", color=colors["cpu"], label=labels["cpu"])
for m in MODES:
    a.plot(sizes, [med(("size", m, n, 256), "loop") for n in sizes], "o-", color=colors[m], label=m + ": цикл")
    a.plot(sizes, [med(("size", m, n, 256), "total") for n in sizes], "s--", color=colors[m], alpha=0.5, label=m + ": всего")
a.set_xscale("log", base=2)
a.set_yscale("log")
a.set_xticks(sizes)
a.set_xticklabels(sizes)
a.set_xlabel("размер системы n")
a.set_ylabel("мс")
a.set_title("Время выполнения (block = 256)")
a.grid(alpha=0.3)
a.legend(fontsize=8)

a = ax[0][1]
for m in MODES:
    a.plot(cpu_sizes, [med(("size", "cpu", n, 0), "loop") / med(("size", m, n, 256), "loop") for n in cpu_sizes],
           "o-", color=colors[m], label=m + ": цикл")
    a.plot(cpu_sizes, [med(("size", "cpu", n, 0), "loop") / med(("size", m, n, 256), "total") for n in cpu_sizes],
           "s--", color=colors[m], alpha=0.5, label=m + ": всего")
a.axhline(1.0, color="black", lw=1, ls=":")
a.set_xscale("log", base=2)
a.set_xticks(cpu_sizes)
a.set_xticklabels(cpu_sizes)
a.set_xlabel("размер системы n")
a.set_ylabel("ускорение относительно CPU")
a.set_title("Ускорение")
a.grid(alpha=0.3)
a.legend(fontsize=8)

for a, n in ((ax[1][0], 4096), (ax[1][1], 1024)):
    for m in MODES:
        a.plot(BLOCKS, [med(("block", m, n, b), "loop") for b in BLOCKS], "o-", color=colors[m], label=m)
    a.set_xscale("log", base=2)
    a.set_xticks(BLOCKS)
    a.set_xticklabels(BLOCKS)
    a.set_xlabel("потоков в блоке")
    a.set_ylabel("время цикла, мс")
    a.set_title(f"Влияние размера блока, n = {n}")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)

fig.tight_layout()
fig.savefig(os.path.join(HERE, "results_plot.png"), dpi=130)
print("\nЗаписаны results_summary.csv, results_tables.md, results_plot.png")
