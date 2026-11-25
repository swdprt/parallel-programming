#!/usr/bin/env python3
"""Генератор входного файла в формате л/р №1 (для сверки CUDA-версии с jacobi.cpp).

Использование: python3 gen_input.py N [output_file]
Создаёт систему с диагональным преобладанием размера N.
Рекомендуется N <= 1024 (для больших N используйте режим gen:N в jacobi_cuda).
"""
import random
import sys


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    out = sys.argv[2] if len(sys.argv) > 2 else f"input_{n}.txt"
    rng = random.Random(12345)
    x_true = [1.0 + (i % 10) / 10.0 for i in range(n)]
    with open(out, "w") as f:
        f.write(f"{n}\n")
        rows = []
        for i in range(n):
            row = [rng.uniform(-1.0, 1.0) for _ in range(n)]
            row[i] = 0.0
            row[i] = 1.1 * sum(abs(v) for v in row) + 1.0
            rows.append(row)
            f.write(" ".join(f"{v:.12g}" for v in row) + "\n")
        b = [sum(r[j] * x_true[j] for j in range(n)) for r in rows]
        f.write(" ".join(f"{v:.12g}" for v in b) + "\n")
    print(f"Записан {out} (n={n})")


if __name__ == "__main__":
    main()
