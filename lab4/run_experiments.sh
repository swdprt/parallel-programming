#!/usr/bin/env bash
# Сборка и запуск всех экспериментов л/р №4 (метод Якоби, CUDA).
# Запуск:  bash run_experiments.sh
# Результат: results.csv, gpu_info.txt, logs/ (выходные файлы запусков не сохраняются).
# Переменные окружения (необязательно):
#   REPEATS=3        число повторов каждого замера
#   EPS=1e-8         критерий останова
#   SIZES="256 512 1024 2048 4096 8192"
#   BLOCK_N=4096     размер системы для серии "конфигурации блоков"
#   CPU_MAX_N=4096   максимальный n, для которого запускается CPU-версия
#   ARCH=            флаг архитектуры для nvcc, например sm_86 (по умолчанию native)

set -u
cd "$(dirname "$0")"

REPEATS="${REPEATS:-3}"
EPS="${EPS:-1e-8}"
SIZES="${SIZES:-256 512 1024 2048 4096 8192}"
BLOCK_N="${BLOCK_N:-4096}"
CPU_MAX_N="${CPU_MAX_N:-4096}"
BLOCKS="32 64 128 256 512 1024"
MAX_ITER=100000
BIN=./jacobi_cuda

echo "=== Информация об окружении ==="
{
  echo "date: $(date)"
  nvidia-smi 2>&1 || echo "nvidia-smi недоступна"
  echo
  nvcc --version 2>&1 || echo "nvcc недоступен"
} | tee gpu_info.txt
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv >> gpu_info.txt 2>/dev/null

echo "=== Сборка ==="
if [ -n "${ARCH:-}" ]; then
  nvcc -O3 -arch="$ARCH" -o jacobi_cuda jacobi_cuda.cu || exit 1
else
  nvcc -O3 -arch=native -o jacobi_cuda jacobi_cuda.cu 2>/dev/null \
    || nvcc -O3 -o jacobi_cuda jacobi_cuda.cu || exit 1
fi
echo "Сборка завершена."

mkdir -p logs
echo "series,mode,n,block,grid,iterations,loop_ms,total_ms,residual,max_err,run" > results.csv

# run_one <series> <n> <block> <mode>
run_one() {
  local series="$1" n="$2" block="$3" mode="$4"
  for r in $(seq 1 "$REPEATS"); do
    out=$($BIN "gen:$n" logs/tmp_out.txt "$EPS" "$MAX_ITER" "$block" "$mode" 2>&1)
    line=$(echo "$out" | grep '^RESULT,' | tail -n 1)
    if [ -z "$line" ]; then
      echo "Run failed: series=$series mode=$mode n=$n block=$block"; echo "$out" | tail -n 5
      continue
    fi
    echo "$series,${line#RESULT,},$r" >> results.csv
    echo "[$series] $mode n=$n block=$block run=$r -> ${line#RESULT,}"
  done
}

echo "=== Серия 1: зависимость времени от размера матрицы (block=256) ==="
for n in $SIZES; do
  if [ "$n" -le "$CPU_MAX_N" ]; then run_one size "$n" 0 cpu; fi
  run_one size "$n" 256 row_thread
  run_one size "$n" 256 row_block
done

echo "=== Серия 2: зависимость времени от размера блока (n=$BLOCK_N) ==="
for blk in $BLOCKS; do
  run_one block "$BLOCK_N" "$blk" row_thread
  run_one block "$BLOCK_N" "$blk" row_block
done

echo "=== Серия 3: размер блока на другом размере (n=1024) ==="
for blk in $BLOCKS; do
  run_one block 1024 "$blk" row_thread
  run_one block 1024 "$blk" row_block
done

echo "=== Серия 4: проверка корректности на файле (сверка с jacobi.cpp) ==="
if command -v python3 >/dev/null 2>&1 && command -v g++ >/dev/null 2>&1 && [ -f jacobi.cpp ]; then
  python3 gen_input.py 512 logs/input_512.txt
  g++ -O2 -o jacobi_cpu jacobi.cpp
  ./jacobi_cpu logs/input_512.txt logs/out_cpu.txt "$EPS" "$MAX_ITER" > logs/verify_cpu.txt
  $BIN logs/input_512.txt logs/out_gpu.txt "$EPS" "$MAX_ITER" 256 row_block > logs/verify_gpu.txt
  cat logs/verify_cpu.txt logs/verify_gpu.txt
  python3 - <<'PY' | tee logs/verify_compare.txt
def load(p):
    with open(p) as f:
        n = int(f.readline()); x = list(map(float, f.readline().split()))
        meta = {}
        for l in f:
            k, v = l.split()[:2]; meta[k] = v
    return x, meta
xc, mc = load("logs/out_cpu.txt"); xg, mg = load("logs/out_gpu.txt")
print("max|x_cpu - x_gpu| =", max(abs(a - b) for a, b in zip(xc, xg)))
print("iterations cpu/gpu =", mc.get("iterations"), mg.get("iterations"))
print("residual   cpu/gpu =", mc.get("residual"), mg.get("residual"))
PY
else
  echo "Пропущено (нет python3/g++/jacobi.cpp)."
fi

rm -f logs/tmp_out.txt
echo "=== Done. Results: results.csv, gpu_info.txt, logs/ ==="
