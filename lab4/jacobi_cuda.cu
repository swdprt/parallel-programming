// jacobi_cuda.cu
// Лабораторная работа №4: метод Якоби для СЛАУ Ax = b на GPU (CUDA).
// Модификация последовательной программы jacobi.cpp из л/р №1.
//
// Использование:
//   ./jacobi_cuda <input_file | gen:N> [output_file] [eps] [max_iter] [block_size] [mode]
//
//   input_file  - файл в формате л/р №1 (n, матрица A построчно, вектор b)
//   gen:N       - сгенерировать в памяти систему размера N с диагональным
//                 преобладанием (детерминированно, известное решение x*)
//   output_file - выходной файл (по умолчанию output.txt), формат как в л/р №1
//   eps         - критерий останова ||x_new - x||_2 < eps (по умолчанию 1e-6)
//   max_iter    - максимум итераций (по умолчанию 100000)
//   block_size  - число потоков в блоке (по умолчанию 256)
//   mode        - cpu         : последовательная версия (baseline из л/р №1)
//                 row_thread  : GPU, один поток = одна строка матрицы
//                 row_block   : GPU, один блок = одна строка (коалесцированное
//                               чтение + редукция в разделяемой памяти)
//                 (по умолчанию row_block)
//
// Для режима row_block block_size должен быть степенью двойки (32..1024).
//
// Кроме файла результата программа печатает одну машиночитаемую строку
//   RESULT,mode,n,block,grid,iterations,loop_ms,total_ms,residual,max_err
// которую использует run_experiments.sh для сборки results.csv.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err__ = (call);                                               \
        if (err__ != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                         cudaGetErrorString(err__));                              \
            std::exit(2);                                                         \
        }                                                                         \
    } while (0)

// Конфигурация вспомогательных ядер редукции (не варьируется в экспериментах)
static const int RED_THREADS = 256;
static const int RED_MAX_BLOCKS = 1024;

// ---------------------------------------------------------------------------
// Ядра
// ---------------------------------------------------------------------------

// Вариант 1: один поток обрабатывает одну строку.
// Соседние потоки читают элементы A с шагом n -> обращения к глобальной памяти
// не коалесцированы (это сознательно, для сравнения с вариантом 2).
__global__ void jacobi_row_thread(const double* __restrict__ A,
                                  const double* __restrict__ b,
                                  const double* __restrict__ x,
                                  double* __restrict__ x_new, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double* Ai = A + (size_t)i * n;
    double sigma = 0.0;
    for (int j = 0; j < n; ++j) {
        if (j != i) sigma += Ai[j] * x[j];
    }
    x_new[i] = (b[i] - sigma) / Ai[i];
}

// Вариант 2: один блок обрабатывает одну строку (grid = n блоков).
// Потоки блока читают подряд идущие элементы строки (коалесцированно),
// частичные суммы сворачиваются в разделяемой памяти.
// blockDim.x должен быть степенью двойки.
__global__ void jacobi_row_block(const double* __restrict__ A,
                                 const double* __restrict__ b,
                                 const double* __restrict__ x,
                                 double* __restrict__ x_new, int n) {
    extern __shared__ double sh[];
    int i = blockIdx.x;
    int tid = threadIdx.x;
    const double* Ai = A + (size_t)i * n;

    double sum = 0.0;
    for (int j = tid; j < n; j += blockDim.x) {
        if (j != i) sum += Ai[j] * x[j];
    }
    sh[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    if (tid == 0) x_new[i] = (b[i] - sh[0]) / Ai[i];
}

// Редукция, шаг 1: частичные суммы квадратов разностей (grid-stride loop).
__global__ void diff_partial(const double* __restrict__ x,
                             const double* __restrict__ x_new,
                             double* __restrict__ partial, int n) {
    __shared__ double sh[RED_THREADS];
    int tid = threadIdx.x;
    double s = 0.0;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        double d = x_new[i] - x[i];
        s += d * d;
    }
    sh[tid] = s;
    __syncthreads();
    for (int k = blockDim.x >> 1; k > 0; k >>= 1) {
        if (tid < k) sh[tid] += sh[tid + k];
        __syncthreads();
    }
    if (tid == 0) partial[blockIdx.x] = sh[0];
}

// Редукция, шаг 2: один блок суммирует частичные суммы, результат - sqrt.
__global__ void diff_final(const double* __restrict__ partial, int count,
                           double* __restrict__ out) {
    __shared__ double sh[RED_THREADS];
    int tid = threadIdx.x;
    double s = 0.0;
    for (int i = tid; i < count; i += blockDim.x) s += partial[i];
    sh[tid] = s;
    __syncthreads();
    for (int k = blockDim.x >> 1; k > 0; k >>= 1) {
        if (tid < k) sh[tid] += sh[tid + k];
        __syncthreads();
    }
    if (tid == 0) *out = sqrt(sh[0]);
}

// ---------------------------------------------------------------------------
// Ввод / генерация данных
// ---------------------------------------------------------------------------

static bool readInput(const std::string& filename, int& n, std::vector<double>& A,
                      std::vector<double>& b) {
    std::ifstream fin(filename);
    if (!fin) {
        std::cerr << "Ошибка: не удалось открыть входной файл " << filename << std::endl;
        return false;
    }
    fin >> n;
    if (n <= 0) {
        std::cerr << "Ошибка: некорректный размер системы n = " << n << std::endl;
        return false;
    }
    A.resize((size_t)n * (size_t)n);
    b.resize(n);
    for (size_t i = 0; i < (size_t)n * n; ++i) {
        if (!(fin >> A[i])) {
            std::cerr << "Ошибка: не удалось прочитать элемент матрицы A[" << i << "]" << std::endl;
            return false;
        }
    }
    for (int i = 0; i < n; ++i) {
        if (!(fin >> b[i])) {
            std::cerr << "Ошибка: не удалось прочитать элемент вектора b[" << i << "]" << std::endl;
            return false;
        }
    }
    return true;
}

// Детерминированный генератор (xorshift64*), значения в [-1, 1].
static inline double rnd(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    uint64_t r = s * 2685821657736338717ULL;
    return ((double)(r >> 11) / 9007199254740992.0) * 2.0 - 1.0;
}

// Система с диагональным преобладанием: a_ii = 1.1 * sum_{j!=i} |a_ij|,
// решение x*_i = 1 + (i mod 10) / 10, b = A x*.
static void generateSystem(int n, std::vector<double>& A, std::vector<double>& b,
                           std::vector<double>& x_true) {
    A.assign((size_t)n * n, 0.0);
    b.assign(n, 0.0);
    x_true.resize(n);
    for (int i = 0; i < n; ++i) x_true[i] = 1.0 + (i % 10) / 10.0;
    uint64_t seed = 88172645463325252ULL;
    for (int i = 0; i < n; ++i) {
        double* Ai = &A[(size_t)i * n];
        double sumabs = 0.0;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            Ai[j] = rnd(seed);
            sumabs += std::fabs(Ai[j]);
        }
        Ai[i] = 1.1 * sumabs + 1.0;
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += Ai[j] * x_true[j];
        b[i] = s;
    }
}

// ---------------------------------------------------------------------------
// Последовательная версия (baseline из л/р №1)
// ---------------------------------------------------------------------------

static int jacobiCPU(int n, const std::vector<double>& A, const std::vector<double>& b,
                     std::vector<double>& x, double eps, int max_iter) {
    std::vector<double> xn(n, 0.0);
    x.assign(n, 0.0);
    int iter;
    for (iter = 0; iter < max_iter; ++iter) {
        for (int i = 0; i < n; ++i) {
            double sigma = 0.0;
            const double* Ai = &A[(size_t)i * n];
            for (int j = 0; j < n; ++j)
                if (j != i) sigma += Ai[j] * x[j];
            xn[i] = (b[i] - sigma) / Ai[i];
        }
        double diff = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = xn[i] - x[i];
            diff += d * d;
        }
        diff = std::sqrt(diff);
        x.swap(xn);
        if (diff < eps) {
            ++iter;
            break;
        }
    }
    return iter;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Использование: " << argv[0]
                  << " <input_file | gen:N> [output_file] [eps] [max_iter] [block_size] [mode]\n"
                  << "  mode: cpu | row_thread | row_block (по умолчанию row_block)\n";
        return 1;
    }
    const std::string input = argv[1];
    const std::string output_file = (argc >= 3) ? argv[2] : "output.txt";
    const double eps = (argc >= 4) ? std::atof(argv[3]) : 1e-6;
    const int max_iter = (argc >= 5) ? std::atoi(argv[4]) : 100000;
    const int block = (argc >= 6) ? std::atoi(argv[5]) : 256;
    const std::string mode = (argc >= 7) ? argv[6] : "row_block";

    if (mode != "cpu" && mode != "row_thread" && mode != "row_block") {
        std::cerr << "Ошибка: неизвестный режим " << mode << std::endl;
        return 1;
    }
    if (mode != "cpu") {
        if (block < 1 || block > 1024) {
            std::cerr << "Ошибка: block_size должен быть в диапазоне 1..1024" << std::endl;
            return 1;
        }
        if (mode == "row_block" && (block & (block - 1)) != 0) {
            std::cerr << "Ошибка: для row_block block_size должен быть степенью двойки" << std::endl;
            return 1;
        }
    }

    int n = 0;
    std::vector<double> A, b, x_true;
    bool have_true = false;
    if (input.rfind("gen:", 0) == 0) {
        n = std::atoi(input.c_str() + 4);
        if (n <= 0) {
            std::cerr << "Ошибка: некорректный размер в gen:N" << std::endl;
            return 1;
        }
        generateSystem(n, A, b, x_true);
        have_true = true;
    } else if (!readInput(input, n, A, b)) {
        return 1;
    }

    for (int i = 0; i < n; ++i) {
        if (std::fabs(A[(size_t)i * n + i]) < 1e-14) {
            std::cerr << "Ошибка: нулевой диагональный элемент A[" << i << "][" << i << "]" << std::endl;
            return 1;
        }
    }

    std::vector<double> x(n, 0.0);
    int iter = 0;
    double loop_ms = 0.0, total_ms = 0.0;
    int grid = 0;

    if (mode == "cpu") {
        auto t0 = std::chrono::high_resolution_clock::now();
        iter = jacobiCPU(n, A, b, x, eps, max_iter);
        auto t1 = std::chrono::high_resolution_clock::now();
        loop_ms = total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else {
        CUDA_CHECK(cudaFree(0));  // инициализация контекста вне замеров

        grid = (mode == "row_thread") ? (n + block - 1) / block : n;
        const int red_blocks = std::min((n + RED_THREADS - 1) / RED_THREADS, RED_MAX_BLOCKS);
        const size_t shmem = (mode == "row_block") ? (size_t)block * sizeof(double) : 0;

        double *dA, *db, *dx, *dxn, *dpart, *ddiff;
        auto t_total0 = std::chrono::high_resolution_clock::now();

        CUDA_CHECK(cudaMalloc(&dA, (size_t)n * n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&db, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dx, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dxn, n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&dpart, red_blocks * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&ddiff, sizeof(double)));
        CUDA_CHECK(cudaMemcpy(dA, A.data(), (size_t)n * n * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, b.data(), n * sizeof(double), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(dx, 0, n * sizeof(double)));
        CUDA_CHECK(cudaMemset(dxn, 0, n * sizeof(double)));

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventRecord(ev0));

        double h_diff = 0.0;
        for (iter = 0; iter < max_iter; ++iter) {
            if (mode == "row_thread")
                jacobi_row_thread<<<grid, block>>>(dA, db, dx, dxn, n);
            else
                jacobi_row_block<<<grid, block, shmem>>>(dA, db, dx, dxn, n);
            diff_partial<<<red_blocks, RED_THREADS>>>(dx, dxn, dpart, n);
            diff_final<<<1, RED_THREADS>>>(dpart, red_blocks, ddiff);
            CUDA_CHECK(cudaGetLastError());
            // копирование одного числа синхронизирует хост с устройством
            CUDA_CHECK(cudaMemcpy(&h_diff, ddiff, sizeof(double), cudaMemcpyDeviceToHost));
            std::swap(dx, dxn);
            if (h_diff < eps) {
                ++iter;
                break;
            }
        }

        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        loop_ms = ms;

        CUDA_CHECK(cudaMemcpy(x.data(), dx, n * sizeof(double), cudaMemcpyDeviceToHost));
        auto t_total1 = std::chrono::high_resolution_clock::now();
        total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();

        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(db));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dxn));
        CUDA_CHECK(cudaFree(dpart));
        CUDA_CHECK(cudaFree(ddiff));
    }

    // Невязка ||Ax - b||_2 (на CPU, в двойной точности)
    double residual = 0.0;
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        const double* Ai = &A[(size_t)i * n];
        for (int j = 0; j < n; ++j) s += Ai[j] * x[j];
        double r = s - b[i];
        residual += r * r;
    }
    residual = std::sqrt(residual);

    // Максимальная ошибка относительно известного решения (только для gen:N)
    double max_err = -1.0;
    if (have_true) {
        max_err = 0.0;
        for (int i = 0; i < n; ++i) max_err = std::max(max_err, std::fabs(x[i] - x_true[i]));
    }

    std::ofstream fout(output_file);
    if (!fout) {
        std::cerr << "Ошибка: не удалось открыть выходной файл " << output_file << std::endl;
        return 1;
    }
    fout.precision(12);
    fout << n << "\n";
    for (int i = 0; i < n; ++i) fout << x[i] << (i + 1 < n ? ' ' : '\n');
    fout << "iterations " << iter << "\n";
    fout << "time_ms " << loop_ms << "\n";
    fout << "total_time_ms " << total_ms << "\n";
    fout << "residual " << residual << "\n";
    fout << "eps " << eps << "\n";
    fout << "problem_size " << n << "\n";
    fout << "mode " << mode << "\n";
    if (mode != "cpu") fout << "block_size " << block << "\ngrid_size " << grid << "\n";

    std::cout << "Метод Якоби (" << mode << ") завершён.\n";
    std::cout << "n = " << n << ", итераций = " << iter << ", время цикла = " << loop_ms
              << " мс, полное время = " << total_ms << " мс\n";
    std::cout << "невязка ||Ax-b|| = " << residual;
    if (have_true) std::cout << ", max|x-x*| = " << max_err;
    std::cout << "\n";
    if (iter >= max_iter) std::cout << "ВНИМАНИЕ: достигнут лимит итераций.\n";
    std::cout << "Результат записан в " << output_file << std::endl;

    std::printf("RESULT,%s,%d,%d,%d,%d,%.6f,%.6f,%.6e,%.6e\n", mode.c_str(), n,
                mode == "cpu" ? 0 : block, grid, iter, loop_ms, total_ms, residual, max_err);
    return 0;
}
