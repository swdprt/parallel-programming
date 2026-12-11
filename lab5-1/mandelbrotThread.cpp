#include <stdio.h>
#include <stdlib.h>
#include <thread>

#include "CycleTimer.h"

typedef struct {
    float x0, x1;
    float y0, y1;
    unsigned int width;
    unsigned int height;
    int maxIterations;
    int* output;
    int threadId;
    int numThreads;
    bool useInterleaved; // Новое поле для выбора режима
} WorkerArgs;


extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);


//
// workerThreadStart --
//
// Thread entrypoint.
void workerThreadStart(WorkerArgs* const args) {
    // Замер времени для каждого потока
    double startTime = CycleTimer::currentSeconds();

    if (args->useInterleaved) {
        // Режим 2: Чередование строк (Interleaved)
        // Каждый поток берет строку threadId, затем threadId + numThreads и т.д.
        for (unsigned int y = args->threadId; y < args->height; y += args->numThreads) {
            mandelbrotSerial(args->x0, args->y0, args->x1, args->y1,
                args->width, args->height,
                y, 1,
                args->maxIterations, args->output);
        }
    }
    else {
        // Режим 1: Блочное разделение (Block)
        // Делим высоту на равные блоки для каждого потока
        int rowsPerThread = args->height / args->numThreads;
        int startRow = args->threadId * rowsPerThread;

        // Последний поток забирает все оставшиеся строки (если height не делится нацело)
        int numRows = (args->threadId == args->numThreads - 1)
            ? (args->height - startRow)
            : rowsPerThread;

        mandelbrotSerial(args->x0, args->y0, args->x1, args->y1,
            args->width, args->height,
            startRow, numRows,
            args->maxIterations, args->output);
    }

    double endTime = CycleTimer::currentSeconds();

    // Вывод времени потока, если установлена переменная окружения PRINT_THREAD_TIME
    if (std::getenv("PRINT_THREAD_TIME") != nullptr) {
        printf("  [Thread %d] %.3f ms\n", args->threadId, (endTime - startTime) * 1000.f);
    }
}

//
// MandelbrotThread --
//
// Multi-threaded implementation of mandelbrot set image generation.
// Threads of execution are created by spawning std::threads.
void mandelbrotThread(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations, int output[])
{
    static constexpr int MAX_THREADS = 32;

    if (numThreads > MAX_THREADS)
    {
        fprintf(stderr, "Error: Max allowed threads is %d\n", MAX_THREADS);
        exit(1);
    }

    // Creates thread objects that do not yet represent a thread.
    std::thread workers[MAX_THREADS];
    WorkerArgs args[MAX_THREADS];

    // Проверяем, нужно ли использовать чередующийся режим
    bool useInterleaved = (std::getenv("USE_INTERLEAVED") != nullptr);

    for (int i = 0; i < numThreads; i++) {
        args[i].x0 = x0;
        args[i].y0 = y0;
        args[i].x1 = x1;
        args[i].y1 = y1;
        args[i].width = width;
        args[i].height = height;
        args[i].maxIterations = maxIterations;
        args[i].numThreads = numThreads;
        args[i].output = output;
        args[i].threadId = i;
        args[i].useInterleaved = useInterleaved;
    }

    // Spawn the worker threads.  Note that only numThreads-1 std::threads
    // are created and the main application thread is used as a worker
    // as well.
    for (int i = 1; i < numThreads; i++) {
        workers[i] = std::thread(workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // join worker threads
    for (int i = 1; i < numThreads; i++) {
        workers[i].join();
    }
}