import os
import subprocess
import csv

print("Запуск тестов... Подождите пару минут.")
results = [["threads", "view1_block", "view1_interleaved", "view2_block", "view2_interleaved"]]

for t in [1, 2, 3, 4, 5, 6, 7, 8, 16]:
    def get_speedup(env_vars, view):
        env = os.environ.copy()
        env.update(env_vars)
        # Программа сама выводит speedup, мы его парсим
        out = subprocess.check_output(["./mandelbrot", "--threads", str(t), "--view", str(view)], env=env).decode()
        for line in out.split('\n'):
            if "speedup" in line:
                return line.split('(')[1].split('x')[0]
        return "0.00"

    # Запускаем 4 комбинации для каждого числа потоков
    v1b = get_speedup({}, 1)
    v1i = get_speedup({"USE_INTERLEAVED": "1"}, 1)
    v2b = get_speedup({}, 2)
    v2i = get_speedup({"USE_INTERLEAVED": "1"}, 2)
    
    results.append([t, v1b, v1i, v2b, v2i])
    print(f"Собрано для {t} потоков...")

# Сохраняем в CSV файл
with open("results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(results)

print("\n--- ИТОГОВАЯ ТАБЛИЦА (сохранена в results.csv) ---")
for row in results:
    print(row)

print("\n--- ВРЕМЯ ПОТОКОВ ДЛЯ 3 ПОТОКОВ (View 1) ---")
# Этот вывод нужен для пункта 3 отчета
os.environ["PRINT_THREAD_TIME"] = "1"
os.system("./mandelbrot --threads 3 --view 1")