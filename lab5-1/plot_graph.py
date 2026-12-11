import pandas as pd
import matplotlib.pyplot as plt
import os

# Проверяем, существует ли файл с данными
csv_file = "results.csv"
if not os.path.exists(csv_file):
    print(f"Ошибка: Файл {csv_file} не найден! Сначала запустите тесты.")
    exit(1)

# Читаем данные
df = pd.read_csv(csv_file)

# Фильтруем данные: берем только потоки от 1 до 8 (как на графике одногруппницы)
df_plot = df[df["threads"] <= 8]

# Создаем фигуру с двумя графиками (1 строка, 2 колонки)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# --- ГРАФИК 1: View 1 ---
ax1.plot(df_plot["threads"], df_plot["view1_block"], 
         marker="o", linewidth=2, markersize=7, 
         label="Блочное разделение (Block)", color="#C44E52")

ax1.plot(df_plot["threads"], df_plot["view1_interleaved"], 
         marker="s", linewidth=2, markersize=7, 
         label="Чередующееся (Interleaved)", color="#55A868")

# Линия аппаратного предела (замените 2 на реальное число vCPU, если оно другое)
ax1.axhline(y=2.0, linestyle="--", color="gray", alpha=0.7, label="Аппаратный предел")

ax1.set_title("View 1: Ускорение от числа потоков", fontsize=13, fontweight="bold")
ax1.set_xlabel("Количество потоков", fontsize=11)
ax1.set_ylabel("Ускорение (Speedup)", fontsize=11)
ax1.set_xticks(df_plot["threads"])  # Чтобы по оси X были только целые числа потоков
ax1.set_ylim(0.8, max(df_plot["view1_interleaved"].max(), 2.0) + 0.2) # Динамический предел по Y
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.legend(loc="lower right", fontsize=10)


# --- ГРАФИК 2: View 2 ---
ax2.plot(df_plot["threads"], df_plot["view2_block"], 
         marker="o", linewidth=2, markersize=7, 
         label="Блочное разделение (Block)", color="#C44E52")

ax2.plot(df_plot["threads"], df_plot["view2_interleaved"], 
         marker="s", linewidth=2, markersize=7, 
         label="Чередующееся (Interleaved)", color="#55A868")

# Линия аппаратного предела
ax2.axhline(y=2.0, linestyle="--", color="gray", alpha=0.7, label="Аппаратный предел")

ax2.set_title("View 2: Ускорение от числа потоков", fontsize=13, fontweight="bold")
ax2.set_xlabel("Количество потоков", fontsize=11)
ax2.set_ylabel("Ускорение (Speedup)", fontsize=11)
ax2.set_xticks(df_plot["threads"])
ax2.set_ylim(0.8, max(df_plot["view2_interleaved"].max(), 2.0) + 0.2)
ax2.grid(True, linestyle="--", alpha=0.6)
ax2.legend(loc="lower right", fontsize=10)

# Красивое расположение элементов и сохранение
plt.tight_layout()
plt.savefig("mandelbrot_benchmark.png", dpi=200)
print("График успешно сохранен в файл mandelbrot_benchmark.png")
plt.show() # Покажет график на экране (если запускаете локально с GUI)