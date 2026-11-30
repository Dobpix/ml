# -*- coding: utf-8 -*-
"""
Лабораторная работа №2. Pandas и основы python.

Вариант 7:  y = cos(x1) * x2^3

Запуск:  python lab02.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

print('=' * 60)
print('Лабораторная работа №2. Вариант 7: y = cos(x1) * x2^3')
print('=' * 60)

# ---------------------------------------------------------------------------
# 1. Генерация CSV-файла с тремя столбцами: x1, x2, y  (> 400 строк)
# ---------------------------------------------------------------------------
x1_min, x1_max = -2 * np.pi, 2 * np.pi
x2_min, x2_max = -2.0, 2.0

N = 21
x1 = np.linspace(x1_min, x1_max, N)
x2 = np.linspace(x2_min, x2_max, N)

X1, X2 = np.meshgrid(x1, x2)
Y = np.cos(X1) * X2 ** 3

df = pd.DataFrame({'x1': X1.ravel(), 'x2': X2.ravel(), 'y': Y.ravel()})
df.to_csv('lab02_data.csv', index=False)

print(f'\n[1] Сгенерировано строк: {len(df)} (> 400)')
print(df.head().to_string(index=False))

# ---------------------------------------------------------------------------
# 2. Чтение CSV с помощью pandas и построение 2D-графиков
# ---------------------------------------------------------------------------
data = pd.read_csv('lab02_data.csv')
print(f'\n[2] Прочитано строк: {len(data)}, столбцы: {list(data.columns)}')

x2_const = 1.0
x2_actual = data.loc[(data['x2'] - x2_const).abs().idxmin(), 'x2']
slice_x2 = data[np.isclose(data['x2'], x2_actual)].sort_values('x1')

x1_const = 0.0
x1_actual = data.loc[(data['x1'] - x1_const).abs().idxmin(), 'x1']
slice_x1 = data[np.isclose(data['x1'], x1_actual)].sort_values('x2')

fig2d, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(slice_x2['x1'], slice_x2['y'], 'o-', markersize=4,
             label=f'y(x1) при x2 = {x2_actual:.2f}')
axes[0].set_xlabel('x1')
axes[0].set_ylabel('y')
axes[0].set_title('y(x1) при фиксированном x2')
axes[0].grid(True)
axes[0].legend()

axes[1].plot(slice_x1['x2'], slice_x1['y'], 'o-', markersize=4,
             label=f'y(x2) при x1 = {x1_actual:.2f}')
axes[1].set_xlabel('x2')
axes[1].set_ylabel('y')
axes[1].set_title('y(x2) при фиксированном x1')
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
fig2d.savefig('lab02_2d.png', dpi=150)

# ---------------------------------------------------------------------------
# 3. Среднее, минимум, максимум по каждому столбцу
# ---------------------------------------------------------------------------
stats = data[['x1', 'x2', 'y']].agg(['mean', 'min', 'max']).T
print('\n[3] Среднее / минимум / максимум по столбцам:')
print(stats.to_string())

# ---------------------------------------------------------------------------
# 4. Сохранение в новый CSV строк, где x1 < mean(x1) ИЛИ x2 < mean(x2)
# ---------------------------------------------------------------------------
mean_x1 = data['x1'].mean()
mean_x2 = data['x2'].mean()

condition = (data['x1'] < mean_x1) | (data['x2'] < mean_x2)
filtered = data[condition]
filtered.to_csv('lab02_filtered.csv', index=False)

print(f'\n[4] mean(x1) = {mean_x1:.6f}, mean(x2) = {mean_x2:.6f}')
print(f'    Отобрано строк: {len(filtered)} из {len(data)}')
print(filtered.head().to_string(index=False))

# ---------------------------------------------------------------------------
# 5. 3D-график функции y(x1, x2) с помощью mplot3d
# ---------------------------------------------------------------------------
fig3d = plt.figure(figsize=(10, 8))
ax = fig3d.add_subplot(111, projection='3d')

surf = ax.plot_surface(X1, X2, Y, cmap='viridis', alpha=0.85, edgecolor='none')
ax.scatter(X1.ravel(), X2.ravel(), Y.ravel(), c=Y.ravel(),
           cmap='viridis', s=2, alpha=0.4)

ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
ax.set_title('3D-график: y = cos(x1) * x2^3')
fig3d.colorbar(surf, shrink=0.6, aspect=20, label='y')

fig3d.savefig('lab02_3d.png', dpi=150)

print('\n[5] Графики сохранены в lab02_2d.png и lab02_3d.png')
print('\nГотово. Созданы файлы: lab02_data.csv, lab02_filtered.csv, '
      'lab02_2d.png, lab02_3d.png')
