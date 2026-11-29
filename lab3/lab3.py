# -*- coding: utf-8 -*-
"""
Лабораторная работа №3. Линейная регрессия
Вариант 7: Concrete Slump Test (просадка бетонной смеси)

Набор данных: 103 замера бетонной смеси.
Признаки (7): Cement, Slag, Fly ash, Water, SP, Coarse Aggr., Fine Aggr.
Целевая переменная: Compressive Strength (28-day)(Mpa) - прочность на сжатие.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

# 1. Загружаем данные
# путь считаем от самого скрипта, чтобы запуск работал из любой папки
data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'slump_test.data')
df = pd.read_csv(data_path)
print('Размер данных:', df.shape)
print(df.head())

features = ['Cement', 'Slag', 'Fly ash', 'Water', 'SP', 'Coarse Aggr.', 'Fine Aggr.']
target = 'Compressive Strength (28-day)(Mpa)'

X = df[features].values
y = df[target].values

# 2. Делим выборку на обучающую и тестовую ВРУЧНУЮ (train_test_split нельзя)
np.random.seed(42)
idx = np.random.permutation(len(X))
train_size = int(0.8 * len(X))

train_idx = idx[:train_size]
test_idx = idx[train_size:]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print('Обучающая выборка:', X_train.shape)
print('Тестовая выборка:', X_test.shape)

# 3. Обучаем линейную регрессию
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Проверяем точность на тестовой выборке
y_pred = model.predict(X_test)

print('\n--- Линейная регрессия ---')
print('R^2 на обучающей:', round(r2_score(y_train, model.predict(X_train)), 4))
print('R^2 на тестовой:', round(r2_score(y_test, y_pred), 4))
print('MSE на тестовой:', round(mean_squared_error(y_test, y_pred), 4))

# 5. Полиномиальная регрессия. Строим график точности от степени полинома
degrees = [1, 2, 3, 4, 5]
train_scores = []
test_scores = []

for d in degrees:
    poly = PolynomialFeatures(degree=d, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)

    # масштабируем признаки, т.к. они имеют разные величины
    scaler = StandardScaler()
    X_train_poly = scaler.fit_transform(X_train_poly)
    X_test_poly = scaler.transform(X_test_poly)

    lr = LinearRegression()
    lr.fit(X_train_poly, y_train)

    train_scores.append(r2_score(y_train, lr.predict(X_train_poly)))
    test_scores.append(r2_score(y_test, lr.predict(X_test_poly)))

plt.figure()
plt.plot(degrees, train_scores, marker='o', label='обучающая')
plt.plot(degrees, test_scores, marker='o', label='тестовая')
plt.xlabel('Степень полинома')
plt.ylabel('R^2')
plt.title('Точность полиномиальной регрессии')
plt.legend()
plt.grid(True)
plt.show()

# 6. Регуляризация (Ridge). Строим график точности от коэффициента регуляризации
# Берём полином 3-й степени, на котором видно переобучение
poly = PolynomialFeatures(degree=3, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

scaler = StandardScaler()
X_train_poly = scaler.fit_transform(X_train_poly)
X_test_poly = scaler.transform(X_test_poly)

alphas = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
train_scores = []
test_scores = []

for a in alphas:
    ridge = Ridge(alpha=a)
    ridge.fit(X_train_poly, y_train)
    train_scores.append(r2_score(y_train, ridge.predict(X_train_poly)))
    test_scores.append(r2_score(y_test, ridge.predict(X_test_poly)))

plt.figure()
plt.plot(alphas, train_scores, marker='o', label='обучающая')
plt.plot(alphas, test_scores, marker='o', label='тестовая')
plt.xscale('log')
plt.xlabel('Коэффициент регуляризации alpha')
plt.ylabel('R^2')
plt.title('Точность с регуляризацией Ridge')
plt.legend()
plt.grid(True)
plt.show()

best_alpha = alphas[np.argmax(test_scores)]
print('\n--- Регуляризация ---')
print('Лучший alpha:', best_alpha)
print('R^2 на тестовой при лучшем alpha:', round(max(test_scores), 4))
