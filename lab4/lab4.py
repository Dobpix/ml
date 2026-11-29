import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")

# 1. Загружаем данные
data_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data_banknote_authentication.txt"
)
df = pd.read_csv(data_path, header=None)
df.columns = ["variance", "skewness", "curtosis", "entropy", "class"]
print("Размер данных:", df.shape)
print(df.head())

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# 2. Делим выборку на обучающую, валидационную и тестовую (60/20/20)
np.random.seed(42)
idx = np.random.permutation(len(X))
n = len(X)

train_idx = idx[: int(0.6 * n)]
val_idx = idx[int(0.6 * n) : int(0.8 * n)]
test_idx = idx[int(0.8 * n) :]

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]

print("Обучающая выборка:", X_train.shape)
print("Валидационная выборка:", X_val.shape)
print("Тестовая выборка:", X_test.shape)

# Масштабирование признаков
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# 4. Обучаем Perceptron
per = Perceptron(random_state=42)
per.fit(X_train, y_train)

print("\n--- Perceptron ---")
print("Точность на обучающей:", round(accuracy_score(y_train, per.predict(X_train)), 4))
print("Точность на валидационной:", round(accuracy_score(y_val, per.predict(X_val)), 4))
print("Точность на тестовой:", round(accuracy_score(y_test, per.predict(X_test)), 4))

# 5. Обучаем MLPClassifier
mlp = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42)
mlp.fit(X_train, y_train)

print("\n--- MLPClassifier (по умолчанию) ---")
print("Точность на обучающей:", round(accuracy_score(y_train, mlp.predict(X_train)), 4))
print("Точность на валидационной:", round(accuracy_score(y_val, mlp.predict(X_val)), 4))
print("Точность на тестовой:", round(accuracy_score(y_test, mlp.predict(X_test)), 4))

# 6. Эксперименты по подбору параметров (на MLPClassifier)

# 6.1 Коэффициент обучения (learning_rate_init), оптимизатор sgd
learning_rates = [0.0001, 0.001, 0.01, 0.1, 1.0]
train_scores = []
val_scores = []

for lr in learning_rates:
    m = MLPClassifier(
        hidden_layer_sizes=(10,),
        solver="sgd",
        learning_rate_init=lr,
        max_iter=1000,
        random_state=42,
    )
    m.fit(X_train, y_train)
    train_scores.append(accuracy_score(y_train, m.predict(X_train)))
    val_scores.append(accuracy_score(y_val, m.predict(X_val)))

plt.figure()
plt.plot(learning_rates, train_scores, marker="o", label="обучающая")
plt.plot(learning_rates, val_scores, marker="o", label="валидационная")
plt.xscale("log")
plt.xlabel("Коэффициент обучения")
plt.ylabel("Точность")
plt.title("Точность от коэффициента обучения")
plt.legend()
plt.grid(True)
plt.show()

best_lr = learning_rates[int(np.argmax(val_scores))]
print("Лучший коэффициент обучения:", best_lr)

# 6.2 Параметр регуляризации alpha
alphas = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
train_scores = []
val_scores = []

for a in alphas:
    m = MLPClassifier(hidden_layer_sizes=(10,), alpha=a, max_iter=1000, random_state=42)
    m.fit(X_train, y_train)
    train_scores.append(accuracy_score(y_train, m.predict(X_train)))
    val_scores.append(accuracy_score(y_val, m.predict(X_val)))

plt.figure()
plt.plot(alphas, train_scores, marker="o", label="обучающая")
plt.plot(alphas, val_scores, marker="o", label="валидационная")
plt.xscale("log")
plt.xlabel("Параметр регуляризации alpha")
plt.ylabel("Точность")
plt.title("Точность от параметра регуляризации")
plt.legend()
plt.grid(True)
plt.show()

best_alpha = alphas[int(np.argmax(val_scores))]
print("Лучший параметр регуляризации alpha:", best_alpha)

# 6.3 Сравнение функций оптимизации
solvers = ["lbfgs", "sgd", "adam"]
val_scores = []

for s in solvers:
    m = MLPClassifier(
        hidden_layer_sizes=(10,), solver=s, max_iter=1000, random_state=42
    )
    m.fit(X_train, y_train)
    val_scores.append(accuracy_score(y_val, m.predict(X_val)))

plt.figure()
plt.bar(solvers, val_scores)
plt.xlabel("Функция оптимизации")
plt.ylabel("Точность на валидационной выборке")
plt.title("Сравнение функций оптимизации")
plt.grid(True, axis="y")
plt.show()

best_solver = solvers[int(np.argmax(val_scores))]
print("Лучшая функция оптимизации:", best_solver)

# 7. Итоговая модель с лучшими параметрами
best_mlp = MLPClassifier(
    hidden_layer_sizes=(10,),
    solver=best_solver,
    alpha=best_alpha,
    max_iter=1000,
    random_state=42,
)
best_mlp.fit(X_train, y_train)

print("\n--- Итоговая модель MLPClassifier ---")
print("Параметры: solver =", best_solver, ", alpha =", best_alpha)
print(
    "Точность на тестовой:", round(accuracy_score(y_test, best_mlp.predict(X_test)), 4)
)
