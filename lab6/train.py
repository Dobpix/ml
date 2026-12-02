"""Обучение сверточной сети на MNIST и сохранение модели."""

import argparse
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from predict import MODEL_PATH, prepare_images


FOLDER = Path(__file__).resolve().parent


def build_model():
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(2),
        keras.layers.Flatten(),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.25),
        keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def plot_history(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    epochs = np.arange(1, len(history["loss"]) + 1)
    for ax, metric, title in zip(axes, ("accuracy", "loss"), ("Доля верных ответов", "Функция потерь")):
        ax.plot(epochs, history[metric], "o-", label="Обучение")
        ax.plot(epochs, history[f"val_{metric}"], "s--", label="Валидация")
        ax.set(xlabel="Эпоха", ylabel=title, xticks=epochs)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--plot", type=Path, default=FOLDER / "learning_curves.png")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs должно быть положительным")
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.plot.parent.mkdir(parents=True, exist_ok=True)

    keras.utils.set_random_seed(42)
    (x_all, y_all), (x_test, y_test) = keras.datasets.mnist.load_data()
    order = np.random.default_rng(42).permutation(len(x_all))
    train, val = order[:54000], order[54000:]

    model = build_model()
    history = model.fit(
        prepare_images(x_all[train]), y_all[train],
        validation_data=(prepare_images(x_all[val]), y_all[val]),
        batch_size=128, epochs=args.epochs, verbose=2,
        callbacks=[keras.callbacks.ModelCheckpoint(
            args.model, monitor="val_accuracy", mode="max", save_best_only=True,
        )],
    ).history
    plot_history(history, args.plot)

    best_epoch = int(np.argmax(history["val_accuracy"])) + 1
    best_model = keras.models.load_model(args.model)
    loss, accuracy = best_model.evaluate(prepare_images(x_test), y_test, verbose=0)
    print(f"Лучшая эпоха: {best_epoch}. Тест: loss = {loss:.4f}, accuracy = {accuracy:.2%}")


if __name__ == "__main__":
    main()
