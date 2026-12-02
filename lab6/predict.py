"""Проверка сохраненной модели на изображении или на тестовой выборке MNIST."""

import argparse
from pathlib import Path

import keras
import numpy as np
from PIL import Image, ImageOps


MODEL_PATH = Path(__file__).resolve().with_name("mnist_cnn.keras")


def prepare_images(images):
    return images.astype("float32")[..., np.newaxis] / 255.0


def read_digit(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("L")
    pixels = np.asarray(image)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    if np.median(border) > 127:
        image = ImageOps.invert(image)
    bounds = image.point(lambda value: 255 if value > 32 else 0).getbbox()
    if bounds is None:
        raise ValueError("цифра на изображении не найдена")
    if image.size != (28, 28):
        image = ImageOps.contain(image.crop(bounds), (20, 20), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (28, 28))
        canvas.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))
        image = canvas
    return np.asarray(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="PNG или JPEG с одной цифрой")
    source.add_argument("--test", action="store_true", help="проверка на тесте MNIST")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Файл модели не найден: {args.model}")
    model = keras.models.load_model(args.model)
    if args.test:
        _, (images, labels) = keras.datasets.mnist.load_data()
        loss, accuracy = model.evaluate(prepare_images(images), labels, verbose=0)
        print(f"Тест MNIST ({len(labels)} изображений): accuracy = {accuracy:.2%}, loss = {loss:.4f}")
        return

    try:
        image = read_digit(args.image)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    probabilities = model.predict(prepare_images(image[None, ...]), verbose=0)[0]
    digit = int(np.argmax(probabilities))
    print(f"Предсказанная цифра: {digit}. Вероятность по модели: {probabilities[digit]:.2%}")


if __name__ == "__main__":
    main()
