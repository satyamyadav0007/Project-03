import argparse
import numpy as np
import tensorflow as tf
from .config import ARTIFACTS_DIR, CLASS_NAMES, IMAGE_HEIGHT, IMAGE_WIDTH


def main():
    parser = argparse.ArgumentParser(description="Classify one image with the trained CIFAR-10 CNN.")
    parser.add_argument("image_path", help="Path to an image file")
    args = parser.parse_args()
    model_path = ARTIFACTS_DIR / "cnn_cifar10.keras"
    if not model_path.exists():
        raise FileNotFoundError("Trained model not found. Run `python -m src.train` first.")
    image = tf.keras.utils.load_img(args.image_path, target_size=(IMAGE_HEIGHT, IMAGE_WIDTH), color_mode="rgb")
    array = tf.keras.utils.img_to_array(image)
    probabilities = model.predict(np.expand_dims(array, axis=0), verbose=0)[0]
    for index in np.argsort(probabilities)[-3:][::-1]:
        print(f"{CLASS_NAMES[int(index)]:12s} {probabilities[index]:.2%}")


if __name__ == "__main__":
    main()
