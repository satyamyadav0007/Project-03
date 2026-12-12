import random
import numpy as np
import tensorflow as tf
from .config import ARTIFACTS_DIR, MAX_EPOCHS, RANDOM_SEED
from .data import load_datasets
from .model import build_model
from .evaluate import evaluate_model, save_training_curves


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading CIFAR-10 (download occurs automatically on first run)...")
    train_ds, val_ds, test_ds, y_test = load_datasets()
    model = build_model()
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, min_delta=0.001,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2,
                                             min_lr=1e-6, verbose=1),
    ]
    print(f"Training for up to {MAX_EPOCHS} epochs; early stopping is enabled.")
    history = model.fit(train_ds, validation_data=val_ds, epochs=MAX_EPOCHS,
                        callbacks=callbacks, verbose=1)
    model.save(ARTIFACTS_DIR / "cnn_cifar10.keras")
    save_training_curves(history)
    evaluate_model(model, test_ds, y_test)
    print(f"Training complete. Outputs saved in: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
