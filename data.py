import tensorflow as tf
from .config import BATCH_SIZE, RANDOM_SEED, VALIDATION_SPLIT


def load_datasets():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train = y_train.squeeze().astype("int64")
    y_test = y_test.squeeze().astype("int64")

    # Reserve a deterministic validation subset from the training set.
    split_at = int(len(x_train) * (1.0 - VALIDATION_SPLIT))
    x_fit, x_val = x_train[:split_at], x_train[split_at:]
    y_fit, y_val = y_train[:split_at], y_train[split_at:]

    train_ds = tf.data.Dataset.from_tensor_slices((x_fit, y_fit))
    train_ds = train_ds.shuffle(len(x_fit), seed=RANDOM_SEED, reshuffle_each_iteration=True)
    train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, test_ds, y_test
