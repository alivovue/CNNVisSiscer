"""Configurable two-dimensional CNN for classifying encoded time-series images."""

from __future__ import annotations


def _positive_int(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer.")
    return int(value)


def build_model(image_size: int = 24, kernel_size: int = 3, filters: int = 16,
                channels: int = 1, learning_rate: float = 1e-3, seed: int = 42):
    """Build a 3-block Conv2D classifier following Rahadian et al. (2023) and Chen and Shi (2019)."""
    for value, name in (
        (image_size, "Image size"),
        (kernel_size, "Kernel size"),
        (filters, "Base filter count"),
        (channels, "Channel count"),
    ):
        _positive_int(value, name)
    if kernel_size > image_size:
        raise ValueError("Kernel size must not exceed the encoded image size.")
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    layers = [tf.keras.layers.Input(shape=(image_size, image_size, channels), name="encoded_image")]
    spatial = image_size
    for block_idx, mult in enumerate((1, 2, 4), start=1):
        layers.append(
            tf.keras.layers.Conv2D(
                filters * mult,
                (kernel_size, kernel_size),
                padding="same",
                activation="relu",
                name=f"conv2d_{block_idx}",
            )
        )
        if spatial >= 2:
            layers.append(tf.keras.layers.MaxPooling2D((2, 2), name=f"pool_{block_idx}"))
            spatial //= 2

    layers.extend([
        tf.keras.layers.Flatten(name="flatten"),
        tf.keras.layers.Dense(128, activation="relu", name="dense_features"),
        tf.keras.layers.Dense(1, activation="sigmoid", name="class_probability"),
    ])
    model = tf.keras.Sequential(layers, name="time_series_image_cnn2d")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    return model
