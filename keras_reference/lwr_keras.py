"""TensorFlow/Keras reference implementation of the Lightweight Residual-Capsule Network (LWR).

Note: On native Windows, TensorFlow >= 2.11 runs on CPU only. Use PyTorch scripts
in the repository root for native Windows CUDA GPU acceleration.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Add, Conv1D, Dense, Flatten, Input, Layer, LayerNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Allow importing utils when executed directly from keras_reference/
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils import DATASET_FILES, compute_metrics, load_dataset  # noqa: E402


class CapsuleLayer(Layer):
    """Dynamic routing-by-agreement capsule layer implemented in Keras."""

    def __init__(self, num_capsules: int = 10, dim_capsule: int = 8, routings: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.num_capsules = num_capsules
        self.dim_capsule = dim_capsule
        self.routings = routings

    def build(self, input_shape):
        self.input_num_capsules = input_shape[1]
        self.input_dim = input_shape[2]
        self.W = self.add_weight(
            shape=[self.input_num_capsules, self.num_capsules, self.dim_capsule, self.input_dim],
            initializer="glorot_uniform",
            trainable=True,
            name="W",
        )

    def call(self, inputs):
        inputs_expand = tf.expand_dims(tf.expand_dims(inputs, 2), -1)
        W_tiled = tf.expand_dims(self.W, 0)
        u_hat = tf.squeeze(tf.matmul(W_tiled, inputs_expand), -1)

        b = tf.zeros_like(u_hat[:, :, :, 0])
        for i in range(self.routings):
            c = tf.expand_dims(tf.nn.softmax(b, axis=2), -1)
            s = tf.reduce_sum(c * u_hat, axis=1)
            v = self.squash(s)
            if i < self.routings - 1:
                b += tf.reduce_sum(u_hat * tf.expand_dims(v, 1), axis=-1)
        return v

    def squash(self, s, axis=-1):
        s_squared_norm = tf.reduce_sum(tf.square(s), axis=axis, keepdims=True)
        scale = s_squared_norm / (1.0 + s_squared_norm)
        return scale * s / tf.sqrt(s_squared_norm + tf.keras.backend.epsilon())

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.num_capsules, self.dim_capsule)


def build_lwr_keras(input_dim: int, lr: float = 0.001) -> Model:
    """Build and compile the Keras LWR-Capsule Network."""
    inputs = Input(shape=(input_dim, 1))
    x = Conv1D(64, 3, activation="relu", padding="same")(inputs)
    x = Conv1D(64, 3, activation="relu", padding="same")(x)
    shortcut = Conv1D(64, 1, padding="same")(inputs)
    res = Add()([x, shortcut])
    res = LayerNormalization()(res)
    conv_reduce = Conv1D(16, 1, activation="relu")(res)
    caps = CapsuleLayer(num_capsules=10, dim_capsule=8, routings=3)(conv_reduce)
    caps_flat = Flatten()(caps)
    output = Dense(1, activation="sigmoid")(caps_flat)

    model = Model(inputs=inputs, outputs=output, name="LWR_Capsule_Keras")
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keras/TensorFlow reference training script for LWR-Capsule Network."
    )
    parser.add_argument(
        "--embedding",
        default="unirep",
        choices=sorted(DATASET_FILES.keys()),
        help="PLM embedding dataset to use.",
    )
    parser.add_argument("--data-dir", default=str(ROOT_DIR / "data"), help="Path to data directory.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    X_train, y_train, X_test, y_test = load_dataset(
        args.embedding, data_dir=args.data_dir, scale=False
    )
    X_train = np.expand_dims(X_train, axis=-1)
    X_test = np.expand_dims(X_test, axis=-1)

    model = build_lwr_keras(input_dim=X_train.shape[1], lr=args.lr)
    model.summary()
    model.fit(X_train, y_train, epochs=args.epochs, batch_size=args.batch_size, verbose=1)

    y_prob = model.predict(X_test, verbose=0).ravel()
    metrics = compute_metrics(y_test, y_prob)
    print("\n===== KERAS REFERENCE TEST RESULTS =====")
    for k, v in metrics.items():
        if k in ("MCC", "AUC"):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v:.2f}%")


if __name__ == "__main__":
    main()
