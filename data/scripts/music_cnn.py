"""Modelo CNN y utilidades de entrenamiento para espectrogramas mel."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = ROOT / "data" / "spectrograms"

# Compatible con generar_espectrogramas.py
N_MELS = 128
SPEC_WIDTH = 1292
DB_MIN = -80.0
DB_MAX = 0.0

# Entrada del modelo: menos ancho → entrena más rápido y generaliza mejor
MODEL_HEIGHT = 128
MODEL_WIDTH = 256

SONG_KEY_RE = re.compile(r"^(\d{3})_.+_w\d+\.npy$")


class SpecAugment(layers.Layer):
    """Mascaras aleatorias en frecuencia/tiempo (estilo SpecAugment)."""

    def __init__(
        self,
        freq_mask: int = 16,
        time_mask: int = 24,
        n_freq_masks: int = 2,
        n_time_masks: int = 2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.freq_mask = freq_mask
        self.time_mask = time_mask
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks

    def call(self, inputs, training=False):
        if not training:
            return inputs

        batch = tf.shape(inputs)[0]
        height = tf.shape(inputs)[1]
        width = tf.shape(inputs)[2]
        channels = tf.shape(inputs)[3]
        x = tf.reshape(inputs, (batch, height, width, channels))

        for _ in range(self.n_freq_masks):
            f = tf.random.uniform([], 0, self.freq_mask + 1, dtype=tf.int32)
            f0 = tf.random.uniform([], 0, height - f, dtype=tf.int32)
            mask = tf.concat(
                [
                    tf.ones((batch, f0, width, channels)),
                    tf.zeros((batch, f, width, channels)),
                    tf.ones((batch, height - f0 - f, width, channels)),
                ],
                axis=1,
            )
            x = x * mask

        for _ in range(self.n_time_masks):
            t = tf.random.uniform([], 0, self.time_mask + 1, dtype=tf.int32)
            t0 = tf.random.uniform([], 0, width - t, dtype=tf.int32)
            mask = tf.concat(
                [
                    tf.ones((batch, height, t0, channels)),
                    tf.zeros((batch, height, t, channels)),
                    tf.ones((batch, height, width - t0 - t, channels)),
                ],
                axis=2,
            )
            x = x * mask

        return x


def normalize_spec(raw: np.ndarray) -> np.ndarray:
    """dB [-80, 0] → [0, 1]."""
    return np.clip((raw.astype("float32") + 80.0) / 80.0, 0.0, 1.0)


def resize_spec(spec: np.ndarray, height: int = MODEL_HEIGHT, width: int = MODEL_WIDTH) -> np.ndarray:
    spec = tf.image.resize(spec[..., np.newaxis], (height, width), method="bilinear")
    return spec.numpy()


def load_npy(path: Path, height: int = MODEL_HEIGHT, width: int = MODEL_WIDTH) -> np.ndarray:
    raw = np.load(path)
    spec = normalize_spec(raw)
    spec = resize_spec(spec, height, width)
    return spec


def song_key_from_path(path: Path) -> str:
    """Agrupa ventanas de la misma canción para evaluación."""
    match = SONG_KEY_RE.match(path.name)
    if match:
        return f"{path.parent.name}/{match.group(1)}"
    return f"{path.parent.name}/{path.stem}"


def discover_samples(split: str, spec_dir: Path = SPEC_DIR) -> list[tuple[Path, str]]:
    split_dir = spec_dir / split
    samples: list[tuple[Path, str]] = []
    for band_dir in sorted(split_dir.iterdir()):
        if not band_dir.is_dir():
            continue
        band = band_dir.name
        for npy in sorted(band_dir.glob("*.npy")):
            samples.append((npy, band))
    return samples


def load_split_arrays(
    split: str,
    class_to_idx: dict[str, int] | None = None,
    spec_dir: Path = SPEC_DIR,
    height: int = MODEL_HEIGHT,
    width: int = MODEL_WIDTH,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int], list[str]]:
    samples = discover_samples(split, spec_dir)
    if not samples:
        raise FileNotFoundError(f"No hay .npy en {spec_dir / split}")

    bands = sorted({band for _, band in samples})
    if class_to_idx is None:
        class_to_idx = {band: i for i, band in enumerate(bands)}

    xs = np.stack([load_npy(path, height, width) for path, _ in samples], axis=0)
    ys = np.array([class_to_idx[band] for _, band in samples], dtype=np.int32)
    song_keys = [song_key_from_path(path) for path, _ in samples]
    return xs, ys, song_keys, class_to_idx, bands


def build_music_cnn(
    num_classes: int,
    input_shape: tuple[int, int, int] = (MODEL_HEIGHT, MODEL_WIDTH, 1),
    learning_rate: float = 0.001,
    label_smoothing: float = 0.05,
) -> keras.Model:
    """CNN profunda con BN + SpecAugment, pensada para mel-espectrogramas."""
    inputs = keras.Input(shape=input_shape, name="input")

    x = SpecAugment(name="spec_augment")(inputs)

    filters_schedule = [32, 64, 128, 256]
    for i, filters in enumerate(filters_schedule, start=1):
        x = layers.Conv2D(
            filters,
            (3, 3),
            padding="same",
            use_bias=False,
            kernel_regularizer=keras.regularizers.l2(1e-4),
            name=f"conv_{i}a",
        )(x)
        x = layers.BatchNormalization(name=f"bn_{i}a")(x)
        x = layers.Activation("relu", name=f"relu_{i}a")(x)

        x = layers.Conv2D(
            filters,
            (3, 3),
            padding="same",
            use_bias=False,
            kernel_regularizer=keras.regularizers.l2(1e-4),
            name=f"conv_{i}b",
        )(x)
        x = layers.BatchNormalization(name=f"bn_{i}b")(x)
        x = layers.Activation("relu", name=f"relu_{i}b")(x)

        # Pool asimétrico: más agresivo en el eje temporal
        x = layers.MaxPooling2D((2, 2), name=f"pool_{i}")(x)
        x = layers.Dropout(0.25, name=f"drop_{i}")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(512, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs, outputs, name="MusicCNN")
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def song_level_vote(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    song_keys: list[str],
) -> tuple[float, np.ndarray, np.ndarray]:
    """Accuracy por canción: mayoría de votos entre ventanas."""
    groups: dict[str, list[int]] = {}
    for idx, key in enumerate(song_keys):
        groups.setdefault(key, []).append(idx)

    true_songs: list[int] = []
    pred_songs: list[int] = []
    for key in sorted(groups):
        idxs = groups[key]
        votes = y_pred[idxs]
        counts = np.bincount(votes, minlength=int(max(votes) + 1))
        pred_songs.append(int(np.argmax(counts)))
        true_songs.append(int(y_true[idxs[0]]))

    true_arr = np.array(true_songs)
    pred_arr = np.array(pred_songs)
    acc = float(np.mean(true_arr == pred_arr))
    return acc, true_arr, pred_arr


def make_callbacks(checkpoint_dir: Path, patience: int = 12) -> list[keras.callbacks.Callback]:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            str(checkpoint_dir / "mejor_val_accuracy.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            str(checkpoint_dir / "mejor_val_loss.keras"),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
    ]
