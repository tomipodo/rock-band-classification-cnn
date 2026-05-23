"""Modelo CNN con transfer learning desde backbones preentrenados en ImageNet.

Reusa `SpecAugment`, `load_split_arrays` y `song_level_vote` de `music_cnn.py`.
Cada espectrograma (128, 256, 1) se adapta a la entrada del backbone:
- se mantiene resolución 128x256 (sin resize)
- se replica el único canal mel a 3 canales (R=G=B)
- se aplica el preprocesado típico de cada backbone (escalado [0, 255] o
  normalización ImageNet, según el caso)
"""

from __future__ import annotations

import os
from pathlib import Path

# macOS + Python.org installer suele fallar al descargar pesos preentrenados
# por certificados SSL no encontrados. certifi expone el bundle de Mozilla.
try:
    import certifi

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
except ImportError:
    pass

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from music_cnn import (
    MODEL_HEIGHT,
    MODEL_WIDTH,
    SPEC_DIR,
    SpecAugment,
    load_split_arrays,
    make_callbacks,
    song_level_vote,
)

# Para cada backbone:
#   cls: clase de keras.applications
#   rescale_scale, rescale_offset: parámetros de layers.Rescaling para llevar
#       el espectrograma normalizado en [0, 1] al rango esperado por el backbone.
#       EfficientNet (espera [0, 255], la normalización está adentro)
#         -> scale=255.0, offset=0.0
#       MobileNetV2 (espera [-1, 1])
#         -> scale=2.0, offset=-1.0
SUPPORTED_BACKBONES = {
    "efficientnet_b0": {
        "cls": "EfficientNetB0",
        "rescale_scale": 255.0,
        "rescale_offset": 0.0,
    },
    "mobilenet_v2": {
        "cls": "MobileNetV2",
        "rescale_scale": 2.0,
        "rescale_offset": -1.0,
    },
}


def _get_backbone(name: str, input_shape: tuple[int, int, int]):
    """Devuelve (capa_backbone, scale, offset) para el backbone elegido.

    Los pesos se descargan automáticamente de Keras la primera vez (~20 MB).
    """
    if name not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Backbone no soportado: {name}. Disponibles: {list(SUPPORTED_BACKBONES)}"
        )

    spec = SUPPORTED_BACKBONES[name]
    cls = getattr(keras.applications, spec["cls"])

    backbone = cls(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        pooling=None,
    )
    return backbone, spec["rescale_scale"], spec["rescale_offset"]


def build_transfer_model(
    num_classes: int,
    backbone_name: str = "efficientnet_b0",
    input_shape: tuple[int, int, int] = (MODEL_HEIGHT, MODEL_WIDTH, 1),
    learning_rate: float = 1e-3,
    label_smoothing: float = 0.05,
    dropout: float = 0.4,
    freeze_backbone: bool = True,
) -> tuple[keras.Model, keras.Model]:
    """Construye el modelo de transfer learning.

    Devuelve (model, backbone_layer) — exponer el backbone permite descongelar
    capas selectivamente en la fase de fine-tuning.
    """
    h, w, _ = input_shape
    backbone_input_shape = (h, w, 3)

    backbone, rescale_scale, rescale_offset = _get_backbone(backbone_name, backbone_input_shape)
    backbone.trainable = not freeze_backbone

    inputs = keras.Input(shape=input_shape, name="input")

    # Augmentation: solo activa en training
    x = SpecAugment(name="spec_augment")(inputs)

    # 1 canal -> 3 canales (R = G = B = mel normalizado en [0,1])
    x = layers.Concatenate(axis=-1, name="to_rgb")([x, x, x])

    # Lleva [0,1] al rango esperado por el backbone (capa serializable).
    x = layers.Rescaling(scale=rescale_scale, offset=rescale_offset,
                         name="preprocess")(x)

    x = backbone(x, training=False)  # BN en eval mode mientras está congelado

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="head_dropout_1")(x)
    x = layers.Dense(256, activation="relu", name="head_dense_1",
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(dropout, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs, outputs, name=f"Transfer_{backbone_name}")
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )
    return model, backbone


def unfreeze_top(backbone: keras.Model, n_layers: int = 30) -> int:
    """Descongela las últimas `n_layers` del backbone para fine-tuning.

    Devuelve la cantidad realmente descongelada.
    """
    backbone.trainable = True
    if n_layers <= 0 or n_layers >= len(backbone.layers):
        unfrozen = len(backbone.layers)
    else:
        for layer in backbone.layers[:-n_layers]:
            layer.trainable = False
        unfrozen = n_layers

    # BN siempre en inference: dejar BN congeladas mejora estabilidad con datasets chicos
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    return unfrozen


__all__ = [
    "SUPPORTED_BACKBONES",
    "build_transfer_model",
    "unfreeze_top",
    "load_split_arrays",
    "make_callbacks",
    "song_level_vote",
    "SpecAugment",
    "SPEC_DIR",
    "MODEL_HEIGHT",
    "MODEL_WIDTH",
]
