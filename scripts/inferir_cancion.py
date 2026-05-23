#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"], "fontconfig").mkdir(parents=True, exist_ok=True)

import cv2
import numpy as np
import tensorflow as tf


AUDIO_SR = 44100
AUDIO_N_FFT = 2048
AUDIO_HOP_LENGTH = 512
AUDIO_DEFAULT_DURATION = 30.0


def cargar_config(run_dir):
    with open(run_dir / "parametros.json", "r") as f:
        params = json.load(f)
    with open(run_dir / "clases.json", "r") as f:
        clases = json.load(f)
    return params, clases


def normalizar_espectrograma(spec_db, image_shape):
    alto, ancho, canales = image_shape
    spec_db = spec_db.astype("float32")
    if spec_db.shape[0] != alto or spec_db.shape[1] != ancho:
        spec_db = cv2.resize(spec_db, (ancho, alto))
    spec = np.clip((spec_db + 80.0) / 80.0, 0.0, 1.0)
    if spec.ndim == 2:
        spec = np.expand_dims(spec, axis=-1)
    if canales == 3 and spec.shape[-1] == 1:
        spec = cv2.cvtColor(spec, cv2.COLOR_GRAY2RGB)
    return spec


def cargar_npy(path, image_shape):
    return [normalizar_espectrograma(np.load(path), image_shape)]


def cargar_audio(path, image_shape, offset, duration):
    try:
        import librosa
    except ImportError as exc:
        raise SystemExit(
            "Para usar audio (.mp3/.wav/.flac/.m4a) instalá librosa:\n"
            "  ./venv/bin/pip install librosa soundfile\n"
            "Si ya tenés el espectrograma .npy, no hace falta instalar nada."
        ) from exc

    n_mels = image_shape[0]
    y, _ = librosa.load(path, sr=AUDIO_SR, mono=True)
    segment_samples = int(duration * AUDIO_SR)
    start = int(offset * AUDIO_SR)
    y = y[start:]

    if len(y) == 0:
        raise SystemExit("El offset queda fuera del audio.")

    segmentos = []
    for pos in range(0, len(y), segment_samples):
        seg = y[pos : pos + segment_samples]
        if len(seg) < segment_samples:
            seg = np.pad(seg, (0, segment_samples - len(seg)))

        mel = librosa.feature.melspectrogram(
            y=seg,
            sr=AUDIO_SR,
            n_mels=n_mels,
            n_fft=AUDIO_N_FFT,
            hop_length=AUDIO_HOP_LENGTH,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        segmentos.append(normalizar_espectrograma(mel_db, image_shape))

    return segmentos


def predecir(modelo, ejemplos):
    x = np.asarray(ejemplos, dtype="float32")
    return modelo.predict(x, verbose=0)


def imprimir_resultado(clases, probs, top):
    promedio = probs.mean(axis=0)
    orden = np.argsort(promedio)[::-1]

    print("\nPredicción promedio de la canción")
    for idx in orden[:top]:
        print(f"{clases[idx]:30s} {promedio[idx] * 100:6.2f}%")

    if len(probs) > 1:
        print("\nPredicción por segmento")
        for i, pred in enumerate(probs, start=1):
            idx = int(np.argmax(pred))
            print(f"segmento {i:02d}: {clases[idx]:30s} {pred[idx] * 100:6.2f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Clasifica una canción nueva usando una corrida ya entrenada."
    )
    parser.add_argument("archivo", type=Path, help="Ruta a .npy, .mp3, .wav, .flac o .m4a")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("resultados/run_20260514_200723"),
        help="Carpeta de la corrida a usar.",
    )
    parser.add_argument("--top", type=int, default=5, help="Cantidad de clases a mostrar.")
    parser.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="Segundos iniciales a saltear si se usa audio.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=AUDIO_DEFAULT_DURATION,
        help="Duración de cada segmento en segundos si se usa audio.",
    )
    args = parser.parse_args()

    params, clases = cargar_config(args.run_dir)
    image_shape = tuple(params["IMAGE_SHAPE"])
    modelo = tf.keras.models.load_model(args.run_dir / "modelo_convnet.keras")

    ext = args.archivo.suffix.lower()
    if ext == ".npy":
        ejemplos = cargar_npy(args.archivo, image_shape)
    elif ext in {".mp3", ".wav", ".flac", ".m4a", ".ogg"}:
        ejemplos = cargar_audio(args.archivo, image_shape, args.offset, args.duration)
    else:
        raise SystemExit(f"Formato no soportado: {ext}")

    probs = predecir(modelo, ejemplos)
    imprimir_resultado(clases, probs, args.top)


if __name__ == "__main__":
    main()
