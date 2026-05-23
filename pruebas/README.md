# Pruebas con canciones nuevas

Carpeta para probar el modelo con audios **que no están** en el dataset de entrenamiento.

## Estructura

```text
pruebas/
  canciones/     ← poné acá los MP3 a probar
  salidas/       ← JSON con resultados (--save)
  README.md
```

## Canción sugerida: Hey Jude (The Beatles)

**No está en el dataset.** El catálogo cubre álbumes de estudio (Rubber Soul → Let It Be, Help!, etc.) pero no singles como Hey Jude, Penny Lane, Strawberry Fields Forever ni el White Album completo.

Otras opciones que tampoco están:
- **Yesterday** (Help! no incluye este tema en el catálogo)
- **Back in the U.S.S.R.** (White Album)
- **Twist and Shout**

## Paso 1 — Descargar el MP3

Desde la raíz del proyecto:

```bash
cd /Users/tomi/Documents/UTN/IA/TP2

./venv/bin/yt-dlp -x --audio-format mp3 --audio-quality 0 \
  -o "pruebas/canciones/hey_jude.%(ext)s" \
  "ytsearch1:The Beatles Hey Jude official audio"
```

(O descargá manualmente y guardá el archivo como `pruebas/canciones/hey_jude.mp3`.)

## Paso 2 — Predecir

```bash
./venv/bin/python data/scripts/predecir_cancion.py \
  --audio pruebas/canciones/hey_jude.mp3 \
  --title "Hey Jude" \
  --expected beatles \
  --windows 12 \
  --save
```

## Paso 3 — Probar otra banda (control negativo)

Por ejemplo, un tema de Queen que no esté en el dataset:

```bash
./venv/bin/yt-dlp -x --audio-format mp3 --audio-quality 0 \
  -o "pruebas/canciones/bohemian_rhapsody.%(ext)s" \
  "ytsearch1:Queen Bohemian Rhapsody official audio"

./venv/bin/python data/scripts/predecir_cancion.py \
  --audio pruebas/canciones/bohemian_rhapsody.mp3 \
  --title "Bohemian Rhapsody" \
  --expected queen \
  --windows 12 \
  --save
```

(Bohemian Rhapsody tampoco está en el catálogo — el dataset tiene otros álbumes de Queen.)

## Parámetros útiles

| Flag | Default | Descripción |
|---|---|---|
| `--audio` | (requerido) | Ruta al MP3/WAV |
| `--run-dir` | `resultados/run_20260520_132518` | Corrida del modelo |
| `--windows` | 12 | Cuántas ventanas de 30 s muestrear |
| `--seed` | 42 | Semilla para offsets aleatorios |
| `--expected` | — | Banda que esperás (solo comparación) |
| `--save` | off | Guarda JSON en `pruebas/salidas/` |

## Notas

- Usa los **mismos parámetros de audio** que el entrenamiento (SR=22050, 30 s, mel 128 bins).
- Canciones muy cortas (< 30 s) repiten la misma ventana.
- Canciones largas (ej. Hey Jude ~7 min) muestrean offsets aleatorios distintos en cada ventana.
- Para el informe: mostrá 1–2 aciertos (Beatles → beatles) y 1 confusión interesante si ocurre.
