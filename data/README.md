# Dataset v2

Todo lo relacionado a armar el dataset vive acá. Para el pipeline completo (entrenamiento, gráficos, inferencia) ver el [README principal](../README.md).

## Estructura

```text
data/
  manifest/                    # Catálogo y CSV para descargar
  raw/                         # MP3 descargados (1 archivo por canción) — no en Git
  splits/                      # Asignación train/validate/test por canción
  spectrograms_8w_t7020/       # Espectrogramas 8 ventanas — no en Git
  spectrograms_12w_t7020/      # Espectrogramas 12 ventanas — no en Git
  scripts/                     # Pipeline completo
```

## Split actual (t7020)

**70/10/20 por canción** dentro de cada banda (786 canciones: 550 / 78 / 158):

```bash
./venv/bin/python data/scripts/generar_splits.py --train 0.70 --val 0.10 --test 0.20 --seed 42
```

O vía el script maestro: `./data/scripts/correr_tp_t7020.sh splits`

## Descargar MP3

Con URLs en `manifest/canciones.csv`:

```bash
./venv/bin/python data/scripts/descargar_mp3.py
```

Los audios van a `raw/{banda}/{track_id}_{titulo}.mp3`. Requiere `ffmpeg`.

## Espectrogramas

Mel-espectrogramas de ventanas de 30 s (128 bins, SR 22050):

```bash
# Pipeline t7020 (8w + 12w)
./data/scripts/correr_tp_t7020.sh specs

# Manual
./venv/bin/python data/scripts/generar_espectrogramas.py \
  --windows 12 --out-dir data/spectrograms_12w_t7020 --workers 8 --seed 42 --clean
```

## Entrenamiento

Usar los scripts en `data/scripts/` (no el notebook legacy):

```bash
./data/scripts/correr_tp_t7020.sh train   # 3 entrenamientos
./data/scripts/correr_tp_t7020.sh post    # gráficos + TTA
```

Ver [README principal](../README.md) para comandos individuales.

## Archivos del manifest

| Archivo | Descripción |
|---|---|
| `tracks_catalog.json` | Álbumes y canciones base por banda |
| `tracks_supplement.json` | Canciones extra (B-sides, out-takes, sesiones BBC) |
| `canciones.csv` | CSV final (786 canciones con URLs) |
| `resumen_catalogo.json` | Resumen generado automáticamente |

**No commitear:** `cookies.txt`, `*.cookies`, logs de descarga.

## Bandas incluidas

beatles, black_sabbath, pink_floyd, queen, rolling_stones, siouxsie_and_the_banshees, the_clash, the_police, the_smiths, the_who
