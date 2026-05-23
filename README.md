# TP2 — Clasificador de bandas con CNN

Proyecto de la materia **Sistemas Inteligentes (UTN)**. Clasifica canciones de **10 bandas de rock** a partir de **mel-espectrogramas** y redes convolucionales.

**Bandas:** The Beatles, Black Sabbath, Pink Floyd, Queen, Rolling Stones, Siouxsie and the Banshees, The Clash, The Police, The Smiths, The Who.

---

## Resultados principales (split 70/10/20 por canción)

| Entrenamiento | Modelo | Test (accuracy por canción) |
|---|---|---:|
| 1 | MusicCNN — 8 ventanas | 57,6% |
| 2 | MusicCNN — 12 ventanas | **78,5%** (modelo final) |
| 3 | Transfer learning MobileNetV2 | 70,3% |

- **786 canciones** en total: 550 train / 78 validate / 158 test (20,1% test).
- Métrica principal: **accuracy por canción** (hard voting entre ventanas de 30 s).
- Gráficos y CSVs en [`resultados/`](resultados/); modelos `.keras` no están en el repo (generarlos con el pipeline).

Narrativa del desarrollo: [`docs/HISTORIA_DEL_PROYECTO.md`](docs/HISTORIA_DEL_PROYECTO.md).

---

## Estructura del repositorio

| Carpeta | Contenido | ¿En GitHub? |
|---|---|---|
| [`data/manifest/`](data/manifest/) | Catálogo de 786 canciones, URLs de YouTube, JSON de álbumes | Sí (sin cookies) |
| [`data/splits/`](data/splits/) | `splits.csv` y resúmenes del split por canción | Sí |
| [`data/scripts/`](data/scripts/) | Pipeline completo (specs, entrenamiento, gráficos, TTA, inferencia) | Sí |
| [`data/raw/`](data/raw/) | MP3 descargados (`{banda}/{id}_{titulo}.mp3`) | **No** |
| [`data/spectrograms_*_t7020/`](data/) | Espectrogramas `.npy` generados (8w y 12w) | **No** |
| [`resultados/`](resultados/) | Métricas, CSVs, gráficos PNG por corrida | Sí (CSV/PNG); **no** `.keras` |
| [`checkpoints/`](checkpoints/) | Checkpoints de entrenamiento | **No** |
| [`pruebas/`](pruebas/) | Inferencia en canciones nuevas (MP3 + JSON de salida) | Solo README y `.gitkeep` |
| [`docs/`](docs/) | Historia del proyecto y recomendaciones | Sí |
| [`notebooks/`](notebooks/) | Notebooks iniciales del TP (histórico) | Sí |
| [`scripts/`](scripts/) | Scripts legacy del dataset v1 | Sí (**obsoleto**) |

---

## Requisitos e instalación

Probado con **Python 3.13**. En otra versión puede requerir ajustar TensorFlow.

```bash
cd TP2
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Reproducir el pipeline

### 1. Descargar audio

Las URLs están en [`data/manifest/canciones.csv`](data/manifest/canciones.csv). Ver [`data/README.md`](data/README.md) para el flujo completo de manifest y descarga.

```bash
./venv/bin/python data/scripts/descargar_mp3.py
```

Los MP3 quedan en `data/raw/{banda}/`.

### 2. Pipeline t7020 (espectrogramas + 3 entrenamientos + gráficos)

Script maestro: [`data/scripts/correr_tp_t7020.sh`](data/scripts/correr_tp_t7020.sh)

```bash
chmod +x data/scripts/correr_tp_t7020.sh

# Todo (~8–10 h en CPU)
./data/scripts/correr_tp_t7020.sh all

# Por fases
./data/scripts/correr_tp_t7020.sh specs    # espectrogramas 8w y 12w
./data/scripts/correr_tp_t7020.sh train    # 3 entrenamientos secuenciales
./data/scripts/correr_tp_t7020.sh post     # gráficos + TTA (MusicCNN)
```

**Entrenamientos incluidos:**

| Tag | Modelo | Spec dir |
|---|---|---|
| `run_t7020_musiccnn_8w` | MusicCNN 8 ventanas | `data/spectrograms_8w_t7020` |
| `run_t7020_musiccnn_12w` | MusicCNN 12 ventanas (final) | `data/spectrograms_12w_t7020` |
| `transfer_t7020_mobilenet_v2` | MobileNetV2 transfer | `data/spectrograms_12w_t7020` |

### 3. Entrenamientos individuales

```bash
# Solo MusicCNN 12w
./venv/bin/python data/scripts/entrenar_convnet.py \
  --run-tag run_t7020_musiccnn_12w \
  --spec-dir data/spectrograms_12w_t7020 \
  --epochs 80 --batch-size 32 --lr 0.001 --seed 42 --patience 12

# Solo transfer MobileNetV2
./venv/bin/python data/scripts/entrenar_transfer.py \
  --run-tag transfer_t7020_mobilenet_v2 \
  --backbone mobilenet_v2 \
  --spec-dir data/spectrograms_12w_t7020 \
  --phase1-epochs 10 --phase2-epochs 50 \
  --phase1-lr 0.001 --phase2-lr 0.0001 \
  --unfreeze-layers 80 \
  --batch-size 32 --seed 42 --patience 10
```

### 4. Inferencia en canción nueva

Ver [`pruebas/README.md`](pruebas/README.md).

```bash
./venv/bin/python data/scripts/predecir_cancion.py \
  --audio pruebas/canciones/mi_cancion.mp3 \
  --run-dir resultados/run_t7020_musiccnn_12w \
  --windows 12 --save
```

---

## Licencia y limitaciones

- El **audio no está incluido** en el repositorio (derechos de autor; fuentes en YouTube).
- Para reproducir el dataset hay que descargar los MP3 desde las URLs del manifest.
- Uso previsto: **trabajo práctico académico**.
- No incluir `data/manifest/cookies.txt` ni credenciales en commits públicos.

---

## Scripts principales (`data/scripts/`)

| Script | Función |
|---|---|
| `generar_splits.py` | Split train/validate/test por canción |
| `generar_espectrogramas.py` | MP3 → mel-espectrogramas `.npy` |
| `entrenar_convnet.py` | Entrena MusicCNN |
| `entrenar_transfer.py` | Transfer learning (MobileNetV2 / EfficientNet) |
| `graficar_resultados.py` | Curvas, matrices de confusión, barras |
| `evaluar_tta.py` | Test-time augmentation (MusicCNN) |
| `predecir_cancion.py` | Clasificar un MP3 externo |
| `correr_tp_t7020.sh` | Orquestador del pipeline completo |
