# Historia del proyecto — Clasificador de bandas por espectrogramas

Documento narrativo de todo lo que se hizo en el TP2, en orden cronológico, con punteros a los archivos relevantes.

---

## 0. Objetivo del TP

Construir una **Red Neuronal Convolucional (CNN)** que, dado un fragmento de audio, identifique a cuál de **10 bandas de rock** pertenece la canción.

**Bandas:** Beatles, Black Sabbath, Pink Floyd, Queen, Rolling Stones, Siouxsie and the Banshees, The Clash, The Police, The Smiths, The Who.

**Approach:** convertir cada fragmento de audio en un **mel-espectrograma** (imagen 2D donde el eje Y es frecuencia y el X es tiempo) y entrenar una CNN sobre esas "imágenes".

---

## 1. Catálogo de canciones — el manifest

Antes de bajar audio había que decidir **qué canciones** se iban a usar.

### Archivos clave

- `data/manifest/tracks_catalog.json` — catálogo de tracks oficiales por banda y álbum.
- `data/manifest/tracks_supplement.json` — B-sides, EPs y rarezas para llegar al cupo.
- `data/scripts/generar_manifest.py` — script que combina los dos JSON anteriores y arma `canciones.csv`.
- `data/manifest/canciones.csv` — **786 filas**, la lista final de canciones del dataset.

### Decisiones

- Objetivo original: **80 canciones × 10 bandas = 800**.
- The Police y The Smiths no llegaban a 80 títulos únicos sin repetir. Se decidió **usar todo lo disponible** (~73 por banda) y aceptar dataset desbalanceado.
- Se eliminaron duplicados conocidos:
  - Police: 13 *out-takes* + dub de *Walking on the Moon*.
  - Smiths: 14 *Peel Sessions*.
- Se corrigieron títulos inventados (ej. Siouxsie: *The Sweetest Perfection* → *The Sweetest Chill*).
- Se rehicieron los tracklists de varios álbumes de Siouxsie (*Join Hands*, *Kaleidoscope*, *Juju*, *Hyæna*, *Tinderbox*, etc.).

### Resultado

786 canciones reales, sin duplicados, con metadata limpia.

---

## 2. Búsqueda de URLs en YouTube

Para cada canción del manifest había que encontrar el **mejor video** en YouTube (oficial, sin lyrics videos basura, sin live versions cuando había estudio).

### Archivos clave

- `data/scripts/buscar_y_validar_urls.py` — busca URLs candidatas con `yt-dlp`, filtra por duración / título / canal, y devuelve la mejor.
- `data/manifest/logs/busqueda_urls.log` — logs de cada búsqueda.
- `data/manifest/cookies.txt` — cookies de YouTube (necesarias para evitar rate limiting).
- `data/manifest/canciones_urls_revision.csv` — canciones con URLs dudosas para revisión manual (quedó vacío al final).

### Problemas que aparecieron

| Problema | Solución |
|---|---|
| YouTube rate-limit con muchos workers | Bajar workers a 14, usar cookies frescas |
| URLs no persistían si se interrumpía la búsqueda | Bug: el CSV solo se guardaba cada 10 URLs → fix: guardar tras **cada URL aceptada** (en `buscar_y_validar_urls.py` y también `generar_manifest.py`) |
| Algunos títulos no encontraban match | Búsqueda profunda (`--profundo`) con queries alternativas |

### Resultado

**786/786 URLs** encontradas y validadas.

---

## 3. Descarga de MP3s

### Archivos clave

- `data/scripts/descargar_mp3.py` — descarga concurrente con `yt-dlp`, convierte a MP3.
- `data/manifest/logs/descarga.log` — logs de cada descarga.
- `data/manifest/errores_descarga.csv` — canciones que fallaron.
- `data/raw/{banda}/{id:03d}_{slug}.mp3` — los MP3 finales, organizados por banda.

### Resultado

- **786/786 MP3** en disco.
- 153 descargas OK explícitas, 2 marcadas como error en el log pero con el archivo presente igualmente (*Someone to Talk To*, *Work Is a Four-Letter Word*).
- Se ejecutó un script de limpieza que borró **127 MP3 huérfanos** (canciones que estaban en `raw/` pero ya no en el manifest tras correcciones).

---

## 4. Splits train / test / validate

Una vez que estaban los 786 MP3, se asignó cada canción a un split.

### Archivos clave

- `data/scripts/generar_splits.py` — asigna 70/15/15 **por canción** dentro de cada banda.
- `data/splits/splits.csv` — la asignación final.
- `data/splits/resumen_splits.json` — totales y por banda.

### Decisión importante

**Split por canción, NO por fragmento.**

Esto significa que **todos los fragmentos de una misma canción** caen al mismo split. Si una canción está en train, ninguna de sus ventanas aparece en test.

> En corridas tempranas del TP, el split estaba mal hecho a nivel fragmento, lo que inflaba artificialmente las métricas porque el modelo veía pedazos de la misma canción en train y test. Al corregir esto, las métricas bajaron pero pasaron a ser **honestas**.

### Resultado (786 canciones)

| Split | Canciones |
|---|---:|
| train | 550 |
| validate | 118 |
| test | 118 |

Por banda hay 56/12/12 (las "grandes") y 51/11/11 (Police, Smiths).

---

## 5. Generación de espectrogramas

Convertir cada MP3 en N "imágenes" 2D para alimentar la CNN.

### Archivos clave

- `data/scripts/generar_espectrogramas.py` — extrae ventanas de 30s de cada MP3, calcula mel-espectrograma con `librosa`, guarda como `.npy`.
- `data/spectrograms/{split}/{banda}/{id:03d}_{slug}_w{idx}.npy` — los espectrogramas finales.
- `data/splits/resumen_espectrogramas.json` — conteos.

### Parámetros (compatibles con la CNN)

| Parámetro | Valor |
|---|---|
| Sample rate | 22050 Hz |
| Duración ventana | 30.0 s |
| Hop length | 512 |
| n_mels | 128 |
| n_fft | 2048 |
| FMIN / FMAX | 20 Hz / 11025 Hz |
| Forma del array | **(128, 1292)** en dB, rango [-80, 0] |

### Evolución del número de ventanas

| Versión | Ventanas/canción | Total .npy | Train | Validate | Test |
|---|---:|---:|---:|---:|---:|
| Primera (3 ventanas) | 3 | 2358 | 1650 | 354 | 354 |
| **Actual (8 ventanas)** | **8** | **6288** | **4400** | **944** | **944** |

Más ventanas = más muestras para entrenar (cada canción aporta múltiples ejemplos) sin mezclar canciones entre splits.

---

## 6. Primer entrenamiento — la corrida que dio mal (~20%)

Se usó el notebook `notebooks/ConvNet-procesar-imagenes-mejor-corrida.ipynb` con una arquitectura genérica.

### Problemas detectados

1. **Bug bloqueante:** `imagPath_validate` se usaba pero **no estaba definido** en la celda de paths.
2. **Rutas incorrectas:** apuntaba a `/data/espectrogramas/` (en español) cuando la carpeta era `data/spectrograms/`.
3. **Pocos datos:** 1650 ventanas de train (corrida anterior tenía 6232 con un split malo que infló todo).
4. **Arquitectura sub-óptima:** sin BatchNorm en conv, sin data augmentation, LR muy bajo (0.0001).
5. **Outputs viejos confundían:** el notebook mostraba métricas embebidas de una corrida anterior.

### Resultado

**Val accuracy ≈ 20%** después de 60 épocas. Apenas 2× el azar (10%). Inservible.

---

## 7. Plan de mejora y rediseño

Se atacaron los problemas en este orden:

### a) Regenerar espectrogramas con 8 ventanas en lugar de 3

→ Train pasa de 1650 a **4400** ejemplos.

### b) Diseñar una CNN específica para espectrogramas

Se creó un módulo Python aparte del notebook con la arquitectura nueva.

- `data/scripts/music_cnn.py` — **modelo nuevo `MusicCNN` + utilidades**:
  - Bloques **conv doble + BatchNorm + ReLU + MaxPool + Dropout** (32 → 64 → 128 → 256 filtros).
  - Capa **`SpecAugment`** custom: durante entrenamiento aplica máscaras aleatorias en frecuencia y tiempo (técnica estándar para audio).
  - **GlobalAveragePooling** + Dense(512) + Dense(256) + Dense(10).
  - **Redimensiona** el espectrograma de 128×1292 a **128×256** al cargar → entrena 5× más rápido y generaliza mejor.
  - **Label smoothing** 0.05 en la loss para regularizar.
  - **L2** weight decay en todas las Dense/Conv.
  - **`song_level_vote()`**: función que combina las predicciones de las 8 ventanas de una misma canción y vota la clase mayoritaria.

Total parámetros: **~1.44 M**, modelo de 5.5 MB.

### c) Script de entrenamiento desde CLI

- `data/scripts/entrenar_convnet.py` — script principal:
  - Carga los tres splits con `load_split_arrays()`.
  - Construye el modelo con `build_music_cnn()`.
  - EarlyStopping (paciencia 12), ReduceLROnPlateau (factor 0.5, paciencia 4), checkpoints por val_acc y val_loss.
  - Guarda **modelo final + historial CSV + resumen JSON + reportes por clase** en `resultados/run_YYYYMMDD_HHMMSS/`.
  - Evalúa con **dos métricas**: por ventana y **por canción** (voto mayoritario).

### d) Reparación parcial del notebook

`notebooks/ConvNet-procesar-imagenes-mejor-corrida.ipynb`:
- Celda 1: `semilla_entrenamiento = 42` (reproducibilidad).
- Celda 4: `path = '..'` y rutas correctas a `data/spectrograms/...`, `imagPath_validate` definido.
- Celda 5: redimensiona a `imagen_ancho_modelo = 256`.

El notebook quedó funcional pero el camino principal ahora es el script CLI.

---

## 8. Corrida principal — pasamos de 20% a 64%

```bash
./venv/bin/python data/scripts/entrenar_convnet.py --epochs 80 --batch-size 32 --lr 0.001 --seed 42
```

### Lo que pasó

- 49 épocas (cortó por Early Stopping; mejor val en epoch 37).
- **Tiempo total:** ~1h 36min en CPU.
- Curva sana: train subió 19% → 85%, val subió 14% → 60%.

### Bug menor al final

El script falló en la última línea al guardar `resumen.json` por un `PosixPath` no serializable. **El modelo se guardó bien**; solo faltaba el resumen.

### Fix aplicado

- `data/scripts/entrenar_convnet.py`: convierte Paths a string antes de serializar.
- `data/scripts/evaluar_corrida.py` — **nuevo script** para regenerar reportes desde un modelo guardado.

```bash
./venv/bin/python data/scripts/evaluar_corrida.py --run-dir resultados/run_20260518_215103
```

### Resultados finales

| Split | Por ventana | **Por canción** |
|---|---:|---:|
| Train | 89.0% | 96.2% |
| Validate | 60.4% | **66.9%** |
| Test | 55.1% | **64.4%** |

**Carpeta de la corrida:** `resultados/run_20260518_215103/`

Contiene:
- `modelo_music_cnn.keras` — modelo final (pesos del epoch 37)
- `historial_entrenamiento.csv` — pérdida y accuracy por época
- `clases.json` — lista de las 10 bandas en el mismo orden que la salida softmax
- `resumen.json` — métricas de las tres splits
- `test_song_classification_report.csv` — precision/recall/F1 por banda en test (por canción)
- `validate_song_classification_report.csv` — ídem en validate
- `train_song_classification_report.csv` — ídem en train
- Y las versiones **por ventana** (`*_window_classification_report.csv`)

**Checkpoints intermedios:** `checkpoints/run_20260518_215103/mejor_val_accuracy.keras` y `mejor_val_loss.keras`.

---

## 9. Análisis de errores

### Por banda en test (por canción)

| Banda | Recall | Comentario |
|---|---:|---|
| black_sabbath | **92%** | El metal pesado se reconoce solo |
| the_smiths | **91%** | Sonido muy característico |
| the_police | **73%** | Bien |
| pink_floyd | 67% | OK |
| rolling_stones | 67% | OK |
| beatles | 58% | Se confunde con The Who |
| the_clash | 58% | Se confunde con The Who |
| the_who | 58% | El "imán" — recibe predicciones de varios |
| queen | **42%** | Difícil |
| siouxsie | **42%** | Se confunde fuerte con The Who |

### Matriz de confusión (test, por canción)

```
        beat blac pink quee roll siou clas poli smit who
beatles   7    0    0    1    2    0    0    0    0    2
sabbath   0   11    0    1    0    0    0    0    0    0
floyd     1    0    8    1    1    0    0    0    0    1
queen     2    0    0    5    1    0    0    0    0    4
stones    2    0    1    0    8    0    1    0    0    0
siouxsie  0    0    0    1    0    5    0    0    0    6  ← !!
clash     0    0    0    0    1    0    7    0    0    4
police    0    0    1    0    0    0    0    8    1    1
smiths    0    0    0    0    0    0    1    0   10    0
the_who   1    1    0    1    2    0    0    0    0    7
```

**Hallazgo principal:** **The Who actúa como imán** y atrae predicciones de Siouxsie (6), Queen (4), Clash (4), Beatles (2), Stones (2). Es la banda más difícil de separar del resto en este dataset.

---

## 10. Mejora extra — Soft voting + TTA (+2.5% sin reentrenar)

### Idea

- **Soft voting:** en vez de votar la clase mayoritaria entre las 8 ventanas, promediar los **vectores de probabilidades** y elegir el argmax.
- **TTA (Test-Time Augmentation):** generar **ventanas extra** desde el MP3 original con offsets aleatorios y sumarlas al promedio.

### Archivo

- `data/scripts/evaluar_tta.py` — **nuevo script** que carga el modelo entrenado y evalúa con las tres estrategias.

```bash
./venv/bin/python data/scripts/evaluar_tta.py --run-dir resultados/run_20260518_215103 --tta-windows 8
```

### Resultados en test (118 canciones)

| Estrategia | Test (canción) | Δ |
|---|---:|---:|
| Voto duro (8 ventanas) — baseline | 64.41% | — |
| Soft voting (8 ventanas) | 63.56% | −0.85 |
| **Soft voting + TTA (16 ventanas)** | **66.95%** | **+2.54** |

Pasamos de **64% → 67%** sin tocar el modelo entrenado.

### Archivos generados

- `resultados/run_20260518_215103/resumen_tta.json`
- `resultados/run_20260518_215103/test_tta_classification_report.csv`

---

## 11. Recorrido total — del 0% al 67%

| Etapa | Test (canción) | Cómo |
|---|---:|---|
| Corrida vieja (split por fragmento) | ~46% (artificial) | Split malo, métricas infladas |
| Corrida con split honesto + arquitectura genérica + 3 ventanas | **~20%** | Tarea real, modelo flojo |
| Corrida con 8 ventanas + arquitectura genérica | (no se midió) | — |
| **MusicCNN + 8 ventanas + SpecAugment** | **64.4%** | Salto principal |
| **+ Soft voting + TTA** | **66.9%** | Sin reentrenar |

---

## 12. Estructura final del repo

```
TP2/
├── data/
│   ├── manifest/
│   │   ├── canciones.csv                ← 786 canciones con URL
│   │   ├── tracks_catalog.json
│   │   ├── tracks_supplement.json
│   │   ├── cookies.txt
│   │   ├── errores_descarga.csv
│   │   └── logs/
│   ├── raw/{banda}/*.mp3                ← 786 MP3
│   ├── splits/
│   │   ├── splits.csv                   ← asignación train/test/validate
│   │   ├── resumen_splits.json
│   │   └── resumen_espectrogramas.json
│   ├── spectrograms/{split}/{banda}/*.npy  ← 6288 .npy
│   └── scripts/
│       ├── generar_manifest.py
│       ├── buscar_y_validar_urls.py
│       ├── descargar_mp3.py
│       ├── generar_splits.py
│       ├── generar_espectrogramas.py
│       ├── music_cnn.py                 ← arquitectura + utilidades
│       ├── entrenar_convnet.py          ← script principal de training
│       ├── evaluar_corrida.py           ← regenera reportes desde modelo guardado
│       └── evaluar_tta.py               ← soft voting + TTA
├── notebooks/
│   └── ConvNet-procesar-imagenes-mejor-corrida.ipynb
├── checkpoints/run_20260518_215103/
│   ├── mejor_val_accuracy.keras
│   └── mejor_val_loss.keras
├── resultados/run_20260518_215103/
│   ├── modelo_music_cnn.keras           ← MODELO FINAL
│   ├── clases.json
│   ├── historial_entrenamiento.csv
│   ├── resumen.json
│   ├── resumen_tta.json
│   ├── test_song_classification_report.csv
│   ├── test_tta_classification_report.csv
│   └── ... (todos los reportes por split)
└── docs/
    ├── RECOMENDACIONES_MEJORA.md        ← análisis previo del problema
    └── HISTORIA_DEL_PROYECTO.md         ← este archivo
```

---

## 13. Cómo reproducir todo desde cero

```bash
cd /Users/tomi/Documents/UTN/IA/TP2

# 1. Catálogo + URLs (asume cookies.txt válido)
./venv/bin/python data/scripts/generar_manifest.py
./venv/bin/python data/scripts/buscar_y_validar_urls.py \
  --profundo --apply --workers 14 --cookies data/manifest/cookies.txt

# 2. Descarga
./venv/bin/python data/scripts/descargar_mp3.py \
  --cookies data/manifest/cookies.txt --workers 14 --sleep-interval 1

# 3. Splits
./venv/bin/python data/scripts/generar_splits.py

# 4. Espectrogramas (8 ventanas por canción)
./venv/bin/python data/scripts/generar_espectrogramas.py --windows 8 --workers 8 --clean

# 5. Entrenamiento (~1h 30min en CPU)
./venv/bin/python data/scripts/entrenar_convnet.py --epochs 80 --batch-size 32 --lr 0.001 --seed 42

# 6. Evaluación con soft voting + TTA
./venv/bin/python data/scripts/evaluar_tta.py \
  --run-dir resultados/run_<TIMESTAMP> --tta-windows 8
```

---

## 14. Caminos posibles a futuro (no implementados)

Ordenados por impacto esperado:

1. **Transfer learning** (ResNet/EfficientNet preentrenada): +5 a +12% potenciales.
2. **Más ventanas TTA en inferencia** (16 o 24 extra): +1 a +2% adicionales.
3. **Class weights** en entrenamiento para Queen / Siouxsie / The Who: +1 a +3%.
4. **Ensemble de modelos** (varios seeds): +2 a +5%.
5. **Sacar bandas problemáticas:** sacar The Who solo ya subiría a ~70%; sacar 3 (pink_floyd, queen, the_who) llega a ~80%.

Techo realista del problema con 10 bandas de rock: **~80%** por canción en test.

---

## 15. Conclusión

Lo que más movió la aguja:

1. **Split honesto** (por canción) → métricas reales en vez de infladas.
2. **Más datos por canción** (8 ventanas en vez de 3) → 4400 ejemplos de train.
3. **Arquitectura específica para audio** (MusicCNN con SpecAugment + BatchNorm).
4. **Voto por canción** en vez de por ventana al evaluar.
5. **Soft voting + TTA** como cereza final, sin reentrenar.

El modelo final clasifica correctamente **~67% de canciones nuevas entre 10 bandas**, con una matriz de confusión coherente con la realidad musical (las bandas más difíciles son las que comparten más estética rock británica de los 60-80).
