#!/usr/bin/env bash
# Pipeline TP2 — split 70/10/20 (test ≥20%), 3 entrenamientos + gráficos + TTA
#
# Uso:
#   ./data/scripts/correr_tp_t7020.sh all      # todo (espectrogramas + train + post)
#   ./data/scripts/correr_tp_t7020.sh specs    # solo espectrogramas
#   ./data/scripts/correr_tp_t7020.sh train    # solo entrenamientos (requiere specs)
#   ./data/scripts/correr_tp_t7020.sh post     # gráficos + TTA (requiere train)
#
# Tiempo estimado total en CPU: ~8–10 h

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

PY="./venv/bin/python"
SCRIPTS="$ROOT/data/scripts"

# --- Split 70/10/20 (158 canciones test = 20.1%) ---
SPEC_8W="$ROOT/data/spectrograms_8w_t7020"
SPEC_12W="$ROOT/data/spectrograms_12w_t7020"

# Tags fijos para el informe
RUN_8W="run_t7020_musiccnn_8w"
RUN_12W="run_t7020_musiccnn_12w"
RUN_TRANSFER="transfer_t7020_mobilenet_v2"

MANIFEST="$ROOT/misc/t7020_manifest.json"

log() { echo ""; echo "==> $*"; echo ""; }

step_splits() {
  log "Paso 0: generar split 70/10/20"
  "$PY" "$SCRIPTS/generar_splits.py" --train 0.70 --val 0.10 --test 0.20 --seed 42
}

step_specs() {
  log "Paso 1a: espectrogramas 8 ventanas → $SPEC_8W"
  "$PY" "$SCRIPTS/generar_espectrogramas.py" \
    --windows 8 --out-dir "$SPEC_8W" --workers 8 --seed 42 --clean

  log "Paso 1b: espectrogramas 12 ventanas → $SPEC_12W"
  "$PY" "$SCRIPTS/generar_espectrogramas.py" \
    --windows 12 --out-dir "$SPEC_12W" --workers 8 --seed 42 --clean
}

check_specs() {
  for dir in "$SPEC_8W" "$SPEC_12W"; do
    if [[ ! -d "$dir/test" ]]; then
      echo "ERROR: faltan espectrogramas en $dir"
      echo "Corré primero: ./data/scripts/correr_tp_t7020.sh specs"
      exit 1
    fi
  done
}

step_train() {
  check_specs

  log "Paso 2/4: MusicCNN 8 ventanas (~2 h)"
  "$PY" "$SCRIPTS/entrenar_convnet.py" \
    --run-tag "$RUN_8W" \
    --spec-dir "$SPEC_8W" \
    --epochs 80 --batch-size 32 --lr 0.001 --seed 42 --patience 12

  log "Paso 3/4: MusicCNN 12 ventanas — modelo final (~2.5 h)"
  "$PY" "$SCRIPTS/entrenar_convnet.py" \
    --run-tag "$RUN_12W" \
    --spec-dir "$SPEC_12W" \
    --epochs 80 --batch-size 32 --lr 0.001 --seed 42 --patience 12

  log "Paso 4/4: Transfer MobileNetV2 12w (~1.5 h)"
  "$PY" "$SCRIPTS/entrenar_transfer.py" \
    --run-tag "$RUN_TRANSFER" \
    --backbone mobilenet_v2 \
    --spec-dir "$SPEC_12W" \
    --phase1-epochs 10 --phase2-epochs 50 \
    --phase1-lr 0.001 --phase2-lr 0.0001 \
    --unfreeze-layers 80 \
    --batch-size 32 --seed 42 --patience 10
}

step_post() {
  for cfg in \
    "$RUN_8W|$SPEC_8W|modelo_music_cnn.keras|1" \
    "$RUN_12W|$SPEC_12W|modelo_music_cnn.keras|1" \
    "$RUN_TRANSFER|$SPEC_12W|modelo_transfer.keras|0"; do
    IFS='|' read -r tag spec model do_tta <<< "$cfg"
    run_dir="$ROOT/resultados/$tag"
    if [[ ! -d "$run_dir" ]]; then
      echo "ERROR: no existe $run_dir — corré train primero"
      exit 1
    fi
    log "Gráficos: $tag"
    "$PY" "$SCRIPTS/graficar_resultados.py" \
      --run-dir "$run_dir" \
      --model "$run_dir/$model" \
      --spec-dir "$spec" \
      --normalize-cm

    if [[ "$do_tta" == "1" ]]; then
      log "TTA: $tag"
      "$PY" "$SCRIPTS/evaluar_tta.py" \
        --run-dir "$run_dir" \
        --model "$run_dir/$model" \
        --spec-dir "$spec" \
        --tta-windows 16
    fi
  done

  log "Manifest del informe"
  cat > "$MANIFEST" <<EOF
{
  "split": "70/10/20 (550 train / 78 validate / 158 test canciones)",
  "spec_8w": "data/spectrograms_8w_t7020",
  "spec_12w": "data/spectrograms_12w_t7020",
  "runs": {
    "entrenamiento_1_baseline_8w": {
      "tag": "$RUN_8W",
      "modelo": "MusicCNN",
      "ventanas": 8,
      "dir": "resultados/$RUN_8W"
    },
    "entrenamiento_2_final_12w": {
      "tag": "$RUN_12W",
      "modelo": "MusicCNN",
      "ventanas": 12,
      "dir": "resultados/$RUN_12W",
      "nota": "Modelo principal del informe"
    },
    "entrenamiento_3_transfer": {
      "tag": "$RUN_TRANSFER",
      "modelo": "MobileNetV2 transfer learning",
      "ventanas": 12,
      "dir": "resultados/$RUN_TRANSFER"
    }
  },
  "graficos_por_corrida": "resultados/<tag>/graficos/",
  "metricas_informe": [
    "historial_entrenamiento.csv → curva loss",
    "train_song_classification_report.csv → precision/recall train",
    "test_song_classification_report.csv → precision/recall test",
    "graficos/confusion_test_cancion.png → matriz de confusión test"
  ]
}
EOF
  echo "Guardado: $MANIFEST"
  echo ""
  echo "Listo. Revisá resultados en:"
  echo "  resultados/$RUN_8W/"
  echo "  resultados/$RUN_12W/   ← modelo final"
  echo "  resultados/$RUN_TRANSFER/"
}

case "${1:-all}" in
  splits) step_splits ;;
  specs)  step_splits; step_specs ;;
  train)  step_train ;;
  post)   step_post ;;
  all)    step_splits; step_specs; step_train; step_post ;;
  *)
    echo "Uso: $0 {all|splits|specs|train|post}"
    exit 1
    ;;
esac
