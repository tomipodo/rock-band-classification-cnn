#!/usr/bin/env bash
# Muestra progreso de validacion y descarga.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MANIFEST="$ROOT/data/manifest"

echo "=== VALIDACION ==="
if [[ -f "$MANIFEST/progreso_validacion.json" ]]; then
  cat "$MANIFEST/progreso_validacion.json"
else
  echo "(validacion legacy eliminada; ver progreso_busqueda_urls.json)"
fi

echo
echo "=== DESCARGA MP3 ==="
if [[ -f "$MANIFEST/progreso_descarga.json" ]]; then
  cat "$MANIFEST/progreso_descarga.json"
else
  echo "Sin progreso_descarga.json todavia"
fi

echo
echo "=== BUSQUEDA URLS ==="
if [[ -f "$MANIFEST/progreso_busqueda_urls.json" ]]; then
  cat "$MANIFEST/progreso_busqueda_urls.json"
else
  echo "Sin progreso_busqueda_urls.json todavia"
fi

echo
echo "=== RESUMEN RAPIDO ==="
echo -n "MP3 en data/raw: "
find "$ROOT/data/raw" -name "*.mp3" 2>/dev/null | wc -l | tr -d ' '
echo -n "URLs en canciones.csv: "
python3 - <<'PY'
import csv
from pathlib import Path
rows=list(csv.DictReader(Path("/Users/tomi/Documents/UTN/IA/TP2/data/manifest/canciones.csv").open()))
print(sum(1 for r in rows if r.get("youtube_url","").strip()), f"/ {len(rows)}")
PY

echo
echo "=== PROCESOS ==="
ps aux | grep -E "validar_urls_revision|descargar_mp3|buscar_y_validar_urls" | grep -v grep || echo "(ninguno corriendo)"
