# Manifest de canciones

CSV principal: **`canciones.csv`**

800 filas = **80 canciones × 10 bandas**, balanceado por cantidad de canciones (no por fragmentos).

## Columnas

| Columna | Descripción |
|---|---|
| `band` | Identificador de carpeta (ej. `beatles`) |
| `album` | Álbum de referencia |
| `track_id` | Número 1–80 dentro de la banda |
| `title` | Título de la canción |
| `youtube_url` | **Completar manualmente** |
| `search_query` | Query sugerida para buscar en YouTube |
| `notes` | Avisos (out-takes, sesiones BBC, etc.) |

## Cómo completar las URLs

1. Copiá el valor de `search_query`
2. Buscá en YouTube
3. Preferí, en este orden:
   - Canal `- Topic` del artista
   - Uploads oficiales / label
   - "Official Audio"
4. Evitá:
   - En vivo (salvo que la fila lo indique en `notes`)
   - Covers de otros artistas
   - Videos con mucho silencio o intro hablada
5. Pegá la URL en `youtube_url`

## Regenerar el CSV

Si editás `tracks_catalog.json` o `tracks_supplement.json`:

```bash
python data/scripts/generar_manifest.py
```

## Notas sobre algunas bandas

- **the_police**: incluye B-sides y out-takes oficiales para llegar a 80 temas de estudio.
- **the_smiths**: incluye algunas sesiones BBC en estudio (versiones distintas al álbum). Están marcadas en `notes`.
