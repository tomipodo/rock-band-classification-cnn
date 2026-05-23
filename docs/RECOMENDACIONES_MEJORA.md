# Recomendaciones para mejorar el clasificador de bandas

## Diagnostico actual

El modelo original parecia rendir mejor porque el split estaba hecho por fragmentos. Eso permitia que fragmentos de una misma cancion aparecieran en entrenamiento y validacion/test, inflando las metricas.

Con el split corregido por cancion completa, la evaluacion es mas exigente y mas realista: una cancion nueva no comparte fragmentos con el entrenamiento. Por eso los resultados bajaron, pero ahora representan mejor el uso esperado del modelo.

## Recomendaciones prioritarias

### 1. Agregar mas canciones por banda

Es la mejora mas importante. Conviene sumar canciones distintas, no solo mas fragmentos de las mismas canciones.

Objetivos sugeridos:

- Minimo razonable: 30 canciones por banda.
- Mejor: 50 canciones por banda.
- Ideal: 80 o mas canciones por banda.

Las canciones deberian cubrir distintos discos, epocas y estilos de cada banda. Tambien conviene evitar mezclar demasiado material en vivo, remasters raros, covers o fuentes de audio muy distintas si no estan balanceadas en todas las bandas.

### 2. Mantener split por cancion

No volver al split por fragmentos para medir performance final.

Regla:

```text
Todos los fragmentos de una misma cancion deben ir solo a train, validate o test.
```

Esto evita fuga de informacion y mide mejor si el modelo reconoce canciones no vistas.

### 3. Evaluar por cancion, no solo por fragmento

Para inferencia y metricas finales, conviene agrupar los fragmentos de cada cancion:

```text
cancion -> fragmentos -> predicciones -> promedio de probabilidades -> clase final
```

La accuracy por fragmento puede ser ruidosa, porque un fragmento puede ser una intro, un solo, un silencio o una parte poco representativa. La accuracy por cancion deberia ser la metrica principal.

### 4. Probar embeddings preentrenados de audio

Entrenar una CNN desde cero con pocos datos es dificil. Una alternativa fuerte es usar un modelo preentrenado para extraer embeddings de audio y entrenar un clasificador simple encima.

Opciones posibles:

- YAMNet con TensorFlow Hub.
- OpenL3.
- VGGish.
- Essentia / modelos tipo MusiCNN.

Flujo recomendado:

```text
mp3 -> fragmentos de audio -> embeddings preentrenados -> clasificador sklearn
```

Clasificadores simples para probar:

- LogisticRegression.
- SVC.
- RandomForest.
- MLPClassifier pequeno.

Esto suele funcionar mejor que una CNN desde cero cuando el dataset es chico.

### 5. Mantener fragmentos cortos, pero bien evaluados

Usar fragmentos esta bien. No hace falta entrenar con canciones completas.

Probar:

- 15 segundos.
- 20 segundos.
- 30 segundos.

Los fragmentos de 15 o 20 segundos generan mas ejemplos y pueden mejorar el aprendizaje, pero tambien hacen mas ruidosa la prediccion por fragmento. Por eso es importante promediar por cancion.

### 6. Usar data augmentation con cuidado

La augmentation puede ayudar, pero si es muy fuerte puede empeorar.

Augmentations razonables:

- Cambio leve de ganancia.
- Time masking chico.
- Frequency masking chico.
- Time stretch leve.
- Pitch shift pequeno.

Recomendacion: comparar siempre contra una version sin augmentation. Por ejemplo:

```text
A. 30s sin augmentation.
B. 15s sin augmentation.
C. 15s con augmentation leve.
```

## Ajustes recomendados para la CNN actual

Para las corridas actuales:

- Usar `learning_rate = 0.0001`.
- Usar `EarlyStopping` con `monitor="val_accuracy"`.
- Usar `patience=8`.
- Restaurar los mejores pesos.
- Guardar y usar el checkpoint de mejor `val_accuracy`.
- No usar el modelo final si despues de la mejor epoca empeora.

Configuracion sugerida:

```python
EarlyStopping(
    monitor="val_accuracy",
    patience=8,
    mode="max",
    restore_best_weights=True
)
```

Tambien conviene probar:

- Dropout entre `0.2` y `0.4`.
- BatchNormalization despues de convoluciones.
- Menor cantidad de parametros si el modelo memoriza.

## Experimentos recomendados

Orden sugerido:

1. Baseline actual con `train2/test2/validate2` y fragmentos de 30s.
2. Fragmentos de 15s sin augmentation.
3. Fragmentos de 15s con augmentation leve.
4. Misma configuracion con mas canciones por banda.
5. YAMNet embeddings + LogisticRegression.
6. YAMNet embeddings + SVC.
7. Comparar resultados por fragmento y por cancion.

## Que reportar en el informe

Conviene reportar explicitamente dos enfoques:

```text
Split por fragmento:
  Da metricas mas altas, pero puede tener fuga de informacion entre fragmentos de la misma cancion.

Split por cancion:
  Da metricas mas bajas, pero evalua mejor la generalizacion a canciones no vistas.
```

La metrica mas importante deberia ser la del split por cancion, preferentemente evaluada por cancion completa.

## Proximo paso recomendado

El siguiente paso con mejor relacion esfuerzo/beneficio es:

```text
1. Sumar mas canciones por banda.
2. Regenerar el split por cancion.
3. Evaluar por cancion completa.
4. Probar embeddings preentrenados con un clasificador simple.
```

Si se quiere mejorar rapido sin recolectar mas datos, probar primero YAMNet + LogisticRegression/SVC usando los audios existentes.
