# Reanudación de CA permutation — 30-11-2026

## Estado de partida

La corrida `CA/permutation/seed-0` se interrumpió por falta de memoria durante la época 7. Drive conserva el checkpoint del modelo, el optimizador, el log de épocas y las particiones; no hay `metrics.json` ni estado final. Se reanudará desde ese checkpoint y se preservará el log previo.

El dataset histórico tiene 788 instancias originales de train, 788 permutadas, 100 de validation y 0 de test. La diferencia con 800 train fue aceptada por el profesor. El preflight del notebook compara las particiones de trabajo con el dataset y verifica que los archivos originales y validation sigan idénticos a CA.

## Parámetros de reanudación

- Repositorio runner: `PBO-DA`, commit `e975a387217ab330cff9483cf9cade7d715dbdb0`.
- BackPaS: commit `b5c633579fa73d673f3c4e65e177c89bcddea3d7`.
- Problema/técnica/semilla: `CA/permutation/seed-0`.
- Épocas totales: 65; semilla 0; threads 2.
- Microbatch 1 y acumulación 32 para mitigar el OOM del batch 8; se mantiene el batch efectivo de 32 muestras.
- Runner: `scripts/cloud_run.py`; reanudación automática desde `last_model.pth` y `last_optimizer.pth`.

La configuración, validación y ejecución están en `notebooks/colab_retry_ca_permutation_20261130.ipynb`. No ejecutar si el preflight falla. Tras completar, copiar el bundle final validado desde `runs/CA/permutation/seed-0` a `results/CA/permutation/seed-0` y auditar status, particiones, filas de validation, métricas y checkpoints.

## MIS synthetic-conditioned

No se incluye en este lanzamiento: no hay dataset aumentado listo en Drive y el generador publicado vuelve a extraer las etiquetas modificadas mediante Gurobi directo. La política metodológica vigente pide GuroBack; antes de generar esas etiquetas hay que adaptar/verificar un flujo GuroBack compatible o confirmar expresamente otra elección. No se inició ni se modificó esa receta.

