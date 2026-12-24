# Priorización de Riesgo de Enfermedad Cardíaca — Entrega 1

Proyecto integrador de **Machine Learning (CDIAG1002)** · Grupo **ERROR 404**  
*Entrega 1 (20 % del primer parcial) — 16 de noviembre de 2026*

> **Aviso importante:** Este modelo es una herramienta académica de **priorización**, no realiza diagnósticos médicos ni recomendaciones automáticas de tratamiento.

## Integrantes
* Erick Joel Tomalá Baque
* María de Lourdes Durango Tumbaco
* Lady Noemí Zúñiga Mendoza
* Luis Daniel Flores Feijoo

## 1. Problema y métrica
* **Objetivo:** Clasificación binaria (`target=1`: presencia de enfermedad cardíaca; `target=0`: ausencia) para apoyar al personal médico en identificar pacientes que podrían requerir evaluación cardiológica adicional.
* **Métrica principal:** Exactitud balanceada (`balanced_accuracy`), elegida para equilibrar el desempeño entre ambas clases.
* **Métrica secundaria:** *Recall* de la clase positiva (para vigilar los falsos negativos). Para ilustrar la selección de umbral se usaron costos relativos hipotéticos de **10** por falso negativo y **1** por falso positivo (no clínicos ni monetarios).

## 2. Dataset y validación
* **Fuente:** [Kaggle — Heart Disease Dataset (Comprehensive)](https://www.kaggle.com/datasets/sid321axn/heart-statlog-cleveland-hungary-final)
* **Licencia:** CC0 (dominio público)
* **Fecha de descarga registrada:** 22/10/2026
* **Limpieza:** De **1.190 filas y 12 columnas** originales se eliminaron **272 duplicados** (quedando **918 registros**) y se convirtieron a `NaN` los ceros inválidos en `cholesterol` (172) y `resting bp s` (1).
* **Partición reproducible:** `test_size=0.20`, `random_state=42`, `stratify=y`
  * Validación cruzada (CV): **734 filas** (`0`: 44,69 %, `1`: 55,31 %; 129 faltantes en `cholesterol`).
  * Prueba reservada: **184 filas** (no evaluadas en la Entrega 1; reservadas para la Entrega 2).
* **Esquema de CV:** `StratifiedKFold(5, shuffle=True, random_state=42)`.
* **Preprocesamiento sin fuga de datos (`ColumnTransformer` dentro de `Pipeline`):**
  * 5 continuas (`age`, `resting bp s`, `cholesterol`, `max heart rate`, `oldpeak`): imputación por mediana + `StandardScaler`.
  * 3 binarias (`sex`, `fasting blood sugar`, `exercise angina`): sin transformación (`passthrough`).
  * 3 categóricas (`chest pain type`, `resting ecg`, `ST slope`): `OneHotEncoder(handle_unknown='ignore')`.

## 3. Resultados en validación cruzada (Entrega 1)

| Modelo | Hiperparámetros | Validación (media ± desv.) | Entrenamiento (media) | Brecha (pp) |
|---|---|---:|---:|---:|
| Dummy | `most_frequent` | 0.5000 ± 0.0000 | 0.5000 | 0.00 |
| Logística (Tarea 1) | `C=1; L2 por defecto` | 0.8452 ± 0.0335 | 0.8551 | 0.99 |
| **Logística L2 (Tarea 2)** | `C=1; L2; liblinear` | **0.8464 ± 0.0341** | 0.8564 | 1.00 |
| KNN | `k=21; weights=distance` | 0.8416 ± 0.0447 | 1.0000 | 15.84 |
| Árbol | `max_depth=2; min_samples_leaf=20` | 0.8143 ± 0.0428 | 0.8212 | 0.69 |

* **Modelo líder:** Logística L2 (Tarea 2), que supera a la logística inicial por apenas **+0,12 pp** (menos que su desviación en CV). AUC de apoyo en CV: **0.9183**.
* **Análisis de umbral (exploratorio en CV):** Con costos ilustrativos FN=10 y FP=1, bajar el umbral de `0.50` a `0.1056` reduce el costo de **588 a 231 unidades** (−60,7 %). Al seleccionarse y medirse sobre las mismas predicciones de CV, requiere validación con datos independientes.
* **Próximos pasos:** Probar Random Forest y Gradient Boosting en la Tarea 3 y realizar la evaluación final en el conjunto de prueba reservado (184 filas) en la Entrega 2.

## 4. Estructura del repositorio
* `entrega_1.ipynb`: Notebook principal con limpieza, pipeline, modelos, comparación y figuras del pitch.
* `datos/heart_statlog_cleveland_hungary_final.csv`: Dataset original.
* `figuras/`: Gráficos exportados para el pitch (`pitch_1_objetivo.png`, `pitch_2_camino.png`, etc.).
* `requirements.txt`: Dependencias de Python necesarias para ejecutar el notebook.

## 5. Cómo ejecutarlo

**Opción A — En Google Colab**
1. Sube `entrega_1.ipynb` a Colab o ábrelo desde GitHub.
2. Ejecuta las celdas en orden; si no encuentra la carpeta `datos/`, el notebook te pedirá subir `heart_statlog_cleveland_hungary_final.csv`.

**Opción B — En local**
```bash
pip install -r requirements.txt
jupyter notebook entrega_1.ipynb
```

*Nota: Las figuras y tablas incluidas en este repositorio corresponden únicamente al conjunto de validación cruzada; el conjunto de prueba se mantiene reservado para la Entrega 2.*
