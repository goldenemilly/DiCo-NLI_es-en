# DiCo-NLI (SemEval-2027 Tarea 2) - español

Proyecto de PLN (UNAM). Resuelve la tarea **DiCo-NLI** (en español) (inferencia textual con direccionalidad
consistente) y compara tres cosas, siempre con el **scorer oficial** de la tarea:

1. Un baseline con rasgos léxicos (P1: ¿cuánto resuelven las heurísticas de solapamiento?).
2. BETO afinado (`dccuchile/bert-base-spanish-wwm-cased`) (P2: ¿mejora un encoder en español?).
3. Consistencia direccional en el entrenamiento y en la inferencia (P3: ¿mejora HardCons sin perder Weighted F1?).

Solo se usan datos en español. Tarea: <https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/>

## Resultados (dev, usado una sola vez como prueba final)

Media de 5 semillas para el encoder (± desviación); el baseline es determinista.

| Sistema | Weighted F1 | SoftCons | HardCons |
|---|---|---|---|
| Baseline LR (rasgos) | 0,638 | 0,845 | 0,657 |
| Baseline LR + simetrización | 0,653 | 0,917 | 0,711 |
| E1: BETO | 0,740 ± 0,008 | 0,818 ± 0,015 | 0,727 ± 0,013 |
| **E2: E1 + simetrización (sistema elegido)** | **0,745 ± 0,011** | 0,908 ± 0,012 | **0,783 ± 0,016** |
| E3: BETO + pérdida de consistencia (λ = 0,5) | 0,744 ± 0,007 | 0,832 ± 0,012 | 0,739 ± 0,014 |
| E4: E3 + simetrización | 0,745 ± 0,011 | 0,905 ± 0,007 | 0,781 ± 0,013 |

- E2 supera al baseline simetrizado en Weighted F1 (+0,093, IC 95 % [0,050; 0,137]) y en HardCons (+0,071 [0,026; 0,118]); en
  SoftCons no hay diferencia (−0,009 [−0,042; 0,024]). Intervalos por bootstrap sobre los 383 pares del dev.
- La pérdida de consistencia (E3, E4) no se distingue de E1/E2 dentro del ruido.
- Casi todo el error restante está en la frontera equivalencia/implicación y en `NEGATIVE_OTHER`; el modelo casi no
  confunde la dirección (2 de 165 errores estables).

Las cifras salen de los archivos de `results/`, no se copiaron a mano (ver abajo cómo regenerarlas).

## Estructura

```
dico-nli-es/
├── dico_nli_baseline.ipynb            # EDA, pruebas del scorer, baseline, selección en validación, evaluación en dev
├── dico_nli_frozen_embeddings.ipynb   # prueba intermedia: embeddings congelados de BETO + regresión logística
├── dico_nli_compare_val.ipynb         # comparación encoder vs baseline en validación (bootstrap por pares)
├── dico_nli_colab.ipynb               # ejecutor en GPU (Google Colab): barrido de lr y lambda, corridas finales
├── requirements.txt
├── src/
│   ├── train_encoder.py               # afinado de BETO (E1/E3); modos --dry-run, --time-steps, normal (val) y --final (dev)
│   ├── resumen_barrido.py             # tabla media ± desviación del barrido de lr y lambda (lee los log.json)
│   ├── analisis_dev.py                # métricas en dev, bootstrap por pares, F1 por clase, acierto con/sin inclusión
│   └── analisis_errores.py            # errores estables de E2 y su clasificación
├── evaluation_functions/              # scorer oficial, copiado sin modificar
├── data/
│   └── splits/val_pair_ids.csv        # partición de validación (los CSV de datos NO están en el repositorio)
└── results/
    ├── (baseline) dev_predictions_baseline.csv, dev_scores_*.csv, val_*.csv, dev_scores_official/
    ├── encoder/<tag>/                 # log.json y probabilidades .npy de cada corrida (sin pesos del modelo)
    ├── compare/                       # tablas de comparación, bootstrap, barrido y errores
    └── frozen/                        # embeddings congelados (no versionados; se regeneran con el notebook)
```

## Datos

Los CSV de la tarea **no se incluyen** en el repositorio. Descárgalos del sitio oficial de la tarea y colócalos en `data/`:

```
data/dico_nli_train_track2_reference.csv
data/dico_nli_dev_track2_reference.csv
```

## Cómo correrlo

Requiere **Python 3.10 o superior** (lo exige el scorer oficial). Lanza todo desde la carpeta `dico-nli-es/`, porque
los notebooks y scripts usan rutas relativas.

```powershell
cd dico-nli-es
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` incluye lo necesario para el baseline y los análisis; para entrenar el encoder hacen falta además
`torch`, `transformers` y `sentencepiece`.

Orden de ejecución:

1. **Baseline.** `jupyter lab` y *Run All* en `dico_nli_baseline.ipynb` (~20 s, solo CPU). Genera `data/splits/val_pair_ids.csv` y los
   resultados del baseline.
2. **Comprobación del encoder.** `python src/train_encoder.py --dry-run` (sin descargar el modelo) y, con GPU, `--time-steps 30`.
3. **Entrenamiento en GPU.** Abre `dico_nli_colab.ipynb` en Colab (monta Drive; el proyecto debe estar en la ruta `PROJECT` del
   notebook). Etapa A y B: barrido de lr y lambda en validación. Etapa C (`RUN_FINAL = True`): corridas finales sobre todo el train limpio,
   5 semillas, evaluadas en el dev.
4. **Resumen del barrido.** `python src/resumen_barrido.py`
5. **Análisis en el dev.** `python src/analisis_dev.py` y luego `python src/analisis_errores.py`.

Entrenar en CPU es posible pero lento (≈ 29 min por entrenamiento de 3 épocas en un i7-7500U con 8 GB, 3,64 s por paso); en la GPU de Colab
son ≈ 1 min (0,13 s por paso).

### Configuración final

| Parámetro | Valor |
|---|---|
| Modelo | `dccuchile/bert-base-spanish-wwm-cased` (afinado completo, cabeza nueva 768→4) |
| Optimización | AdamW, lr 5e-5, decaimiento de pesos 0,01, 10 % de calentamiento, decaimiento lineal |
| Lote / longitud | 16 instancias (pares completos) / 48 subpalabras, relleno dinámico |
| Épocas / recorte de gradiente | 3 / 1,0 |
| Pérdida de consistencia (E3) | ½[KL(p‖q) + KL(q‖p)] entre p(x) y Rev(p(x_rev)), peso λ = 0,5 |
| Semillas | 13, 14, 15, 16, 17 (corridas finales); 13, 14, 15 (barrido) |

## Protocolo

- Los modelos usan solo `text1` y `text2` como entrada. `reverse_pair_id`, el sufijo del `instance_id` y el número de instancias por
  `pair_id` no son rasgos. **La simetrización en la inferencia sí agrupa las dos direcciones de un par usando `pair_id`**; es un uso de la
  estructura del conjunto que debe declararse.
- Se descartan del train los pares completos cuyo texto aparece también en el dev (7 pares, 14 filas): quedan 3 028 filas.
- Del train limpio se aparta una validación (≈ 14 %, agrupada por `pair_id` y estratificada por etiqueta): `train_fit` 2 594 filas, `val` 434.
- Todas las decisiones (lr, λ, sistema final) se tomaron solo con la validación: lr y λ por mayor HardCons sin simetrizar (desempate
  por Weighted F1); sistema final entre E1 y E4 por HardCons; épocas fijas en 3.
- El dev oficial es la prueba final: no interviene en ninguna decisión ni en el entrenamiento. Los modelos finales se entrenan con todo el
  train limpio (`train_fit` + `val`) y se evalúan una sola vez en el dev.
- Las cifras salen de `evaluation_functions/` (los notebooks incluyen pruebas de cordura con predicciones artificiales).

## Reproducibilidad y limitaciones

- Los números del reporte son los registrados en `results/encoder/*/log.json`. Una corrida de GPU nueva no da exactamente las mismas cifras
  con la misma semilla (CPU y GPU, y versiones de librerías, difieren); no se reentrena para «limpiar» resultados.
- `src/analisis_dev.py` y `src/analisis_errores.py` reutilizan las celdas 1, 3, 5, 20 y 22 de `dico_nli_baseline.ipynb` por posición; si se
  reordena ese notebook hay que actualizar los índices.
- La validación es pequeña (434 filas, 183 pares reversibles); los intervalos del dev no incluyen la variación entre semillas.
- El dev se usó como prueba porque la organización permite usar el archivo de referencia así; no se participó en CodaBench.
- No se guardaron pesos de modelos (checkpoints).

## Créditos

Autoría: Fernando Tapia Martínez - Adam Edmundo León Navarrete, Instituto de Investigaciones en Matemáticas Aplicadas y en Sistemas, UNAM. Modelo base: BETO (Cañete et al.). Scorer y datos: organizadores de
SemEval-2027 Tarea 2 (consulta el sitio de la tarea para la licencia y la forma de citar el conjunto de datos).