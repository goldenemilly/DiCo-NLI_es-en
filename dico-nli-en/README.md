# DiCo-NLI (SemEval-2027 Tarea 2) - inglés (Track 1)

Versión en inglés del proyecto de PLN (UNAM) para la tarea **DiCo-NLI** (inferencia textual con direccionalidad consistente), replicando exactamente el protocolo de la versión en español (`dico-nli-es`) con **`bert-base-cased`** en lugar de BETO.

Compara tres cosas, siempre con el **scorer oficial** (`evaluation_functions/`):

1. Un baseline con rasgos léxicos (LR y HGB, con y sin simetrización).
2. `bert-base-cased` afinado (E1 sin simetrizar, E2 con simetrización).
3. Consistencia direccional en entrenamiento (E3 con pérdida KL simétrica de peso `λ`, E4 con simetrización).

Tarea: <https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/>


## Resultados finales en `dev` (inglés, 5 semillas, `lr = 5e-5`)

Media ± desviación estándar de 5 semillas (`13–17`) para `bert-base-cased`; baseline determinista (`C = 3.0`).

| Sistema | Weighted F1 | SoftCons | HardCons |
|---|---|---|---|
| Baseline LR (rasgos) | 0.634 | 0.863 | 0.668 |
| Baseline LR + simetrización | 0.630 | 0.906 | 0.682 |
| E1: BERT (`bert-base-cased`) | 0.712 ± 0.015 | 0.776 ± 0.021 | 0.703 ± 0.021 |
| **E2: E1 + simetrización (elegido)** | **0.719 ± 0.020** | **0.885 ± 0.016** | **0.765 ± 0.026** |
| E3: BERT + pérdida KL (λ = 0.5) | 0.672 ± 0.059 | 0.776 ± 0.032 | 0.671 ± 0.049 |
| E4: E3 + simetrización | 0.678 ± 0.050 | 0.889 ± 0.024 | 0.731 ± 0.031 |

- E2 supera significativamente al baseline simetrizado en Weighted F1 (+0.089, IC95 % [0.045, 0.134]) y HardCons (+0.083, IC95 % [0.032, 0.135]).
- En pares sin inclusión léxica (`n = 476`), la exactitud sube de 53.4 % a 65.4 % (+12.0 pts).
- La pérdida KL (E3/E4) con `lr = 5e-5` aumentó la varianza entre semillas y degradó el promedio frente a E1/E2.

## Datos necesarios

Descarga los archivos de **Track 1 (inglés)** del repositorio oficial (`final_data/`) y colócalos en `data/`:

```text
data/dico_nli_train_track1_reference.csv
data/dico_nli_dev_track1_reference.csv
```

> **Importante:** deben ser los archivos **`*_reference.csv`** (contienen `reverse_pair_id`, obligatorio para el scorer oficial), no los archivos `trial_*_participant_*.csv`.

## Estructura

```text
dico-nli-en/
├── dico_nli_baseline.ipynb            # EDA, pruebas del scorer, baseline, selección en val, evaluación en dev
├── dico_nli_frozen_embeddings.ipynb   # prueba intermedia: embeddings congelados de bert-base-cased + LR
├── dico_nli_compare_val.ipynb         # comparación encoder vs baseline en validación (bootstrap por pares)
├── dico_nli_colab.ipynb               # ejecutor en GPU (Google Colab): barrido 3 semillas (lr, λ) y corridas finales
├── dico_nli_ensamble_sesgo.ipynb      # experimento opcional en validación: ensamble de semillas y sesgo NEGATIVE_OTHER
├── requirements.txt
├── src/
│   ├── train_encoder.py               # afinado de bert-base-cased (E1/E3)
│   ├── resumen_barrido.py             # tabla media ± desviación del barrido (lee results/encoder/gpu_e*_s*/log.json)
│   ├── analisis_dev.py                # métricas en dev, bootstrap por pares, F1 por clase, acierto con/sin inclusión
│   ├── analisis_errores.py            # errores estables de E2 y categorización léxica (stopwords en inglés)
│   └── ensamble_sesgo_val.py          # lógica de ensamble y sesgo en validación
├── evaluation_functions/              # scorer oficial sin modificar
├── data/                              # colocar aquí los CSV de Track 1 (splits/val_pair_ids.csv se genera solo)
└── results/                           # se llena conforme ejecutas cada paso
```

## Orden de ejecución

Requiere **Python 3.10 o superior**. Lanza todo desde la carpeta `dico-nli-en/`:

```bash
cd dico-nli-en
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Para entrenar el encoder (en local o Colab) se necesitan además `torch` y `transformers`.

1. **Baseline y partición de validación:** abre `dico_nli_baseline.ipynb` y haz *Run All*.
   - Genera `data/splits/val_pair_ids.csv` y los resultados del baseline.
   - **Anota el valor de `C` elegido** en validación y actualízalo en `BASE_C` dentro de `src/analisis_dev.py`, `dico_nli_frozen_embeddings.ipynb` y `dico_nli_compare_val.ipynb`.
   - Revisa la longitud máxima de tokens en el EDA para confirmar que `--max-len 48` es suficiente.
2. **Comprobación rápida del encoder:** `python src/train_encoder.py --dry-run` (sin GPU ni descargas).
3. **Entrenamiento en GPU (Colab):** sube la carpeta `dico-nli-en/` a Google Drive, ajusta `PROJECT` en la celda 2 de `dico_nli_colab.ipynb` y corre:
   - Etapa A: barrido de `lr` (`2e-5`, `3e-5`, `5e-5`, `1e-4`) con 3 semillas (`13, 14, 15`).
   - Etapa B: pon el mejor `LR_BEST` y corre el barrido de `λ` (`0.5`, `1.0`, `2.0`) con 3 semillas.
   - Etapa C: actualiza `LR_E1`, `LR_E3`, `LAMBDA_E3`, cambia `RUN_FINAL = True` y corre las 5 semillas finales (`13..17`) en el `dev`.
4. **Resumen del barrido:** `python src/resumen_barrido.py`
5. **Análisis final en dev y errores:** `python src/analisis_dev.py` y después `python src/analisis_errores.py`.

## Recordatorio importante

- `src/analisis_dev.py` ejecuta las celdas `[1, 3, 5, 20, 22]` de `dico_nli_baseline.ipynb` por índice: **no insertes ni borres celdas antes de la 22** en ese notebook.
