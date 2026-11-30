# DiCo-NLI (SemEval-2027 Tarea 2) — Español e Inglés

Proyecto de **Procesamiento de Lenguaje Natural** y **Aprendizaje Automático** (IIMAS, UNAM). Resuelve la tarea **DiCo-NLI** (inferencia textual de grano fino con consistencia direccional) bajo el mismo protocolo experimental en dos pistas monolingües:

- **`dico-nli-es/`** — Track 2 (español), usando **BETO** (`dccuchile/bert-base-spanish-wwm-cased`).
- **`dico-nli-en/`** — Track 1 (inglés), usando **BERT** (`bert-base-cased`).

En ambos idiomas se compara, siempre con el **scorer oficial** (`evaluation_functions/`):
1. Modelos clásicos sobre rasgos léxicos (Regresión Logística L2 `C = 3.0` y `HistGradientBoostingClassifier`).
2. Ajuste fino (*fine-tuning*) del encoder monolingüe correspondiente (`E1`, 5 semillas).
3. Dos mecanismos de consistencia direccional: **simetrización en inferencia** (`E2`, `E4`) y **regularización por pérdida KL simétrica** en entrenamiento (`E3`, `E4`, `λ = 0.5`).

---

## Resultados comparativos en `dev` oficial (5 semillas, `lr = 5e-5`)

| Sistema | ES WF1 (BETO) | ES SoftCons | ES HardCons | EN WF1 (BERT) | EN SoftCons | EN HardCons |
|---|---:|---:|---:|---:|---:|---:|
| Baseline LR (rasgos) | 0.638 | 0.845 | 0.657 | 0.634 | 0.863 | 0.668 |
| Baseline LR + sim. | 0.650 | 0.917 | 0.708 | 0.630 | 0.906 | 0.682 |
| E1 (Encoder estándar) | 0.740 ± 0.008 | 0.818 ± 0.015 | 0.727 ± 0.013 | 0.712 ± 0.015 | 0.776 ± 0.021 | 0.703 ± 0.021 |
| **E2 (E1 + sim.) ★** | **0.745 ± 0.011** | **0.908 ± 0.012** | **0.783 ± 0.016** | **0.719 ± 0.020** | **0.885 ± 0.016** | **0.765 ± 0.026** |
| E3 (+ KL, λ = 0.5) | 0.744 ± 0.007 | 0.832 ± 0.012 | 0.739 ± 0.014 | 0.672 ± 0.059 | 0.776 ± 0.032 | 0.671 ± 0.049 |
| E4 (E3 + sim.) | 0.745 ± 0.011 | 0.905 ± 0.007 | 0.781 ± 0.013 | 0.678 ± 0.050 | 0.889 ± 0.024 | 0.731 ± 0.031 |

### Hallazgos principales
- **Ganancia significativa en ambos idiomas:** `E2` supera al baseline simetrizado en español (`+0.096 WF1`, `+0.075 HardCons`) y en inglés (`+0.089 WF1`, `+0.083 HardCons`), con IC 95 % por bootstrap pareado que excluyen 0.
- **Ganancia semántica consistente:** en pares **sin inclusión léxica**, `E2` mejora casi exactamente igual en ambos idiomas (**+12.6 pts** en español: `56.3 % → 68.9 %`; **+12.0 pts** en inglés: `53.4 % → 65.4 %`).
- **Simetrización vs. pérdida KL:** el post-procesamiento simétrico en inferencia (`E2`) aporta casi toda la mejora en consistencia (`+0.056` / `+0.063` HardCons) sin costo en F1; la pérdida KL (`E3/E4`) es neutra en español y eleva la varianza en inglés.
- **Errores estables:** casi cero inversiones de dirección (`2/165` en ES; `4/179` en EN); `NEGATIVE_OTHER` y la frontera `EQUIVALENCE`/implicación concentran la mayoría de los fallos.

---

## Estructura del repositorio

```text
dico-nli-es-en/
├── README.md
├── .gitignore
├── proyecto_final.py          # Script unificado reproducible (EDA, 4 modelos clásicos + BETO/BERT, métricas y gráficas)
├── requirements.txt           # Dependencias para ejecutar proyecto_final.py
├── reporte_tecnico.pdf        # Reporte técnico formal del Proyecto Final (9 págs., fuente en reporte_tecnico.tex)
├── presentacion_oral.pdf      # Presentación ejecutiva (10 diapositivas, fuente en presentacion_oral.tex)
├── figuras/                   # Gráficas diagnósticas y de EDA (300 DPI)
├── resultados_proyecto/       # Tablas CSV/JSON de métricas en entrenamiento y prueba (ES y EN)
├── dico-nli-es/               # Track 2 (español): BETO, notebooks, src/, evaluation_functions/, data/splits/, results/
└── dico-nli-en/               # Track 1 (inglés):  BERT, notebooks, src/, evaluation_functions/, data/splits/, results/
```

## Ejecución rápida del Proyecto Final (`proyecto_final.py`)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python proyecto_final.py
```

El script descarga automáticamente los CSV oficiales si no están presentes, ejecuta el EDA y la limpieza sin *data leakage*, entrena y evalúa los 4 modelos clásicos (LR, HGB, SVM-RBF, Random Forest) junto con las corridas de BETO/BERT (`E1`–`E4`), y regenera `resultados_proyecto/` y `figuras/`.

## Cómo ejecutar cada versión

Cada carpeta es autosuficiente (todos los scripts y notebooks usan rutas relativas a su carpeta). Descarga los archivos `*_reference.csv` oficiales de [SemEval-2027 Task 2](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/) y colócalos en `dico-nli-es/data/` o `dico-nli-en/data/`, luego sigue las instrucciones del `README.md` de cada subcarpeta:

```bash
# Ejemplo para inglés (igual para dico-nli-es/)
cd dico-nli-en
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Autoría

**Fernando Tapia Martínez**, **Alan Magno Martínez Muñoz** y **Adam Edmundo León Navarrete** — Instituto de Investigaciones en Matemáticas Aplicadas y en Sistemas (IIMAS), UNAM.
