#!/usr/bin/env python3
"""
Proyecto Final: Aplicaciones de Aprendizaje Automático
======================================================
Modelado Predictivo, Evaluación Comparativa y Análisis de Resultados
sobre DiCo-NLI (SemEval-2027 Task 2) — Pistas Español (Track 2) e Inglés (Track 1).

Este script consolida de forma modular y reproducible el flujo completo:
  1. Carga y verificación de datos (con descarga automática opcional si faltan).
  2. Análisis Exploratorio de Datos (EDA), valores faltantes, outliers y limpieza sin data leakage.
  3. Ingeniería de características léxico-estructurales (26 rasgos numéricos + BoW de diferencias),
     escalamiento Z-score ajustado exclusivamente en entrenamiento y partición StratifiedGroupKFold.
  4. Entrenamiento y ajuste de hiperparámetros en CPU de 4 modelos clásicos de clasificación supervisada:
       - Regresión Logística L2 (baseline oficial del repositorio)
       - HistGradientBoostingClassifier (segundo modelo clásico del repositorio)
       - Support Vector Machine (SVM con kernel RBF)
       - Random Forest Classifier
     con y sin post-procesamiento de simetrización direccional.
  5. Integración y evaluación unificada de los modelos Transformer afinados del repositorio:
       - BETO (dccuchile/bert-base-spanish-wwm-cased) para Español (E1–E4, 5 semillas)
       - BERT (bert-base-cased) para Inglés (E1–E4, 5 semillas)
  6. Cálculo de todas las métricas obligatorias (Accuracy, Precision, Recall, F1 macro/ponderado,
     AUC-ROC OvR) en entrenamiento y prueba, junto con las métricas oficiales de DiCo-NLI
     (Weighted F1, SoftCons, HardCons) y generación de gráficas diagnósticas a 300 DPI.

Uso:
    python proyecto_final.py
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
import warnings
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

# ---------------------------------------------------------------------------
# Configuración global y reproducibilidad
# ---------------------------------------------------------------------------
SEED = 13
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR if (BASE_DIR / "dico-nli-es").exists() else BASE_DIR / "DiCo-NLI_es-en"
OUT_DIR = BASE_DIR / "resultados_proyecto"
FIG_DIR = BASE_DIR / "figuras"
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# Importar el scorer oficial de SemEval-2027 Task 2 incluido en el repositorio
ES_DIR = REPO_DIR / "dico-nli-es"
EN_DIR = REPO_DIR / "dico-nli-en"
if str(ES_DIR) not in sys.path:
    sys.path.insert(0, str(ES_DIR))

from evaluation_functions import ALL_LABELS, REVERSIBLE_LABELS, compute_evaluation, reverse_label
from evaluation_functions.io import read_reference_file
from evaluation_functions.validation import validate_reference_records

LABELS = list(ALL_LABELS)  # ['EQUIVALENCE', 'FORWARD_ENTAILMENT', 'BACKWARD_ENTAILMENT', 'NEGATIVE_OTHER']
SHORT_LABELS = ["EQUIV.", "FORWARD", "BACKWARD", "NEG_OTHER"]
IDX = {lbl: i for i, lbl in enumerate(LABELS)}
REV_PERM = [IDX[reverse_label(l)] if l in REVERSIBLE_LABELS else IDX[l] for l in LABELS]

TRACKS = {
    "es": {
        "name": "Español (Track 2)",
        "dir": ES_DIR,
        "train_csv": ES_DIR / "data" / "dico_nli_train_track2_reference.csv",
        "dev_csv": ES_DIR / "data" / "dico_nli_dev_track2_reference.csv",
        "encoder_name": "BETO",
        "numwords": set(
            """uno una dos tres cuatro cinco seis siete ocho nueve diez once doce quince veinte
            treinta cuarenta cincuenta sesenta setenta ochenta noventa cien cientos mil millón millones
            unos unas casi más menos""".split()
        ),
    },
    "en": {
        "name": "Inglés (Track 1)",
        "dir": EN_DIR,
        "train_csv": EN_DIR / "data" / "dico_nli_train_track1_reference.csv",
        "dev_csv": EN_DIR / "data" / "dico_nli_dev_track1_reference.csv",
        "encoder_name": "BERT",
        "numwords": set(
            """one two three four five six seven eight nine ten eleven twelve fifteen twenty
            thirty forty fifty sixty seventy eighty ninety hundred hundreds thousand million millions
            a an some few several almost nearly about more less""".split()
        ),
    },
}

NUM_FEATURE_NAMES = [
    "tok_t1", "tok_t2", "diff_tok", "ratio_tok",
    "char_t1", "char_t2", "diff_char",
    "jaccard", "cov_t1", "cov_t2",
    "t1_sub_t2", "t2_sub_t1", "same_set", "no_overlap",
    "c1_in_c2", "c2_in_c1", "seq_ratio",
    "has_dig_t1", "has_dig_t2", "diff_dig",
    "has_numw_t1", "has_numw_t2",
    "same_first", "same_last", "upper_t1", "upper_t2",
]

# Estilo gráfico uniforme
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# 1. Descarga automática de datos si no existen localmente
# ---------------------------------------------------------------------------
def ensure_data_available() -> None:
    """Descarga los archivos oficiales *_reference.csv desde GitHub si no están presentes."""
    missing = [
        (lang, cfg["train_csv"], cfg["dev_csv"])
        for lang, cfg in TRACKS.items()
        if not (cfg["train_csv"].exists() and cfg["dev_csv"].exists())
    ]
    if not missing:
        return

    print("[Datos] Descargando archivos oficiales de SemEval-2027 Task 2 (DiCo-NLI)...")
    base_url = "https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/raw/main/final_data"
    tmp_dir = OUT_DIR / "_tmp_dl"
    tmp_dir.mkdir(exist_ok=True)
    for split in ("train", "dev"):
        zip_path = tmp_dir / f"final_data_{split}.zip"
        urllib.request.urlretrieve(f"{base_url}/final_data_{split}.zip", zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir / split)
    for lang, trk in (("es", "track2"), ("en", "track1")):
        dst_dir = TRACKS[lang]["dir"] / "data"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev"):
            src = tmp_dir / split / "final_data" / split / f"dico_nli_{split}_{trk}_reference.csv"
            dst = dst_dir / src.name
            if src.exists() and not dst.exists():
                dst.write_bytes(src.read_bytes())


# ---------------------------------------------------------------------------
# 2. Utilidades de texto, ingeniería de características y simetrización
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", str(text).lower())


def lexical_relation(t1: str, t2: str) -> str:
    a, b = set(tokenize(t1)), set(tokenize(t2))
    if a == b:
        return "mismas palabras"
    if a < b:
        return "t1 contenida en t2"
    if b < a:
        return "t2 contenida en t1"
    return "solape parcial" if (a & b) else "sin solape"


def extract_numeric_features(t1: str, t2: str, numwords: set[str]) -> list[float]:
    a, b = tokenize(t1), tokenize(t2)
    sa, sb = set(a), set(b)
    inter = len(sa & sb)
    union = len(sa | sb) or 1
    d1, d2 = re.findall(r"\d+", t1), re.findall(r"\d+", t2)
    c1, c2 = t1.lower(), t2.lower()
    return [
        len(a), len(b), len(a) - len(b), len(a) / max(len(b), 1),
        len(c1), len(c2), len(c1) - len(c2),
        inter / union, inter / max(len(sa), 1), inter / max(len(sb), 1),
        float(sa < sb), float(sb < sa), float(sa == sb), float(inter == 0),
        float(c1 in c2), float(c2 in c1),
        SequenceMatcher(None, c1, c2).ratio(),
        float(bool(d1)), float(bool(d2)), float(bool(d1) and bool(d2) and d1 != d2),
        float(bool(sa & numwords)), float(bool(sb & numwords)),
        float(bool(a) and bool(b) and a[0] == b[0]),
        float(bool(a) and bool(b) and a[-1] == b[-1]),
        float(t1[:1].isupper()), float(t2[:1].isupper()),
    ]


def diff_text(t1: str, t2: str) -> tuple[str, str]:
    a, b = tokenize(t1), tokenize(t2)
    sa, sb = set(a), set(b)
    return " ".join(w for w in a if w not in sb), " ".join(w for w in b if w not in sa)


class LexicalFeaturePipeline:
    """
    Extractor sin fuga de datos (data leakage):
    - Ajusta StandardScaler (Z-score) exclusivamente sobre el conjunto de entrenamiento.
    - Ajusta CountVectorizer binario (min_df=2) de tokens exclusivos de text1 y text2 sobre entrenamiento.
    """

    def __init__(self, numwords: set[str]):
        self.numwords = numwords
        self.scaler = StandardScaler()
        self.v1 = CountVectorizer(binary=True, min_df=2, token_pattern=r"\w+")
        self.v2 = CountVectorizer(binary=True, min_df=2, token_pattern=r"\w+")

    def _raw_num(self, df: pd.DataFrame) -> np.ndarray:
        return np.array(
            [extract_numeric_features(a, b, self.numwords) for a, b in zip(df.text1, df.text2)],
            dtype=float,
        )

    def fit(self, df: pd.DataFrame) -> "LexicalFeaturePipeline":
        self.scaler.fit(self._raw_num(df))
        diffs = [diff_text(a, b) for a, b in zip(df.text1, df.text2)]
        self.v1.fit([x for x, _ in diffs])
        self.v2.fit([y for _, y in diffs])
        return self

    def transform_num(self, df: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(self._raw_num(df))

    def transform_sparse(self, df: pd.DataFrame) -> csr_matrix:
        diffs = [diff_text(a, b) for a, b in zip(df.text1, df.text2)]
        return hstack([
            csr_matrix(self.transform_num(df)),
            self.v1.transform([x for x, _ in diffs]),
            self.v2.transform([y for _, y in diffs]),
        ]).tocsr()


def symmetrize_proba(P: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """
    Simetrización direccional en inferencia:
    Para cada par completo (x, x_rev) con el mismo pair_id, promedia:
      p_sym(x) = 0.5 * (p(x) + Rev(p(x_rev)))
    """
    P_sym = P.copy()
    d = df.reset_index(drop=True)
    for _, g in d.groupby("pair_id"):
        if len(g) == 2:
            i, j = g.index
            P_sym[i] = 0.5 * (P[i] + P[j][REV_PERM])
            P_sym[j] = 0.5 * (P[j] + P[i][REV_PERM])
    return P_sym


def proba_in_label_order(clf, X) -> np.ndarray:
    P = clf.predict_proba(X)
    out = np.zeros((X.shape[0], len(LABELS)), dtype=float)
    for k, c in enumerate(clf.classes_):
        out[:, IDX[c]] = P[:, k]
    return out


# ---------------------------------------------------------------------------
# 3. Evaluación completa (Cuadro 1 del PDF + Scorer oficial SemEval)
# ---------------------------------------------------------------------------
def evaluate_probabilities(
    df: pd.DataFrame,
    P: np.ndarray,
    gold_map: dict,
) -> dict:
    """Calcula todas las métricas de clasificación estándar + métricas oficiales DiCo-NLI."""
    y_true_str = df["label"].tolist()
    y_true = np.array([IDX[l] for l in y_true_str])
    y_pred = P.argmax(axis=1)
    y_pred_str = [LABELS[k] for k in y_pred]

    # Métricas estándar del Cuadro 1
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    prec_w = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    rec_w = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_w = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    y_bin = label_binarize(y_true, classes=list(range(len(LABELS))))
    auc_macro = roc_auc_score(y_bin, P, average="macro", multi_class="ovr")
    auc_w = roc_auc_score(y_bin, P, average="weighted", multi_class="ovr")

    # Scorer oficial de SemEval-2027 Task 2
    gold_recs = validate_reference_records([gold_map[i] for i in df["instance_id"]])
    official = compute_evaluation(gold_recs, dict(zip(df["instance_id"], y_pred_str)))

    return {
        "Accuracy": acc,
        "Precision_macro": prec_macro,
        "Precision_weighted": prec_w,
        "Recall_macro": rec_macro,
        "Recall_weighted": rec_w,
        "F1_macro": f1_macro,
        "Weighted_F1": official.weighted_f1,
        "AUC_ROC_macro": auc_macro,
        "AUC_ROC_weighted": auc_w,
        "SoftCons": official.soft_cons,
        "HardCons": official.hard_cons,
    }


# ---------------------------------------------------------------------------
# 4. Pipeline por pista (EDA, limpieza, modelos clásicos y encoders guardados)
# ---------------------------------------------------------------------------
def run_track(lang: str) -> dict:
    cfg = TRACKS[lang]
    print(f"\n{'=' * 74}")
    print(f"PISTA: {cfg['name']}  |  Encoder del repo: {cfg['encoder_name']}")
    print(f"{'=' * 74}")

    train_raw = pd.read_csv(cfg["train_csv"])
    dev = pd.read_csv(cfg["dev_csv"]).reset_index(drop=True)

    # Mapa de registros oficiales para el scorer
    gold_map = {}
    for rec in read_reference_file(cfg["train_csv"]) + read_reference_file(cfg["dev_csv"]):
        gold_map[rec.instance_id] = rec

    # --- 4.1 EDA y Limpieza ---
    nulls_train = train_raw.isnull().sum().to_dict()
    nulls_dev = dev.isnull().sum().to_dict()
    neg_train = int((train_raw["label"] == "NEGATIVE_OTHER").sum())
    neg_dev = int((dev["label"] == "NEGATIVE_OTHER").sum())
    assert nulls_train["reverse_pair_id"] == neg_train
    assert nulls_dev["reverse_pair_id"] == neg_dev

    # Detección de outliers en longitud de tokens (regla 1.5*IQR)
    tok_lens = pd.concat([
        train_raw["text1"].map(lambda s: len(tokenize(s))),
        train_raw["text2"].map(lambda s: len(tokenize(s))),
    ])
    q1, q3 = tok_lens.quantile(0.25), tok_lens.quantile(0.75)
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    n_outliers_len = int((tok_lens > upper_fence).sum())

    # Eliminación de pares de entrenamiento cuyo texto aparece en dev (prevención de data leakage)
    dev_texts = {(a.lower(), b.lower()) for a, b in zip(dev.text1, dev.text2)}
    hit = [(a.lower(), b.lower()) in dev_texts for a, b in zip(train_raw.text1, train_raw.text2)]
    overlap_pairs = set(train_raw.pair_id[hit])
    train = train_raw[~train_raw.pair_id.isin(overlap_pairs)].reset_index(drop=True)
    removed_rows = len(train_raw) - len(train)

    print(f"[EDA] Train bruto: {len(train_raw)} filas | Dev: {len(dev)} filas")
    print(f"[EDA] Faltantes en reverse_pair_id: {nulls_train['reverse_pair_id']} (train), "
          f"{nulls_dev['reverse_pair_id']} (dev) — 100% en NEGATIVE_OTHER (columna excluida).")
    print(f"[EDA] Longitud en tokens: mediana={tok_lens.median():.1f}, Q1={q1:.1f}, Q3={q3:.1f}, "
          f"límite IQR={upper_fence:.1f}, outliers={n_outliers_len} ({n_outliers_len/len(tok_lens)*100:.2f}%), "
          f"máx={int(tok_lens.max())}.")
    print(f"[Limpieza] Solapamiento train-dev eliminado: {len(overlap_pairs)} pair_id ({removed_rows} filas). "
          f"Train limpio: {len(train)} filas.")

    # Partición reproducible agrupada por pair_id y estratificada por etiqueta (1/7 ≈ 14%)
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    fit_idx, val_idx = next(sgkf.split(train, train["label"], train["pair_id"]))
    train_fit = train.iloc[fit_idx].reset_index(drop=True)
    val = train.iloc[val_idx].reset_index(drop=True)
    assert not (set(train_fit.pair_id) & set(val.pair_id)), "Fuga de pair_id entre train_fit y val"
    assert not (set(val.pair_id) & set(dev.pair_id)), "Fuga de pair_id entre val y dev"

    print(f"[Split] train_fit: {len(train_fit)} filas ({train_fit.pair_id.nunique()} pares) | "
          f"val: {len(val)} filas ({val.pair_id.nunique()} pares) | "
          f"dev (test): {len(dev)} filas ({dev.pair_id.nunique()} pares)")

    # --- 4.2 Ajuste de hiperparámetros en validación (4 familias clásicas) ---
    pipe_val = LexicalFeaturePipeline(cfg["numwords"]).fit(train_fit)
    X_fit_sp, X_val_sp = pipe_val.transform_sparse(train_fit), pipe_val.transform_sparse(val)
    X_fit_num, X_val_num = pipe_val.transform_num(train_fit), pipe_val.transform_num(val)
    y_fit = train_fit["label"]

    print(f"[Features] 26 numéricos estandarizados | matriz dispersa: {X_fit_sp.shape[1]} columnas")

    # 1) Regresión Logística L2 (baseline del repo)
    lr_grid = [0.03, 0.1, 0.3, 1.0, 3.0]
    best_lr_C, best_lr_key = None, (-1.0, -1.0)
    for C in lr_grid:
        clf = LogisticRegression(C=C, max_iter=3000, random_state=SEED).fit(X_fit_sp, y_fit)
        P_v = symmetrize_proba(proba_in_label_order(clf, X_val_sp), val)
        m = evaluate_probabilities(val, P_v, gold_map)
        key = (m["HardCons"], m["Weighted_F1"])
        if key > best_lr_key:
            best_lr_key, best_lr_C = key, C

    # 2) HistGradientBoostingClassifier (segundo modelo del repo)
    hgb_grid = [(3, 0.08), (4, 0.08), (6, 0.05)]
    best_hgb_cfg, best_hgb_key = None, (-1.0, -1.0)
    for md, lr_rate in hgb_grid:
        clf = HistGradientBoostingClassifier(
            max_depth=md, learning_rate=lr_rate, max_iter=200, random_state=SEED
        ).fit(X_fit_num, y_fit)
        P_v = symmetrize_proba(proba_in_label_order(clf, X_val_num), val)
        m = evaluate_probabilities(val, P_v, gold_map)
        key = (m["HardCons"], m["Weighted_F1"])
        if key > best_hgb_key:
            best_hgb_key, best_hgb_cfg = key, (md, lr_rate)

    # 3) SVM con kernel RBF (modelo clásico sensible a escala)
    svm_grid = [0.5, 1.0, 3.0]
    best_svm_C, best_svm_key = None, (-1.0, -1.0)
    for C in svm_grid:
        clf = SVC(C=C, kernel="rbf", probability=True, random_state=SEED).fit(X_fit_num, y_fit)
        P_v = symmetrize_proba(proba_in_label_order(clf, X_val_num), val)
        m = evaluate_probabilities(val, P_v, gold_map)
        key = (m["HardCons"], m["Weighted_F1"])
        if key > best_svm_key:
            best_svm_key, best_svm_C = key, C

    # 4) Random Forest (ensamble de árboles)
    rf_grid = [8, 12, None]
    best_rf_md, best_rf_key = None, (-1.0, -1.0)
    for md in rf_grid:
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=md, min_samples_leaf=2, random_state=SEED, n_jobs=-1
        ).fit(X_fit_num, y_fit)
        P_v = symmetrize_proba(proba_in_label_order(clf, X_val_num), val)
        m = evaluate_probabilities(val, P_v, gold_map)
        key = (m["HardCons"], m["Weighted_F1"])
        if key > best_rf_key:
            best_rf_key, best_rf_md = key, md

    print(f"[Tuning en val] LR C={best_lr_C} | HGB depth/lr={best_hgb_cfg} | "
          f"SVM-RBF C={best_svm_C} | RF max_depth={best_rf_md}")

    # --- 4.3 Entrenamiento final sobre todo train limpio y evaluación en train + dev ---
    pipe_full = LexicalFeaturePipeline(cfg["numwords"]).fit(train)
    X_tr_sp, X_dv_sp = pipe_full.transform_sparse(train), pipe_full.transform_sparse(dev)
    X_tr_num, X_dv_num = pipe_full.transform_num(train), pipe_full.transform_num(dev)
    y_tr = train["label"]

    classical_specs = [
        (
            f"Reg. Logística (C={best_lr_C})",
            LogisticRegression(C=best_lr_C, max_iter=3000, random_state=SEED),
            X_tr_sp,
            X_dv_sp,
        ),
        (
            f"HistGradientBoosting (d={best_hgb_cfg[0]})",
            HistGradientBoostingClassifier(
                max_depth=best_hgb_cfg[0], learning_rate=best_hgb_cfg[1], max_iter=200, random_state=SEED
            ),
            X_tr_num,
            X_dv_num,
        ),
        (
            f"SVM-RBF (C={best_svm_C})",
            SVC(C=best_svm_C, kernel="rbf", probability=True, random_state=SEED),
            X_tr_num,
            X_dv_num,
        ),
        (
            f"Random Forest (d={best_rf_md})",
            RandomForestClassifier(
                n_estimators=300, max_depth=best_rf_md, min_samples_leaf=2, random_state=SEED, n_jobs=-1
            ),
            X_tr_num,
            X_dv_num,
        ),
    ]

    train_rows = []
    dev_rows = []
    dev_probas = {}

    for model_name, clf, X_tr, X_dv in classical_specs:
        clf.fit(X_tr, y_tr)
        P_tr = proba_in_label_order(clf, X_tr)
        P_dv = proba_in_label_order(clf, X_dv)
        P_tr_sym = symmetrize_proba(P_tr, train)
        P_dv_sym = symmetrize_proba(P_dv, dev)

        m_tr = evaluate_probabilities(train, P_tr, gold_map)
        m_tr_sym = evaluate_probabilities(train, P_tr_sym, gold_map)
        m_dv = evaluate_probabilities(dev, P_dv, gold_map)
        m_dv_sym = evaluate_probabilities(dev, P_dv_sym, gold_map)

        train_rows.append({"Modelo": model_name, "Simetrizado": "No", **m_tr})
        train_rows.append({"Modelo": f"{model_name} + sim.", "Simetrizado": "Sí", **m_tr_sym})
        dev_rows.append({"Modelo": model_name, "Familia": "Clásico", "Semillas": 1, **m_dv})
        dev_rows.append({"Modelo": f"{model_name} + sim.", "Familia": "Clásico", "Semillas": 1, **m_dv_sym})

        dev_probas[model_name] = P_dv
        dev_probas[f"{model_name} + sim."] = P_dv_sym

    # --- 4.4 Integración de modelos Transformer del repositorio (5 semillas: 13..17) ---
    enc_name = cfg["encoder_name"]
    seeds = [13, 14, 15, 16, 17]
    for exp_code, exp_label, use_sym in [
        ("e1", f"E1: {enc_name}", False),
        ("e1", f"E2: {enc_name} + sim.", True),
        ("e3", f"E3: {enc_name} + KL (λ=0.5)", False),
        ("e3", f"E4: {enc_name} + KL + sim.", True),
    ]:
        seed_metrics = []
        probs_list = []
        for s in seeds:
            npy_path = cfg["dir"] / "results" / "encoder" / f"final_{exp_code}_s{s}" / "dev_proba_epoch3.npy"
            P_s = np.load(npy_path)
            if use_sym:
                P_s = symmetrize_proba(P_s, dev)
            probs_list.append(P_s)
            seed_metrics.append(evaluate_probabilities(dev, P_s, gold_map))

        df_sm = pd.DataFrame(seed_metrics)
        mean_m = df_sm.mean().to_dict()
        std_m = {f"{k}_sd": v for k, v in df_sm.std(ddof=1).to_dict().items()}
        dev_rows.append({"Modelo": exp_label, "Familia": "Transformer", "Semillas": len(seeds), **mean_m, **std_m})
        # Probabilidad promedio sobre las 5 semillas para curvas ROC / PR y matriz de confusión
        dev_probas[exp_label] = np.mean(probs_list, axis=0)

    df_train_res = pd.DataFrame(train_rows)
    df_dev_res = pd.DataFrame(dev_rows)
    df_train_res.to_csv(OUT_DIR / f"metricas_train_{lang}.csv", index=False)
    df_dev_res.to_csv(OUT_DIR / f"metricas_dev_{lang}.csv", index=False)

    print("\n--- Resumen en Dev (Prueba Final) ---")
    cols_show = ["Modelo", "Accuracy", "Precision_macro", "Recall_macro", "F1_macro", "Weighted_F1", "AUC_ROC_macro", "SoftCons", "HardCons"]
    print(df_dev_res[cols_show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Datos para EDA
    eda_df = train.copy()
    eda_df["rel"] = [lexical_relation(a, b) for a, b in zip(eda_df.text1, eda_df.text2)]
    raw_num_df = pd.DataFrame(pipe_full._raw_num(train), columns=NUM_FEATURE_NAMES)

    return {
        "lang": lang,
        "name": cfg["name"],
        "encoder_name": enc_name,
        "train_raw": train_raw,
        "train": train,
        "train_fit": train_fit,
        "val": val,
        "dev": dev,
        "eda_df": eda_df,
        "raw_num_df": raw_num_df,
        "df_train_res": df_train_res,
        "df_dev_res": df_dev_res,
        "dev_probas": dev_probas,
        "best_lr_name": f"Reg. Logística (C={best_lr_C}) + sim.",
        "best_hgb_name": f"HistGradientBoosting (d={best_hgb_cfg[0]}) + sim.",
        "best_svm_name": f"SVM-RBF (C={best_svm_C}) + sim.",
        "best_rf_name": f"Random Forest (d={best_rf_md}) + sim.",
        "e2_name": f"E2: {enc_name} + sim.",
        "eda_stats": {
            "train_raw_n": len(train_raw),
            "train_clean_n": len(train),
            "removed_overlap_pairs": len(overlap_pairs),
            "removed_overlap_rows": removed_rows,
            "train_fit_n": len(train_fit),
            "val_n": len(val),
            "dev_n": len(dev),
            "dev_pairs": int(dev.pair_id.nunique()),
            "null_rev_train": int(nulls_train["reverse_pair_id"]),
            "null_rev_dev": int(nulls_dev["reverse_pair_id"]),
            "tok_median": float(tok_lens.median()),
            "tok_q1": float(q1),
            "tok_q3": float(q3),
            "tok_iqr_upper": float(upper_fence),
            "tok_outliers_n": n_outliers_len,
            "tok_outliers_pct": float(n_outliers_len / len(tok_lens) * 100),
            "tok_max": int(tok_lens.max()),
            "sparse_dim": int(X_fit_sp.shape[1]),
        },
    }


# ---------------------------------------------------------------------------
# 5. Generación de gráficas diagnósticas y de EDA (300 DPI)
# ---------------------------------------------------------------------------
def plot_eda_distribution_and_inclusion(res_es: dict, res_en: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # Panel A: Distribución de clases en train limpio vs dev (idéntica en estructura ES/EN)
    counts = pd.DataFrame({
        "Train limpio (ES)": res_es["train"]["label"].value_counts().reindex(LABELS),
        "Dev / Prueba (ES)": res_es["dev"]["label"].value_counts().reindex(LABELS),
    })
    pcts = counts.div(counts.sum(axis=0), axis=1) * 100
    x = np.arange(len(LABELS))
    w = 0.36
    axes[0].bar(x - w / 2, pcts["Train limpio (ES)"], width=w, label="Train (n=3,028)", color="#2b5c8f")
    axes[0].bar(x + w / 2, pcts["Dev / Prueba (ES)"], width=w, label="Dev (n=660)", color="#e07a5f")
    for i, (v1, v2) in enumerate(zip(pcts["Train limpio (ES)"], pcts["Dev / Prueba (ES)"])):
        axes[0].text(i - w / 2, v1 + 0.7, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8)
        axes[0].text(i + w / 2, v2 + 0.7, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(SHORT_LABELS, rotation=15)
    axes[0].set_ylabel("Porcentaje (%)")
    axes[0].set_ylim(0, 35)
    axes[0].set_title("A) Distribución de clases (Train vs. Dev)")
    axes[0].legend(frameon=False)

    # Panel B & C: Relación léxica vs etiqueta (ES y EN)
    rel_order = ["t1 contenida en t2", "t2 contenida en t1", "solape parcial", "sin solape", "mismas palabras"]
    for ax, res, title in [
        (axes[1], res_es, "B) Relación léxica vs. Etiqueta (ES, %)"),
        (axes[2], res_en, "C) Relación léxica vs. Etiqueta (EN, %)"),
    ]:
        ct = pd.crosstab(res["eda_df"]["rel"], res["eda_df"]["label"]).reindex(index=rel_order, columns=LABELS).fillna(0)
        pct_ct = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0) * 100
        sns.heatmap(
            pct_ct, annot=True, fmt=".1f", cmap="YlGnBu", cbar=False, ax=ax,
            xticklabels=SHORT_LABELS, yticklabels=rel_order, vmin=0, vmax=100,
            annot_kws={"size": 8.5},
        )
        ax.set_title(title)
        ax.set_xlabel("Etiqueta")
        ax.set_ylabel("")
        if ax is axes[2]:
            ax.set_yticklabels([])

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_eda_distribucion_inclusion.png", bbox_inches="tight")
    plt.close(fig)


def plot_eda_correlation_and_outliers(res_es: dict, res_en: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Matriz de correlación de los 12 rasgos numéricos más informativos (ES)
    sel_cols = [
        "tok_t1", "tok_t2", "diff_tok", "ratio_tok",
        "jaccard", "cov_t1", "cov_t2", "t1_sub_t2",
        "t2_sub_t1", "no_overlap", "seq_ratio", "same_first",
    ]
    corr = res_es["raw_num_df"][sel_cols].corr()
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        ax=axes[0], annot_kws={"size": 7.2}, cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("A) Correlación entre rasgos numéricos clave (Español)")
    axes[0].tick_params(axis="x", rotation=40)

    # Panel B: Distribución de longitud de textos y detección de outliers (IQR)
    len_es = pd.concat([
        res_es["train"]["text1"].map(lambda s: len(tokenize(s))),
        res_es["train"]["text2"].map(lambda s: len(tokenize(s))),
    ])
    len_en = pd.concat([
        res_en["train"]["text1"].map(lambda s: len(tokenize(s))),
        res_en["train"]["text2"].map(lambda s: len(tokenize(s))),
    ])
    bp = axes[1].boxplot(
        [len_es, len_en],
        tick_labels=["Español (Track 2)", "Inglés (Track 1)"],
        patch_artist=True,
        boxprops=dict(facecolor="#a8c5da", color="#2b5c8f"),
        medianprops=dict(color="#c0392b", linewidth=2),
        flierprops=dict(marker="o", markersize=3, alpha=0.45, markerfacecolor="#e07a5f", markeredgecolor="none"),
    )
    axes[1].set_ylabel("Longitud del texto (tokens)")
    axes[1].set_title("B) Distribución y outliers de longitud (regla 1.5×IQR)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_eda_correlacion_outliers.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(res_es: dict, res_en: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)

    metrics = ["Accuracy", "Weighted_F1", "AUC_ROC_macro", "HardCons"]
    metric_labels = ["Accuracy", "Weighted F1", "AUC-ROC (macro)", "HardCons"]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"]

    for ax, res in [(axes[0], res_es), (axes[1], res_en)]:
        df = res["df_dev_res"]
        selected_models = [
            res["best_lr_name"],
            res["best_hgb_name"],
            res["best_svm_name"],
            res["best_rf_name"],
            f"E1: {res['encoder_name']}",
            res["e2_name"],
        ]
        short_names = [
            "LR + sim.",
            "HGB + sim.",
            "SVM-RBF + sim.",
            "RF + sim.",
            f"E1 ({res['encoder_name']})",
            f"E2 ({res['encoder_name']}+sim.)",
        ]
        sub = df.set_index("Modelo").loc[selected_models]
        x = np.arange(len(short_names))
        w = 0.19
        for k, (m, ml, c) in enumerate(zip(metrics, metric_labels, colors)):
            vals = sub[m].values
            bars = ax.bar(x + (k - 1.5) * w, vals, width=w, label=ml, color=c)
            for b, v in zip(bars, vals):
                if m in ("Weighted_F1", "HardCons"):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)

        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=18, ha="right")
        ax.set_ylim(0.50, 1.02)
        ax.set_title(f"{res['name']} — Comparativa en Dev (n=660)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Puntuación")
    axes[1].legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_comparativa_modelos_es_en.png", bbox_inches="tight")
    plt.close(fig)


def plot_normalized_confusion_matrices(res_es: dict, res_en: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.6))
    panels = [
        (axes[0, 0], res_es, res_es["best_lr_name"], "ES — Baseline LR + sim."),
        (axes[0, 1], res_es, res_es["e2_name"], "ES — E2: BETO + sim. (elegido)"),
        (axes[1, 0], res_en, res_en["best_lr_name"], "EN — Baseline LR + sim."),
        (axes[1, 1], res_en, res_en["e2_name"], "EN — E2: BERT + sim. (elegido)"),
    ]
    for ax, res, mname, title in panels:
        y_true = np.array([IDX[l] for l in res["dev"]["label"]])
        y_pred = res["dev_probas"][mname].argmax(axis=1)
        cm = confusion_matrix(y_true, y_pred, normalize="true")
        sns.heatmap(
            cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False,
            xticklabels=SHORT_LABELS, yticklabels=SHORT_LABELS, ax=ax, annot_kws={"size": 9.5},
        )
        ax.set_title(title)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Etiqueta real")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_matrices_confusion_norm.png", bbox_inches="tight")
    plt.close(fig)


def plot_roc_and_pr_curves(res: dict, out_filename: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    y_true = np.array([IDX[l] for l in res["dev"]["label"]])
    y_bin = label_binarize(y_true, classes=list(range(len(LABELS))))

    models_to_plot = [
        (res["best_lr_name"], "LR + sim.", "#4c78a8", "--"),
        (res["best_hgb_name"], "HGB + sim.", "#f58518", "-."),
        (res["best_svm_name"], "SVM-RBF + sim.", "#54a24b", ":"),
        (res["best_rf_name"], "RF + sim.", "#b279a2", "--"),
        (res["e2_name"], f"E2: {res['encoder_name']} + sim.", "#e45756", "-"),
    ]

    # Panel A: Macro-average ROC curve
    for mkey, label, color, ls in models_to_plot:
        P = res["dev_probas"][mkey]
        fpr_grid = np.linspace(0, 1, 200)
        mean_tpr = np.zeros_like(fpr_grid)
        for c in range(len(LABELS)):
            fpr_c, tpr_c, _ = roc_curve(y_bin[:, c], P[:, c])
            mean_tpr += np.interp(fpr_grid, fpr_c, tpr_c)
        mean_tpr /= len(LABELS)
        auc_val = roc_auc_score(y_bin, P, average="macro", multi_class="ovr")
        lw = 2.4 if "E2:" in label else 1.6
        axes[0].plot(fpr_grid, mean_tpr, label=f"{label} (AUC={auc_val:.3f})", color=color, linestyle=ls, linewidth=lw)

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
    axes[0].set_xlabel("Tasa de Falsos Positivos (FPR)")
    axes[0].set_ylabel("Tasa de Verdaderos Positivos (TPR)")
    axes[0].set_title(f"{res['name']} — Curvas ROC (Macro-OvR)")
    axes[0].legend(loc="lower right", frameon=True, facecolor="white")
    axes[0].grid(linestyle="--", alpha=0.35)

    # Panel B: Precision-Recall curves per class for the winning model (E2)
    P_e2 = res["dev_probas"][res["e2_name"]]
    cls_colors = ["#2b5c8f", "#2ca02c", "#17becf", "#d62728"]
    for c, (sname, col) in enumerate(zip(SHORT_LABELS, cls_colors)):
        prec_c, rec_c, _ = precision_recall_curve(y_bin[:, c], P_e2[:, c])
        ap_c = average_precision_score(y_bin[:, c], P_e2[:, c])
        axes[1].plot(rec_c, prec_c, label=f"{sname} (AP={ap_c:.3f})", color=col, linewidth=2.0)

    axes[1].set_xlabel("Exhaustividad (Recall)")
    axes[1].set_ylabel("Precisión (Precision)")
    axes[1].set_title(f"{res['name']} — Curvas Precision-Recall por clase (E2)")
    axes[1].legend(loc="lower left", frameon=True, facecolor="white")
    axes[1].grid(linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / out_filename, bbox_inches="tight")
    plt.close(fig)


def plot_inclusion_and_per_class_f1(res_es: dict, res_en: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))

    # Panel A: F1 por clase (E2 vs Baseline+sim en ES y EN)
    f1_es_df = pd.read_csv(ES_DIR / "results" / "compare" / "dev_f1_por_clase.csv", index_col=0)
    f1_en_df = pd.read_csv(EN_DIR / "results" / "compare" / "dev_f1_por_clase.csv", index_col=0)
    x = np.arange(len(SHORT_LABELS))
    w = 0.2
    axes[0].bar(x - 1.5 * w, f1_es_df["Baseline + sim."], width=w, label="ES Baseline + sim.", color="#9ecae1")
    axes[0].bar(x - 0.5 * w, f1_es_df["E2 (E1 + sim.)"], width=w, label="ES E2 (BETO + sim.)", color="#2b5c8f")
    axes[0].bar(x + 0.5 * w, f1_en_df["Baseline + sim."], width=w, label="EN Baseline + sim.", color="#fdae6b")
    axes[0].bar(x + 1.5 * w, f1_en_df["E2 (E1 + sim.)"], width=w, label="EN E2 (BERT + sim.)", color="#d95f02")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(SHORT_LABELS)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("F1-score por clase")
    axes[0].set_title("A) F1 por clase en Dev: Baseline vs. E2 (ES y EN)")
    axes[0].legend(ncol=2, frameon=False, fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Acierto con inclusión léxica vs sin inclusión léxica
    inc_es = pd.read_csv(ES_DIR / "results" / "compare" / "dev_acierto_inclusion.csv", index_col=0)
    inc_en = pd.read_csv(EN_DIR / "results" / "compare" / "dev_acierto_inclusion.csv", index_col=0)
    cats = ["ES\ncon inclusión", "ES\nsin inclusión", "EN\ncon inclusión", "EN\nsin inclusión"]
    base_vals = [
        inc_es.iloc[0]["Baseline + sim."],
        inc_es.iloc[1]["Baseline + sim."],
        inc_en.iloc[0]["Baseline + sim."],
        inc_en.iloc[1]["Baseline + sim."],
    ]
    e2_vals = [
        inc_es.iloc[0]["E2 (E1 + sim.)"],
        inc_es.iloc[1]["E2 (E1 + sim.)"],
        inc_en.iloc[0]["E2 (E1 + sim.)"],
        inc_en.iloc[1]["E2 (E1 + sim.)"],
    ]
    x2 = np.arange(len(cats))
    w2 = 0.34
    b1 = axes[1].bar(x2 - w2 / 2, [v * 100 for v in base_vals], width=w2, label="Baseline + sim.", color="#7f9eb2")
    b2 = axes[1].bar(x2 + w2 / 2, [v * 100 for v in e2_vals], width=w2, label="E2 (BETO/BERT + sim.)", color="#e07a5f")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Exactitud (%)")
    axes[1].set_title("B) Ganancia semántica: pares con vs. sin inclusión léxica")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_analisis_inclusion_errores.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Punto de entrada principal
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_data_available()

    res_es = run_track("es")
    res_en = run_track("en")

    # Guardar estadísticas de EDA en JSON para auditoría y reproducibilidad
    eda_summary = {"es": res_es["eda_stats"], "en": res_en["eda_stats"]}
    (OUT_DIR / "eda_summary.json").write_text(
        json.dumps(eda_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Generar las 7 gráficas diagnósticas y de EDA
    plot_eda_distribution_and_inclusion(res_es, res_en)
    plot_eda_correlation_and_outliers(res_es, res_en)
    plot_model_comparison(res_es, res_en)
    plot_normalized_confusion_matrices(res_es, res_en)
    plot_roc_and_pr_curves(res_es, "fig5_curvas_roc_pr_es.png")
    plot_roc_and_pr_curves(res_en, "fig6_curvas_roc_pr_en.png")
    plot_inclusion_and_per_class_f1(res_es, res_en)

    print(f"\n[OK] Pipeline finalizado sin errores.")
    print(f"     Tablas guardadas en:  {OUT_DIR}")
    print(f"     Figuras guardadas en: {FIG_DIR}")


if __name__ == "__main__":
    main()
