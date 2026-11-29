"""Ideas 1 y 2 para mejorar NEGATIVE_OTHER, evaluadas SOLO en validación (el dev no se toca).

  Idea 1  Ensamble de semillas: promediar las probabilidades de varias corridas de E1 (lr 5e-5).
  Idea 2  Sesgo para NEGATIVE_OTHER: multiplicar su probabilidad por exp(b) y renormalizar.

Ubicación: dico-nli-en/src/ensamble_sesgo_val.py
Uso:  - como módulo desde dico_nli_ensamble_sesgo.ipynb (recomendado, con gráficas), o
      - como script, desde dico-nli-en/:   python src/ensamble_sesgo_val.py

Lee results/encoder/gpu_e1_lr5e-5_s{13,14,15}/val_proba_epoch3.npy y escribe results/compare/val_ensamble_sesgo_*.csv

Criterio fijado antes de ver resultados (para elegir b):
  entre los b cuyo HardCons y Weighted F1 no bajan más de TOL (0,01) respecto a b = 0, el que da mayor F1 de
  NEGATIVE_OTHER; en caso de empate, el b más cercano a 0.
El b se elige con validación cruzada agrupada por pair_id DENTRO de la validación: en cada pliegue se elige con los
otros pliegues y se aplica al pliegue restante, de modo que la mejora reportada no sale de afinar b sobre los mismos
datos con que se mide.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_functions import compute_evaluation, ALL_LABELS, REVERSIBLE_LABELS, reverse_label
from evaluation_functions.io import read_reference_file
from evaluation_functions.validation import validate_reference_records

TRAIN_CSV = ROOT / "data" / "dico_nli_train_track1_reference.csv"
DEV_CSV = ROOT / "data" / "dico_nli_dev_track1_reference.csv"
VAL_IDS = ROOT / "data" / "splits" / "val_pair_ids.csv"
ENC = ROOT / "results" / "encoder"
OUT = ROOT / "results" / "compare"

SEEDS = [13, 14, 15]
TAG = "gpu_e1_lr5e-5_s{seed}"          # <-- actualizar con el lr elegido en la etapa A (3 semillas, validación)
EPOCH = 3
BIAS_GRID = np.round(np.arange(-1.0, 1.01, 0.1), 2) + 0.0     # "+ 0.0" evita mostrar -0.0
TOL = 0.01
N_FOLDS, N_BOOT, SEED = 5, 5000, 13

LABELS = list(ALL_LABELS)
IDX = {l: i for i, l in enumerate(LABELS)}
NEG = IDX["NEGATIVE_OTHER"]
REV_PERM = [IDX[reverse_label(l)] if l in REVERSIBLE_LABELS else IDX[l] for l in LABELS]
METRIC_COLS = ["WF1", "Soft", "Hard", "F1_NEG", "P_NEG", "R_NEG", "F1_EQ"]


# --------------------------------------------------------------------------- datos y utilidades
def load_val():
    train, dev = pd.read_csv(TRAIN_CSV), pd.read_csv(DEV_CSV)
    gold = {}
    for p in (TRAIN_CSV, DEV_CSV):
        gold.update(validate_reference_records(read_reference_file(p)))
    dev_texts = {(a.lower(), b.lower()) for a, b in zip(dev.text1, dev.text2)}
    hit = [(a.lower(), b.lower()) in dev_texts for a, b in zip(train.text1, train.text2)]
    train = train[~train.pair_id.isin(set(train.pair_id[hit]))].reset_index(drop=True)   # misma limpieza que el resto
    val_ids = set(pd.read_csv(VAL_IDS).pair_id)
    return gold, train[train.pair_id.isin(val_ids)].reset_index(drop=True)


def load_probas(val):
    P = {}
    for s in SEEDS:
        f = ENC / TAG.format(seed=s) / f"val_proba_epoch{EPOCH}.npy"
        if not f.exists():
            raise SystemExit(f"No encuentro {f}. Ejecuta desde dico-nli-en/ y revisa results/encoder/.")
        P[s] = np.load(f)
        assert P[s].shape == (len(val), 4), f"{f} no coincide con el tamaño de la validación ({len(val)} filas)"
    return P


def symmetrize(P, df):
    P2 = P.copy()
    for _, g in df.reset_index(drop=True).groupby("pair_id"):
        if len(g) == 2:
            i, j = g.index
            P2[i] = 0.5 * (P[i] + P[j][REV_PERM])
            P2[j] = 0.5 * (P[j] + P[i][REV_PERM])
    return P2


def add_bias(P, b):
    Q = P.copy()
    Q[:, NEG] = Q[:, NEG] * np.exp(b)
    return Q / Q.sum(1, keepdims=True)


def labels(P):
    return np.array([LABELS[k] for k in P.argmax(1)])


def official(df, gold, pred):
    """Métricas con el scorer oficial (WF1, SoftCons, HardCons) y detalle de NEGATIVE_OTHER / EQUIVALENCE."""
    g = validate_reference_records([gold[i] for i in df.instance_id])
    r = compute_evaluation(g, dict(zip(df.instance_id, pred)))
    n = r.classification.per_label["NEGATIVE_OTHER"]
    return {"WF1": r.weighted_f1, "Soft": r.soft_cons, "Hard": r.hard_cons, "F1_NEG": n.f1, "P_NEG": n.precision,
            "R_NEG": n.recall, "F1_EQ": r.classification.per_label["EQUIVALENCE"].f1}


def mean_official(df, gold, probs_list, b=0.0):
    return pd.DataFrame([official(df, gold, labels(add_bias(p, b))) for p in probs_list]).mean()


# --------------------------------------------------------------------------- bootstrap por pares
def group_stats(df, pred):
    """Por pair_id: confusión 4x4 y aciertos de SoftCons / HardCons (solo pares reversibles)."""
    y = np.array([IDX[l] for l in df.label]); p = np.array([IDX[l] for l in pred])
    gi = df.groupby("pair_id", sort=True).indices
    conf = np.zeros((len(gi), 4, 4)); soft = np.zeros(len(gi)); hard = np.zeros(len(gi)); rev = np.zeros(len(gi))
    for k, rows in enumerate(gi.values()):
        for r in rows:
            conf[k, y[r], p[r]] += 1
        if len(rows) == 2 and df.label.iloc[rows[0]] in REVERSIBLE_LABELS:
            a, b = rows
            rev[k] = 1
            soft[k] = pred[a] in REVERSIBLE_LABELS and pred[b] == reverse_label(pred[a])
            hard[k] = pred[a] == df.label.iloc[a] and pred[b] == df.label.iloc[b]
    return conf, soft, hard, rev


def _sdiv(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def _metrics(conf, soft, hard, rev):
    tp = np.einsum("bii->bi", conf); sup, prd = conf.sum(2), conf.sum(1)
    pr, rc = _sdiv(tp, prd), _sdiv(tp, sup)
    f1 = _sdiv(2 * pr * rc, pr + rc)
    return np.stack([_sdiv((sup * f1).sum(1), sup.sum(1)), _sdiv(soft, rev), _sdiv(hard, rev), f1[:, NEG]], axis=1)


def _point(st):
    c, s, h, r = st
    return _metrics(c.sum(0)[None], np.array([s.sum()]), np.array([h.sum()]), np.array([r.sum()]))[0]


# --------------------------------------------------------------------------- idea 1
def run_idea1(val, gold, P):
    """Ensamble de semillas contra la media de las semillas sueltas, con y sin simetrización."""
    ens = np.mean([P[s] for s in SEEDS], axis=0)
    SYS = {}
    for mode, fn in (("raw", lambda p: p), ("sym", lambda p: symmetrize(p, val))):
        SYS[f"semillas_{mode}"] = [fn(P[s]) for s in SEEDS]
        SYS[f"ensamble_{mode}"] = [fn(ens)]

    rows = []
    for name, plist in SYS.items():
        res = pd.DataFrame([official(val, gold, labels(p)) for p in plist])
        rows.append({"sistema": name, "n": len(plist), **res.mean().to_dict(),
                     "sd_F1_NEG": res["F1_NEG"].std(ddof=1) if len(plist) > 1 else np.nan})
    base = pd.DataFrame(rows).set_index("sistema")

    ST = {k: [group_stats(val, labels(p)) for p in v] for k, v in SYS.items()}
    for k in ST:   # el punto del bootstrap tiene que coincidir con el scorer oficial
        mine = np.mean([_point(x) for x in ST[k]], axis=0)
        assert np.allclose(mine, base.loc[k, ["WF1", "Soft", "Hard", "F1_NEG"]].values.astype(float), atol=1e-9), k

    n_pairs = val.pair_id.nunique()
    idx = np.random.default_rng(SEED).integers(0, n_pairs, size=(N_BOOT, n_pairs))

    def boot(k):
        outs = []
        for c, so, h, r in ST[k]:
            outs.append(np.concatenate([_metrics(c[idx[s:s + 500]].sum(1), so[idx[s:s + 500]].sum(1),
                                                 h[idx[s:s + 500]].sum(1), r[idx[s:s + 500]].sum(1))
                                        for s in range(0, N_BOOT, 500)]))
        return np.mean(outs, axis=0)

    brow = []
    for mode in ("raw", "sym"):
        a, b = f"ensamble_{mode}", f"semillas_{mode}"
        d = np.mean([_point(x) for x in ST[a]], axis=0) - np.mean([_point(x) for x in ST[b]], axis=0)
        db = boot(a) - boot(b)
        lo, hi = np.percentile(db, 2.5, axis=0), np.percentile(db, 97.5, axis=0)
        for m, name in enumerate(["Weighted F1", "SoftCons", "HardCons", "F1 NEGATIVE_OTHER"]):
            brow.append({"modo": mode, "métrica": name, "ensamble - semillas": d[m], "IC95 inf": lo[m],
                         "IC95 sup": hi[m], "excluye 0": "sí" if (lo[m] > 0 or hi[m] < 0) else "no"})
    return base, pd.DataFrame(brow), ens


# --------------------------------------------------------------------------- idea 2
def run_idea2_curve(val, gold, P, ens):
    """Métricas en función del sesgo b, aplicado DESPUÉS de simetrizar."""
    systems = {"semilla media (sim.)": [symmetrize(P[s], val) for s in SEEDS], "ensamble (sim.)": [symmetrize(ens, val)]}
    rows = []
    for name, probs in systems.items():
        for b in BIAS_GRID:
            rows.append({"sistema": name, "b": b, **mean_official(val, gold, probs, b).to_dict()})
    return pd.DataFrame(rows), systems


def choose_b(sub, gold, probs_sub):
    res = {b: mean_official(sub, gold, probs_sub, b) for b in BIAS_GRID}
    ref = res[0.0]
    ok = [b for b in BIAS_GRID if res[b]["Hard"] >= ref["Hard"] - TOL and res[b]["WF1"] >= ref["WF1"] - TOL]
    return float(max(ok, key=lambda b: (round(res[b]["F1_NEG"], 9), -abs(b)))) + 0.0


def run_idea2_cv(val, gold, systems):
    """Validación cruzada agrupada por pair_id: b se elige en los otros pliegues y se aplica al pliegue restante."""
    rng = np.random.default_rng(SEED)
    pids = np.array(sorted(val.pair_id.unique()), dtype=object)
    rng.shuffle(pids)
    fold_of = {p: i % N_FOLDS for i, p in enumerate(pids)}
    fold = val.pair_id.map(fold_of).values

    rows = []
    for name, probs in systems.items():
        preds = [np.empty(len(val), dtype=object) for _ in probs]
        chosen = []
        for f in range(N_FOLDS):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            sub = val.iloc[tr].reset_index(drop=True)
            b = choose_b(sub, gold, [p[tr] for p in probs])
            chosen.append(b)
            for k, p in enumerate(probs):
                preds[k][te] = labels(add_bias(p[te], b))
        after = pd.DataFrame([official(val, gold, p) for p in preds]).mean()
        before = mean_official(val, gold, probs, 0.0)
        rows.append({"sistema": name, "etapa": "sin sesgo (b = 0)", "b por pliegue": "", **before.to_dict()})
        rows.append({"sistema": name, "etapa": "con sesgo elegido por CV", "b por pliegue": str(chosen), **after.to_dict()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- script
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gold, val = load_val()
    P = load_probas(val)
    print(f"Validación: {len(val)} filas, {val.pair_id.nunique()} pair_id, semillas {SEEDS}\n")

    base, bt, ens = run_idea1(val, gold, P)
    print("== Idea 1: ensamble ('semillas_*' = media de las corridas sueltas) ==")
    print(base.round(3).to_string())
    print("\n== Ensamble contra la media de las semillas sueltas (bootstrap por pares) ==")
    print(bt.round(3).to_string(index=False))
    base.round(4).to_csv(OUT / "val_ensamble_sesgo_idea1.csv")
    bt.round(4).to_csv(OUT / "val_ensamble_sesgo_idea1_bootstrap.csv", index=False)

    curve, systems = run_idea2_curve(val, gold, P, ens)
    curve.round(4).to_csv(OUT / "val_ensamble_sesgo_idea2_curva.csv", index=False)
    print("\n== Idea 2: sesgo b sobre NEGATIVE_OTHER (b > 0 favorece esa clase; se aplica después de simetrizar) ==")
    print(curve[curve.b.isin([-0.6, -0.3, 0.0, 0.3, 0.6, 1.0])].round(3).to_string(index=False))

    cv = run_idea2_cv(val, gold, systems)
    cv.round(4).to_csv(OUT / "val_ensamble_sesgo_idea2_cv.csv", index=False)
    print("\n== Idea 2 con validación cruzada (estimación honesta de lo que aporta el sesgo) ==")
    print(cv.round(3).to_string(index=False))
    print("\nGuardado en", OUT)


if __name__ == "__main__":
    main()
