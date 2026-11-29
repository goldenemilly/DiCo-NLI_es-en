"""Análisis en el dev (se ejecuta UNA vez, con el sistema ya fijado): reproduce métricas, bootstrap por pares,
F1 por clase, acierto con/sin inclusión léxica. Ejecutar desde dico-nli-en/:  python src/analisis_dev.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
NB = json.load(open(ROOT / "dico_nli_baseline.ipynb"))
# Reutiliza (sin copiarlos) los rasgos/baseline del notebook: celdas de configuración, datos, scorer, limpieza y simetrización
SRC = [1, 3, 5, 20, 22]
import io, contextlib, re
ns = {"__name__": "analisis", "tok": (lambda s: re.findall(r"\w+", s.lower()))}
with contextlib.redirect_stdout(io.StringIO()):
    for i in SRC:
        exec("".join(NB["cells"][i]["source"]), ns)
g = ns
LABELS, IDX, REV_PERM = g["LABELS"], g["IDX"], g["REV_PERM"]
dev, train, score, fit_predict = g["dev"], g["train"], g["score"], g["fit_predict"]
symmetrize, labels_from_proba, tok = g["symmetrize"], g["labels_from_proba"], g["tok"]
REVERSIBLE_LABELS, reverse_label = g["REVERSIBLE_LABELS"], g["reverse_label"]
short = ["EQUIV.", "FORWARD", "BACKWARD", "NEG_OTHER"]
BASE_C = 3.0            # <-- actualizar con la C elegida en validación (dico_nli_baseline.ipynb)
SEEDS = [13, 14, 15, 16, 17]
N_BOOT, SEED = 5000, 13
ENC = ROOT / "results" / "encoder"
OUT = ROOT / "results" / "compare"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- 1. Probabilidades ----------
P_base = fit_predict("lr", BASE_C, train, dev)
P = {"E1": [], "E3": []}
for cfg in P:
    for s in SEEDS:
        run = ENC / f"final_{cfg.lower()}_s{s}"
        ep = json.load(open(run / "log.json"))
        assert ep["args"]["final"] and ep["args"]["seed"] == s and len(ep["epochs"]) == 3
        pr = np.load(run / "dev_proba_epoch3.npy")
        assert pr.shape == (len(dev), 4)
        # el CSV de predicciones del run coincide con el argmax de la época 3
        csv = pd.read_csv(run / "dev_predictions_raw.csv")
        assert (csv.instance_id.values == dev.instance_id.values).all(), "orden de instancias distinto"
        assert (csv.label.values == np.array(labels_from_proba(pr))).all()
        P[cfg].append(pr)

# sistemas: nombre -> lista de matrices de probabilidad (una por semilla); el baseline es determinista
SYS = {
    "Baseline": [P_base],
    "Baseline + sim.": [symmetrize(P_base, dev)],
    "E1": P["E1"],
    "E2 (E1 + sim.)": [symmetrize(p, dev) for p in P["E1"]],
    "E3": P["E3"],
    "E4 (E3 + sim.)": [symmetrize(p, dev) for p in P["E3"]],
}
PRED = {k: [np.array(labels_from_proba(p)) for p in v] for k, v in SYS.items()}

# ---------- 2. Verificación contra el log de Colab y el scorer oficial ----------
chk = []
for cfg, raw_name, sym_name in (("E1", "E1", "E2 (E1 + sim.)"), ("E3", "E3", "E4 (E3 + sim.)")):
    for k, s in enumerate(SEEDS):
        log = json.load(open(ENC / f"final_{cfg.lower()}_s{s}" / "log.json"))["epochs"][2]
        for name, key in ((raw_name, "raw"), (sym_name, "sym")):
            r = score(dev, PRED[name][k])
            assert abs(r.weighted_f1 - log[key]["wf1"]) < 1e-9 and abs(r.hard_cons - log[key]["hard"]) < 1e-9 \
                and abs(r.soft_cons - log[key]["soft"]) < 1e-9, (cfg, s, key)
            chk.append(1)
print(f"[OK] {len(chk)} resultados reproducen exactamente el log.json de Colab con el scorer oficial.")

# ---------- 3. Métricas por semilla y media ----------
rows = []
for name, preds in PRED.items():
    rs = [score(dev, p) for p in preds]
    m = np.array([[r.weighted_f1, r.soft_cons, r.hard_cons] for r in rs])
    rows.append({"sistema": name, "n_semillas": len(rs),
                 "WF1": m[:, 0].mean(), "WF1 sd": m[:, 0].std(ddof=1) if len(rs) > 1 else np.nan,
                 "SoftCons": m[:, 1].mean(), "Soft sd": m[:, 1].std(ddof=1) if len(rs) > 1 else np.nan,
                 "HardCons": m[:, 2].mean(), "Hard sd": m[:, 2].std(ddof=1) if len(rs) > 1 else np.nan})
tab = pd.DataFrame(rows).set_index("sistema")
print("\n== Métricas en dev (media y desviación entre semillas; baseline determinista) ==")
print(tab.round(3).to_string())
tab.round(4).to_csv(OUT / "dev_metrics.csv")

# ---------- 4. Bootstrap por pares (promedio sobre semillas) ----------
groups = dev.groupby("pair_id").indices
GIDS = list(groups)
Gn = len(GIDS)
y_idx = np.array([IDX[l] for l in dev.label])
labels_arr = dev.label.values


def group_stats(pred):
    p = np.array([IDX[l] for l in pred])
    conf = np.zeros((Gn, 4, 4)); soft = np.zeros(Gn); hard = np.zeros(Gn); rev = np.zeros(Gn)
    for k, gid in enumerate(GIDS):
        rws = groups[gid]
        for r in rws:
            conf[k, y_idx[r], p[r]] += 1
        if len(rws) == 2 and labels_arr[rws[0]] in REVERSIBLE_LABELS:
            a, b = rws
            rev[k] = 1
            soft[k] = pred[a] in REVERSIBLE_LABELS and pred[b] == reverse_label(pred[a])
            hard[k] = pred[a] == labels_arr[a] and pred[b] == labels_arr[b]
    return conf, soft, hard, rev


def sdiv(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def metrics_from_sums(conf, soft, hard, rev):
    tp = np.einsum("bii->bi", conf)
    support, predicted = conf.sum(2), conf.sum(1)
    prec, rec = sdiv(tp, predicted), sdiv(tp, support)
    f1 = sdiv(2 * prec * rec, prec + rec)
    wf1 = sdiv((support * f1).sum(1), support.sum(1))
    return np.stack([wf1, sdiv(soft, rev), sdiv(hard, rev)], axis=1)


STATS = {k: [group_stats(p) for p in v] for k, v in PRED.items()}
idx = np.random.default_rng(SEED).integers(0, Gn, size=(N_BOOT, Gn))


def boot_mean(name, idx_chunk):
    """Métricas (B,3) promediadas sobre las semillas del sistema, con el mismo remuestreo de pares."""
    outs = []
    for conf, soft, hard, rev in STATS[name]:
        outs.append(metrics_from_sums(conf[idx_chunk].sum(1), soft[idx_chunk].sum(1),
                                      hard[idx_chunk].sum(1), rev[idx_chunk].sum(1)))
    return np.mean(outs, axis=0)


def point_mean(name):
    return np.mean([metrics_from_sums(c.sum(0)[None], np.array([s.sum()]), np.array([h.sum()]),
                                      np.array([r.sum()]))[0] for c, s, h, r in STATS[name]], axis=0)


BOOT = {}
for name in STATS:
    BOOT[name] = np.concatenate([boot_mean(name, idx[s:s + 500]) for s in range(0, N_BOOT, 500)])
for name in STATS:      # el punto del bootstrap reproduce la media del scorer oficial
    assert np.allclose(point_mean(name), tab.loc[name, ["WF1", "SoftCons", "HardCons"]].values.astype(float), atol=1e-9)

COMPARISONS = [("E2 (E1 + sim.)", "Baseline + sim."), ("E1", "Baseline"),
               ("E3", "E1"), ("E4 (E3 + sim.)", "E2 (E1 + sim.)"),
               ("E2 (E1 + sim.)", "E1"), ("Baseline + sim.", "Baseline")]
METRICS = ["Weighted F1", "SoftCons", "HardCons"]
brow = []
for a, b in COMPARISONS:
    d = point_mean(a) - point_mean(b)
    db = BOOT[a] - BOOT[b]
    lo, hi = np.percentile(db, 2.5, axis=0), np.percentile(db, 97.5, axis=0)
    for m in range(3):
        brow.append({"A": a, "B": b, "métrica": METRICS[m], "A - B": d[m], "IC95% inf.": lo[m],
                     "IC95% sup.": hi[m], "excluye 0": "sí" if (lo[m] > 0 or hi[m] < 0) else "no"})
boot_t = pd.DataFrame(brow)
print(f"\n== Diferencias con IC95% (bootstrap de {Gn} pares, {N_BOOT} remuestreos; media sobre semillas) ==")
print(boot_t.round(3).to_string(index=False))
boot_t.round(4).to_csv(OUT / "dev_bootstrap.csv", index=False)

# ---------- 5. F1 por clase ----------
def per_class_f1(preds):
    out = []
    for p in preds:
        r = score(dev, p)
        out.append([r.classification.per_label[l].f1 for l in LABELS])
    return np.mean(out, axis=0)


f1t = pd.DataFrame({n: per_class_f1(PRED[n]) for n in ("Baseline", "E1", "Baseline + sim.", "E2 (E1 + sim.)")}, index=short)
print("\n== F1 por clase en dev (media sobre semillas) ==")
print(f1t.round(3).to_string())
f1t.round(4).to_csv(OUT / "dev_f1_por_clase.csv")

# ---------- 6. Acierto con / sin inclusión léxica ----------
inc = np.array([set(tok(a)) < set(tok(b)) or set(tok(b)) < set(tok(a)) for a, b in zip(dev.text1, dev.text2)])
acc = {}
for n in ("Baseline", "E1", "Baseline + sim.", "E2 (E1 + sim.)"):
    acc[n] = {f"con inclusión (n={inc.sum()})": np.mean([(p[inc] == labels_arr[inc]).mean() for p in PRED[n]]),
              f"sin inclusión (n={(~inc).sum()})": np.mean([(p[~inc] == labels_arr[~inc]).mean() for p in PRED[n]])}
acct = pd.DataFrame(acc)
print("\n== Acierto por tipo de par en dev ==")
print(acct.round(3).to_string())
acct.round(4).to_csv(OUT / "dev_acierto_inclusion.csv")

# ---------- 7. Matriz de confusión de E2 (suma de semillas / nº semillas) ----------
cm = np.zeros((4, 4))
for p in PRED["E2 (E1 + sim.)"]:
    for a, b in zip(y_idx, [IDX[x] for x in p]):
        cm[a, b] += 1
cm /= len(SEEDS)
cmt = pd.DataFrame(cm, index=[f"gold {s}" for s in short], columns=[f"pred {s}" for s in short])
print("\n== Matriz de confusión de E2 en dev (promedio sobre semillas) ==")
print(cmt.round(1).to_string())
cmt.round(2).to_csv(OUT / "dev_confusion_E2.csv")

np.save(OUT / "dev_E2_votes.npy", np.stack([np.array([IDX[x] for x in p]) for p in PRED["E2 (E1 + sim.)"]]))
print("\nGuardado en", OUT)
