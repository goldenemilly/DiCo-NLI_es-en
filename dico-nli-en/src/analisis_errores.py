"""Análisis de errores de E2 (BERT + simetrización) en el dev. Ejecutar desde dico-nli-en/ después de analisis_dev.py:
    python src/analisis_errores.py
Error estable = la instancia falla en >= 3 de las 5 semillas (la etiqueta predicha es la más votada entre las que fallan).
La categoría léxica es una regla automática y reproducible; las observaciones cualitativas se redactan leyendo el CSV.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "results" / "compare"
L = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
SHORT = {"EQUIVALENCE": "EQUIV", "FORWARD_ENTAILMENT": "FWD", "BACKWARD_ENTAILMENT": "BWD", "NEGATIVE_OTHER": "NEG"}

dev = pd.read_csv(ROOT / "data" / "dico_nli_dev_track1_reference.csv")
V = np.load(OUT / "dev_E2_votes.npy")                    # (5 semillas, 660)
y = np.array([L.index(l) for l in dev.label])
n_err = (V != y).sum(0)
base = pd.read_csv(ROOT / "results" / "dev_predictions_baseline.csv")
assert (base.instance_id.values == dev.instance_id.values).all()

STOP = set("the a an of in to for with on at by from as into like through after over between out against during without before under around among and or but not is are was were be been being have has had do does did will would could should may might must this that these those his her its their our your my".split())
tok = lambda s: re.findall(r"\w+", s.lower())


def stem(w):
    w = re.sub(r"ies$", "y", w)
    w = re.sub(r"(es|s)$", "", w)
    return w[:6]


def content(s):
    return {stem(w) for w in tok(s) if w not in STOP}


def lexical_type(t1, t2):
    c1, c2 = content(t1), content(t2)
    if re.search(r"\d", t1 + t2):
        return "cifras"
    if c1 == c2:
        return "mismo contenido (artículo/número/orden)"
    if c1 < c2 or c2 < c1:
        return "una frase añade contenido"
    if c1 & c2:
        return "solape parcial"
    return "sin solape léxico"


mask = n_err >= 3
E = dev[mask].copy().reset_index(drop=True)
idx = np.where(mask)[0]
E["n_semillas_fallan"] = n_err[mask]
E["pred_E2"] = [L[np.bincount(V[:, i][V[:, i] != y[i]], minlength=4).argmax()] for i in idx]
E["pred_baseline"] = base.label.values[idx]
E["tipo_léxico"] = [lexical_type(a, b) for a, b in zip(E.text1, E.text2)]
E["confusión"] = [f"{SHORT[g]}→{SHORT[p]}" for g, p in zip(E.label, E.pred_E2)]
E["baseline_también_falla"] = E.pred_baseline != E.label
E["par_con_ambos_errores"] = E.groupby("pair_id").instance_id.transform("count") == 2
E["origen"] = np.where(E.instance_id.str.endswith(("__flipped", "__reverse")), "flipped", "original")

print(f"Errores estables: {len(E)} de {len(dev)} instancias ({len(E)/len(dev):.1%}); "
      f"{(n_err >= 1).sum()} fallan en al menos 1 semilla; {(n_err == 5).sum()} en las 5.")
print("Distribución de n_semillas_fallan (0..5):", np.bincount(n_err, minlength=6).tolist())

print("\n== Confusión (gold→pred) ==")
print(E.confusión.value_counts().to_string())
print("\n== Confusión × tipo léxico ==")
ct = pd.crosstab(E.confusión, E.tipo_léxico, margins=True)
print(ct.to_string())

# tasa de error por tipo léxico sobre TODO el dev (para saber qué tipo es difícil y no solo frecuente)
dev["tipo_léxico"] = [lexical_type(a, b) for a, b in zip(dev.text1, dev.text2)]
dev["error_estable"] = mask
rate = dev.groupby("tipo_léxico").agg(n=("error_estable", "size"), errores=("error_estable", "sum"))
rate["tasa"] = rate.errores / rate.n
print("\n== Tasa de error estable por tipo léxico (todo el dev) ==")
print(rate.round(3).to_string())
rate_g = dev.groupby("label").agg(n=("error_estable", "size"), errores=("error_estable", "sum"))
rate_g["tasa"] = rate_g.errores / rate_g.n
print("\n== Tasa de error estable por etiqueta gold ==")
print(rate_g.round(3).to_string())

# tipo léxico × etiqueta gold en todo el dev (contexto)
print("\n== Etiqueta gold por tipo léxico (todo el dev) ==")
print(pd.crosstab(dev.tipo_léxico, dev.label).to_string())

print("\n== ¿El baseline también falla en estos errores? ==")
print(E.baseline_también_falla.value_counts().to_string())

# errores simétricos en pares reversibles: ¿el modelo falla en ambas direcciones igual?
rev = E[E.label.isin(["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"])]
print("\nErrores de pares reversibles con ambas instancias falladas:",
      int(rev.groupby("pair_id").size().eq(2).sum()), "pares;",
      "con solo una:", int(rev.groupby("pair_id").size().eq(1).sum()))

# Errores de NEGATIVE_OTHER: todas las instancias negativas son 'original' en el dev?
print("\nInstancias NEGATIVE_OTHER del dev por origen:",
      dev[dev.label == "NEGATIVE_OTHER"].instance_id.str.extract(r"__(original|flipped|forward|reverse)$")[0].value_counts().to_dict())

E.drop(columns=["reverse_pair_id"], errors="ignore").to_csv(OUT / "dev_errors_E2_categorizados.csv", index=False)

# Muestra reproducible de 100 errores estratificada por confusión para lectura/anotación manual
rng = np.random.default_rng(13)
share = (E.confusión.value_counts(normalize=True) * 100).round().astype(int)
parts = []
for c, k in share.items():
    sub = E[E.confusión == c]
    parts.append(sub.sample(min(len(sub), max(k, 1)), random_state=13))
S = pd.concat(parts)
S = S.sample(min(100, len(S)), random_state=13) if len(S) > 100 else S
S[["instance_id", "text1", "text2", "label", "pred_E2", "confusión", "tipo_léxico", "n_semillas_fallan"]] \
    .assign(categoria_manual="", comentario="").to_csv(OUT / "dev_errors_E2_muestra100_para_anotar.csv", index=False)
print(f"\nMuestra para anotación manual: {len(S)} errores -> dev_errors_E2_muestra100_para_anotar.csv")
