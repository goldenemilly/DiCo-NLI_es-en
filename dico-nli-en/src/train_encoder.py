"""Fine-tuning de un encoder para DiCo-NLI (pista de inglés (Track 1)). Funciona en CPU y, si hay, en GPU (CUDA).

Ubicación: dico-nli-en/src/train_encoder.py   (se ejecuta desde la carpeta dico-nli-en/)

Antes de usarlo hay que haber ejecutado el notebook una vez, porque este script
lee la partición de validación data/splits/val_pair_ids.csv.

Modos
  --dry-run          Comprueba datos, partición, lotes y scorer SIN torch ni transformers.
  --time-steps N     Mide N pasos de entrenamiento, estima el tiempo de una época y sale.
  (por defecto)      Entrena en train_fit y evalúa en validación al final de cada época
                     (con y sin simetrización, con el scorer oficial). NO toca el dev.
  --final            Entrena con todo el train limpio (train_fit + val) y evalúa en el dev UNA vez.
                     Usar solo con la configuración ya elegida en validación.

Pérdida de consistencia (--lambda-cons > 0)
  Los lotes se arman con pares completos (las dos direcciones juntas). Además de la entropía
  cruzada se añade una KL simétrica entre p(x) y Rev(p(x_rev)), donde Rev intercambia las
  columnas FORWARD y BACKWARD. Con --lambda-cons 0 es el entrenamiento estándar (E1).
"""
import argparse
import json
import os
import random
import sys
import time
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

LABELS = list(ALL_LABELS)
IDX = {l: i for i, l in enumerate(LABELS)}
# Permutación de columnas del operador Rev (NEGATIVE_OTHER y EQUIVALENCE se quedan igual).
REV_PERM = [IDX[reverse_label(l)] if l in REVERSIBLE_LABELS else IDX[l] for l in LABELS]


# --------------------------------------------------------------------------- datos
def load_data():
    for p in (TRAIN_CSV, DEV_CSV):
        if not p.exists():
            raise SystemExit(f"No encuentro {p}. Ejecuta el script desde la carpeta dico-nli-en/.")
    if not VAL_IDS.exists():
        raise SystemExit(f"No encuentro {VAL_IDS}.\nEjecuta primero el notebook dico_nli_baseline.ipynb (genera la partición).")

    train = pd.read_csv(TRAIN_CSV)
    dev = pd.read_csv(DEV_CSV)
    gold = {}
    for p in (TRAIN_CSV, DEV_CSV):
        gold.update(validate_reference_records(read_reference_file(p)))

    # Misma higiene que el notebook: se descartan del train los pares completos que repiten texto del dev.
    dev_texts = {(a.lower(), b.lower()) for a, b in zip(dev.text1, dev.text2)}
    hit = [(a.lower(), b.lower()) in dev_texts for a, b in zip(train.text1, train.text2)]
    train = train[~train.pair_id.isin(set(train.pair_id[hit]))].reset_index(drop=True)

    val_ids = set(pd.read_csv(VAL_IDS).pair_id)
    val = train[train.pair_id.isin(val_ids)].reset_index(drop=True)
    train_fit = train[~train.pair_id.isin(val_ids)].reset_index(drop=True)
    assert not set(train_fit.pair_id) & set(val.pair_id)
    assert not set(val.pair_id) & set(dev.pair_id)
    return gold, train, train_fit, val, dev


def score(gold, df, pred, max_pair_errors=50):
    g = validate_reference_records([gold[i] for i in df.instance_id])
    return compute_evaluation(g, dict(zip(df.instance_id, pred)), max_pair_errors=max_pair_errors)


def fmt(r):
    return (f"WF1={r.weighted_f1:.3f}  SoftCons={r.soft_cons:.3f}  HardCons={r.hard_cons:.3f}  "
            f"(macroF1={r.classification.macro_f1:.3f})")


def labels_from_proba(P):
    return [LABELS[k] for k in P.argmax(1)]


def symmetrize(P, df):
    """p_sim(x) = 0.5 * [p(x) + Rev(p(x_rev))] para los pares de dos instancias (mismo pair_id)."""
    P2 = P.copy()
    d = df.reset_index(drop=True)
    for _, g in d.groupby("pair_id"):
        if len(g) == 2:
            i, j = g.index
            P2[i] = 0.5 * (P[i] + P[j][REV_PERM])
            P2[j] = 0.5 * (P[j] + P[i][REV_PERM])
    return P2


def make_batches(df, batch_size, rng):
    """Lotes de ~batch_size instancias que mantienen juntas las dos direcciones de cada par."""
    groups = list(df.groupby("pair_id", sort=False).indices.values())
    batches, cur = [], []
    for g in rng.permutation(len(groups)):
        cur.extend(groups[g].tolist())
        if len(cur) >= batch_size:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)
    return batches


def pair_index(pair_ids, batch):
    """Posiciones locales (a, b) de las dos direcciones de cada par completo dentro del lote."""
    seen = {}
    for k, pos in enumerate(batch):
        seen.setdefault(pair_ids[pos], []).append(k)
    pairs = [v for v in seen.values() if len(v) == 2]
    return [v[0] for v in pairs], [v[1] for v in pairs]


# --------------------------------------------------------------------------- dry run
def dry_run(args, gold, train, train_fit, val, dev):
    rng = np.random.default_rng(args.seed)
    print("\n== DRY RUN (sin torch) ==")
    print(f"train limpio: {len(train)} | train_fit: {len(train_fit)} | val: {len(val)} | dev: {len(dev)}")
    fit_df = train if args.final else train_fit
    batches = make_batches(fit_df, args.batch_size, rng)
    sizes = [len(b) for b in batches]
    print(f"lotes por época: {len(batches)} | tamaño medio {np.mean(sizes):.1f} (mín {min(sizes)}, máx {max(sizes)})")

    pids = fit_df.pair_id.values
    total_pairs = 0
    for b in batches:
        a, c = pair_index(pids, b)
        total_pairs += len(a)
        for x, y in zip(a, c):                       # las dos direcciones deben ser del mismo pair_id
            assert pids[b[x]] == pids[b[y]] and x != y
    print(f"pares completos emparejados en los lotes: {total_pairs} "
          f"(esperado: {int((fit_df.groupby('pair_id').size() == 2).sum())})")

    # Cableado del scorer y de la simetrización con probabilidades aleatorias.
    P = rng.dirichlet(np.ones(4), size=len(val))
    r0 = score(gold, val, labels_from_proba(P))
    r1 = score(gold, val, labels_from_proba(symmetrize(P, val)))
    print("val, probabilidades aleatorias sin simetrizar:", fmt(r0))
    print("val, probabilidades aleatorias simetrizadas:  ", fmt(r1))
    print("\nTodo bien. Siguiente paso: python src/train_encoder.py --time-steps 30")


# --------------------------------------------------------------------------- entrenamiento
def run(args, gold, train, train_fit, val, dev):
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    from transformers import __version__ as tf_version

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)          # no hace nada si no hay GPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        device_name = "Apple Silicon GPU (MPS)"
    else:
        device = torch.device("cpu")
        torch.set_num_threads(args.threads)
        device_name = f"CPU ({torch.get_num_threads()} hilos)"
    rng = np.random.default_rng(args.seed)

    if args.final:
        fit_df, eval_df, eval_name = train, dev, "dev"
    else:
        fit_df, eval_df, eval_name = train_fit, val, "val"
    print(f"\nEntrena con {len(fit_df)} instancias ({'train completo' if args.final else 'train_fit'}); "
          f"evalúa en {eval_name} ({len(eval_df)}). Dispositivo: {device_name}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id=IDX)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Modelo: {args.model} ({n_params:.0f} M de parámetros)")

    def encode(df, idx):
        return tok(df.text1.iloc[idx].tolist(), df.text2.iloc[idx].tolist(),
                   truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to(device)

    rev_perm = torch.tensor(REV_PERM).to(device)
    steps_per_epoch = len(make_batches(fit_df, args.batch_size, np.random.default_rng(0)))
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    pids = fit_df.pair_id.values
    y_all = torch.tensor([IDX[l] for l in fit_df.label])

    def predict_proba(df):
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(df), 64):
                idx = list(range(s, min(s + 64, len(df))))
                out.append(torch.softmax(model(**encode(df, idx)).logits, -1).cpu().numpy())
        return np.concatenate(out)

    def train_step(batch):
        model.train()
        logits = model(**encode(fit_df, batch)).logits
        loss = ce = F.cross_entropy(logits, y_all[batch].to(device))
        cons = torch.zeros(())
        if args.lambda_cons > 0:
            a, b = pair_index(pids, batch)
            if a:
                lp = F.log_softmax(logits[a], -1)
                lq = F.log_softmax(logits[b], -1)[:, rev_perm]       # Rev(p(x_rev))
                p, q = lp.exp(), lq.exp()
                kl_pq = (p * (lp - lq)).sum(-1)
                kl_qp = (q * (lq - lp)).sum(-1)
                cons = 0.5 * (kl_pq + kl_qp).mean()
                loss = ce + args.lambda_cons * cons
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        return ce.item(), float(cons)

    # ---- modo medición de tiempo
    if args.time_steps:
        batches = make_batches(fit_df, args.batch_size, rng)[: args.time_steps]
        times = []
        for k, b in enumerate(batches):
            t0 = time.time()
            train_step(b)
            times.append(time.time() - t0)
            if k < 3 or (k + 1) % 10 == 0:
                print(f"  paso {k + 1}/{len(batches)}: {times[-1]:.2f} s")
        per_step = float(np.mean(times[1:])) if len(times) > 1 else times[0]   # el 1.º incluye arranque
        print(f"\nTiempo medio por paso (sin el primero): {per_step:.2f} s")
        print(f"Pasos por época: {steps_per_epoch}  ->  época estimada: {per_step * steps_per_epoch / 60:.1f} min")
        print(f"Con {args.epochs} épocas: {per_step * total_steps / 60:.1f} min por entrenamiento")
        return

    # ---- entrenamiento completo
    tag = args.tag or f"{Path(args.model).name}_lam{args.lambda_cons}_s{args.seed}" + ("_final" if args.final else "")
    out_dir = Path(args.results_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(args), "epochs": [],
           "entorno": {"dispositivo": device_name, "torch": torch.__version__, "transformers": tf_version}}

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        batches = make_batches(fit_df, args.batch_size, rng)
        ce_s, cons_s = [], []
        for k, b in enumerate(batches):
            ce, cons = train_step(b)
            ce_s.append(ce); cons_s.append(cons)
            if (k + 1) % 25 == 0:
                el = time.time() - t0
                print(f"  época {ep} paso {k + 1}/{len(batches)} | CE={np.mean(ce_s[-25:]):.3f} "
                      f"cons={np.mean(cons_s[-25:]):.3f} | {el / 60:.1f} min")
        train_time = time.time() - t0

        P = predict_proba(eval_df)
        np.save(out_dir / f"{eval_name}_proba_epoch{ep}.npy", P)
        r_raw = score(gold, eval_df, labels_from_proba(P))
        r_sym = score(gold, eval_df, labels_from_proba(symmetrize(P, eval_df)))
        print(f"\n[época {ep}] {train_time / 60:.1f} min | CE={np.mean(ce_s):.3f} cons={np.mean(cons_s):.3f}")
        print(f"   {eval_name} sin simetrizar: {fmt(r_raw)}")
        print(f"   {eval_name} simetrizado:    {fmt(r_sym)}\n")
        log["epochs"].append({
            "epoch": ep, "train_minutes": train_time / 60, "ce": float(np.mean(ce_s)), "cons": float(np.mean(cons_s)),
            "raw": {"wf1": r_raw.weighted_f1, "soft": r_raw.soft_cons, "hard": r_raw.hard_cons},
            "sym": {"wf1": r_sym.weighted_f1, "soft": r_sym.soft_cons, "hard": r_sym.hard_cons}})
        json.dump(log, open(out_dir / "log.json", "w"), indent=2)

    if args.final:
        for name, pred in (("raw", labels_from_proba(P)), ("sym", labels_from_proba(symmetrize(P, eval_df)))):
            pd.DataFrame({"instance_id": eval_df.instance_id, "label": pred}).to_csv(
                out_dir / f"dev_predictions_{name}.csv", index=False)
        print("Predicciones del dev guardadas en", out_dir)
    else:
        best_raw = max(log["epochs"], key=lambda e: (e["raw"]["hard"], e["raw"]["wf1"]))
        best_sym = max(log["epochs"], key=lambda e: (e["sym"]["hard"], e["sym"]["wf1"]))
        print(f"Mejor época por HardCons sin simetrizar (criterio para elegir lr y lambda): {best_raw['epoch']}")
        print(f"Mejor época por HardCons simetrizado: {best_sym['epoch']} "
              "(las diferencias entre épocas vecinas suelen ser ruido)")
    print("Resultados en", out_dir)


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="bert-base-cased",
                    help="checkpoint de Hugging Face (por defecto BERT base cased; alternativa: roberta-base)")
    ap.add_argument("--max-len", type=int, default=48, help="máx. de subpalabras del par (el relleno es dinámico)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lambda-cons", type=float, default=0.0, help="peso de la pérdida de consistencia (0 = apagada)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--tag", default=None, help="nombre de la carpeta de resultados")
    ap.add_argument("--results-dir", default=str(ROOT / "results" / "encoder"),
                    help="carpeta donde se guardan los resultados (en Colab, una carpeta de Drive)")
    ap.add_argument("--time-steps", type=int, default=0, help="medir N pasos y salir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--final", action="store_true", help="entrena con todo el train y evalúa en el dev (una vez)")
    return ap.parse_args()


def main():
    args = parse()
    gold, train, train_fit, val, dev = load_data()
    if args.dry_run:
        dry_run(args, gold, train, train_fit, val, dev)
    else:
        run(args, gold, train, train_fit, val, dev)


if __name__ == "__main__":
    main()
