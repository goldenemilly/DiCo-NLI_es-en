"""Resume el barrido de lr (E1) y lambda (E3) en validación, a partir de los log.json ya guardados.
No entrena nada: solo lee results/encoder/gpu_e*_s*/log.json (época 3) y escribe dos CSV en results/compare/.
Ejecutar desde dico-nli-es/:   python src/resumen_barrido.py
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path.cwd()
ENC = ROOT / "results" / "encoder"
OUT = ROOT / "results" / "compare"
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for f in sorted(ENC.glob("gpu_e*_s*/log.json")):
    m = re.match(r"gpu_(e1_lr[\de\-\.]+|e3_lam[\d\.]+)_s(\d+)$", f.parent.name)
    if not m:
        continue
    ep3 = [e for e in json.load(open(f))["epochs"] if e["epoch"] == 3]
    if not ep3:
        continue                                     # corrida incompleta
    e = ep3[0]
    rows.append({"config": m.group(1), "seed": int(m.group(2)),
                 "WF1_raw": e["raw"]["wf1"], "Soft_raw": e["raw"]["soft"], "Hard_raw": e["raw"]["hard"],
                 "WF1_sym": e["sym"]["wf1"], "Soft_sym": e["sym"]["soft"], "Hard_sym": e["sym"]["hard"]})

if not rows:
    raise SystemExit(f"No encontré corridas en {ENC}. Ejecuta desde dico-nli-es/ y revisa results/encoder/.")

runs = pd.DataFrame(rows)
cols = ["WF1_raw", "Soft_raw", "Hard_raw", "WF1_sym", "Soft_sym", "Hard_sym"]
runs.round(4).to_csv(OUT / "val_sweep_por_corrida.csv", index=False)

summ = runs.groupby("config")[cols].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ.insert(0, "n_semillas", runs.groupby("config").size())
summ.round(4).to_csv(OUT / "val_sweep_summary.csv")

pd.set_option("display.width", 200)
print(f"{len(runs)} corridas leídas.\n")
print(summ.round(3).to_string())
print("\nGuardado en", OUT)
