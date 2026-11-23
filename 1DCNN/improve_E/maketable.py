"""cnn-improve-2: merge table_cv5_e100.json + select_cv5.json + int8_size.json -> results/final_table.md"""
import json
from pathlib import Path
R = Path(__file__).resolve().parent / "results"
T = json.load(open(R / "table_cv5_e100.json"))
S = json.load(open(R / "select_cv5.json"))
I = json.load(open(R / "int8_size.json"))
if (R / "int8_size_k.json").exists():
    I.update(json.load(open(R / "int8_size_k.json")))
NONCAUSAL = {"C4_ref"}
KEYS = ("acc", "macro_f1", "macro_ppv", "se_N", "se_S", "se_V", "ppv_S", "ppv_V")
p = lambda x: f"{100*x:.2f}"
L = ["| variant | causal | params | int8 KB | OOF F1 | OOF PPV_S | OOF Se_S | dF1 seed (±sd) | dF1 ens | boot 95% CI | P>0 | folds+ |",
     "|" + "---|" * 12]
for v, t in T.items():
    s, i = S.get(v, {}), I.get(v, {})
    L.append(f"| {v} | {'no' if v in NONCAUSAL else 'yes'} | {i.get('params','?')} | "
             f"{i.get('tflite_bytes',0)/1024:.1f} | {p(t['oof_mean']['macro_f1'])} | {p(t['oof_mean']['ppv_S'])} | "
             f"{p(t['oof_mean']['se_S'])} | {100*s['dF1']:+.2f} ± {100*s['dF1_std']:.2f} | {100*s['dF1_ens']:+.2f} | "
             f"[{100*s['ci'][0]:+.1f}, {100*s['ci'][1]:+.1f}] | {s['p_pos']:.2f} | {s['folds_pos']}/5 |")
L += ["", "| variant | DS2 Acc | F1 | PREC | Se N | Se S | Se V | PPV S | PPV V | ens Acc | ens F1 | ens PREC | ens Se N | ens Se S | ens Se V | ens PPV S | ens PPV V |",
      "|" + "---|" * 17]
for v, t in T.items():
    m, sd, e = t["ds2_mean"], t["ds2_std"], t["ds2_ens"]
    L.append(f"| {v} | " + " | ".join(f"{100*m[k]:.2f} ± {100*sd[k]:.2f}" if k in ('acc', 'macro_f1', 'ppv_S') else p(m[k]) for k in KEYS)
             + " | " + " | ".join(p(e[k]) for k in KEYS) + " |")
L.append("| paper M6 | 98.18 | 92.17 | 92.44 | 99.10 | 81.60 | 95.00 | 82.68 | 95.63 | | | | | | | | |")
(R / "final_table.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
