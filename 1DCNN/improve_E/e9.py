"""
E9: probability averaging of the FZ CNN with the conv-BiLSTM + RR model (LSTM/).

Weight w in P = (1-w) P_CNN + w P_LSTM is chosen on DS1 records 115/207/220/223,
which neither the CNN used here (FZ trained on DS1 minus those records, split
'lstmho') nor the LSTM 'heldout' models were trained on.
LIMITATION: the LSTM heldout models used those same 4 records for early
stopping / checkpoint selection (val macro F1), so their val probabilities are
optimistic, which biases w towards the LSTM.  DS2 = test only.

DS2 is then scored with (a) FZ(all DS1) + LSTM refit(all DS1, 13 epochs) and
(b) the held-out pair (FZ lstmho + LSTM heldout).

  ../../.venv/bin/python e9.py [--cnn FZ]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import ROOT, RES, RUNS, LSTM_VAL, metrics, build_cache, mit_records  # noqa: E402

LR = ROOT / "LSTM"
AAMI3 = {**{k: 0 for k in "NLRej"}, **{k: 1 for k in "AaJS"}, "V": 2, "E": 2}
KEYS = ("acc", "macro_f1", "macro_ppv", "se_N", "se_S", "se_V", "ppv_S", "ppv_V")


def row(m):
    return " | ".join(f"{100*m[k]:.2f}" for k in KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", default="FZ")
    a = ap.parse_args()
    ds1, ds2 = mit_records()
    W = np.load(LR / "data" / "windows720.npz")
    sym, rec, rs = W["symbols"], W["record_ids"], W["r_samples"]
    y_all = np.array([AAMI3.get(str(s), -1) for s in sym])
    lab = y_all >= 0
    tr = np.where(lab & np.isin(rec, ds1))[0]
    te = np.where(lab & np.isin(rec, ds2))[0]
    va = tr[np.isin(rec[tr], LSTM_VAL)]
    D = build_cache({"before": 32, "after": 32, "leads": 1, "db": "mitdb"})
    key = {(r, int(x)): i for i, (r, x) in enumerate(zip(D["rec"], D["r128"]))}

    def to_cache(ix):
        return np.array([key[(str(rec[i]), int(np.round(rs[i] * 128.0 / 360.0)))] for i in ix])

    c_te, c_va = to_cache(te), to_cache(va)
    assert (D["y"][c_te] == y_all[te]).all() and (D["y"][c_va] == y_all[va]).all()

    def lstm(tag, what):
        out = []
        for s in range(5):
            f = LR / "runs" / tag / f"seed{s}" / f"{what}_probs.npy"
            if f.exists():
                out.append(np.load(f))
        return out

    L_va = lstm("aami3_ds1ds2_heldout_convrr", "val")
    L_te_ho = lstm("aami3_ds1ds2_heldout_convrr", "test")
    L_te_rf = lstm("aami3_ds1ds2_refit_convrr_e13", "test")

    def cnn(split, rows):
        out = []
        for s in range(10):
            f = RUNS / a.cnn / f"{split}_s{s}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            pos = {int(i): j for j, i in enumerate(z["idx"])}
            out.append(z["p100"][[pos[int(r)] for r in rows]])
        return out

    C_va = cnn("lstmho", c_va)
    C_te_ho = cnn("lstmho", c_te)
    C_te_full = cnn("full", c_te)
    yv, yt = D["y"][c_va].astype(int), D["y"][c_te].astype(int)
    pv_c, pv_l = np.mean(C_va, 0), np.mean(L_va, 0)
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    res = [(w, metrics(yv, ((1 - w) * pv_c + w * pv_l).argmax(1))) for w in grid]
    w_best = max(res, key=lambda t: (t[1]["macro_f1"], -t[0]))[0]
    L = [f"# E9: CNN ({a.cnn}) + LSTM+RR probability averaging\n",
         f"Weight chosen on DS1 records {LSTM_VAL} (CNN trained without them: {len(C_va)} seeds; "
         f"LSTM heldout models: {len(L_va)} seeds). **Limitation:** the LSTM used these records for "
         "early stopping, so its val probabilities are optimistic.\n",
         f"Chosen w_LSTM = **{w_best}** (val macro F1).\n",
         "| w_LSTM | val Acc | F1 | PREC | Se N | Se S | Se V | PPV S | PPV V |", "|" + "---|" * 9]
    for w, m in res:
        if abs((w * 100) % 10) < 1e-6 or w == w_best:
            L.append(f"| {w} | {row(m)} |")

    def score(Cs, Ls, w):
        ens = metrics(yt, ((1 - w) * np.mean(Cs, 0) + w * np.mean(Ls, 0)).argmax(1))
        n = min(len(Cs), len(Ls))
        per = [metrics(yt, ((1 - w) * Cs[i] + w * Ls[i]).argmax(1)) for i in range(n)]
        mean = {k: float(np.mean([m[k] for m in per])) for k in KEYS}
        return mean, ens

    L += ["\n## DS2 (test only)\n", "| model | Acc | F1 | PREC | Se N | Se S | Se V | PPV S | PPV V |",
          "|" + "---|" * 9]
    out = {"w": float(w_best)}
    for name, Cs, Ls in (("full: FZ(all DS1) + LSTM refit", C_te_full, L_te_rf),
                         ("held-out pair: FZ lstmho + LSTM heldout", C_te_ho, L_te_ho)):
        for w, lab_ in ((0.0, "CNN only"), (1.0, "LSTM only"), (w_best, f"w={w_best}")):
            mean, ens = score(Cs, Ls, w)
            L.append(f"| {name}, {lab_}, mean of seed pairs | {row(mean)} |")
            L.append(f"| {name}, {lab_}, ensemble | {row(ens)} |")
            out[f"{name}|{lab_}"] = {"mean": mean, "ens": {k: ens[k] for k in KEYS}}
    (RES / "E9_lstm_ensemble.md").write_text("\n".join(L) + "\n")
    (RES / "E9_lstm_ensemble.json").write_text(json.dumps(out, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
