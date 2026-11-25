# %% [markdown]
# ## report.py: results/results_summary.md from the saved stage outputs
#
# Every number for our models is read from files the stages computed; the only
# typed-in numbers are the literature rows (Farag 2023 Table 4, "reported, not
# reproduced") and paper3's p1_best result "as given" (configs/p1_best.yaml).

# %%
import json
from pathlib import Path

import numpy as np

from .paths import ROOT, results_dir

COLS = ["macro_f1_nsv", "se_S", "ppv_S", "se_V", "ppv_V", "accuracy"]
HEAD = "| row | macro-F1 (N,S,V) | Se_S | PPV_S | Se_V | PPV_V | plain acc | params | INT8 size |\n|---|---|---|---|---|---|---|---|---|"


def _j(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def _ms(ev, key="mean_std"):
    """'mean ± std' cells from an evaluate() block."""
    m = ev[key]
    return [f"{m[c][0]:.2f} ± {m[c][1]:.2f}" for c in COLS]


def _ens(ev):
    e = ev["ens"]
    return [f"{100 * e[c]:.2f}" for c in COLS]


def _single(m):
    return [f"{100 * m[c]:.2f}" for c in COLS]


def _row(name, cells, params="", size=""):
    return f"| {name} | " + " | ".join(cells) + f" | {params} | {size} |"


def write_report(cfg: dict) -> Path:
    rd = results_dir(cfg)
    b = _j(rd / "baseline.json")
    d = _j(rd / "distill.json")
    q = _j(rd / "quantize.json")
    e = _j(rd / "ensemble.json")
    ti = _j(rd / "teacher" / "teacher_index.json") or {}
    teachers = {t: _j(rd / "teacher" / f"teacher_{t}.json") for t in ti}
    k = int(cfg["task"]["classes"])
    L = [f"# paper12 results ({k}-class N,S,V{',F' if k >= 4 else ''}{',Q' if k == 5 else ''})", "",
         "Protocol all_ds1: students and teachers train on all 22 DS1 records; every choice (teacher gate, "
         "T_cal, KD grid, ensemble weight, logit offsets, thresholds) is made on patient-grouped "
         f"{cfg['protocol']['cv_folds']}-fold CV over DS1 (out-of-fold = held-out patients). DS2 is "
         "evaluated once per frozen configuration. Mean ± std over seeds; 'ens' = logit-averaged seeds.", "",
         "plain acc = 1 - e. micro-F1 equals plain accuracy (asserted in code). The 'predict all N' "
         f"baseline on DS2 is {100 * b['S0_ds2']['ens']['majority_acc']:.2f} %." if b else "", ""]

    # ---------------- main DS2 table
    L += ["## DS2 (inter-patient test), 3-class N/S/V", "", HEAD]
    L.append(_row("Farag 2023 Model 6 (reported, not reproduced)", ["92.17", "81.6", "82.7", "95.0", "n/a", "98.18 (avg acc)"], "1,267", "~7 KB"))
    L.append(_row("paper3 p1_best (as given, 5 seeds)", ["90.27 ± 0.77", "81.2", "75.0", "94.9", "n/a", "97.63 ± 0.25"], "1,267", "10.6 KB"))
    if b:
        L.append(_row(f"S0 = paper3 p1_best re-run here ({b['S0_ds2']['n_seeds']} seeds)", _ms(b["S0_ds2"]), "1,267",
                      _size(q, "S0")))
        L.append(_row("S0 ensemble", _ens(b["S0_ds2"])))
        L.append(_row("KD pipeline check: Distiller with alpha = 0", _ms(b["KD_alpha0_ds2"]), "1,267"))
    for t, tj in teachers.items():
        if tj and "ds2" in tj:
            L.append(_row(f"Teacher {t} (fp32, {len(tj['seeds'])}-seed ensemble)", _ens(tj["ds2"]),
                          f"{(tj.get('card') or {}).get('params') or ''}"))
    if e and e.get("available") and "ens_ds2" in e:
        L.append(_row(f"Teacher ResNet+LSTM ensemble (w = {e['w']}, {e['combine']})", _single(e["ens_ds2"])))
    if d:
        for s, f in d["finals"].items():
            c = f["cell"]
            L.append(_row(f"KD student, source {s} (T={c['T']}, alpha={c['alpha']}, fp32)", _ms(f["ds2"]), "1,267"))
        fr = d["frozen"]
        L.append(_row(f"KD final + logit offsets (fp32; offsets {np.round(d['offsets']['kd'], 2).tolist()})",
                      _ms(d["offsets"]["kd_ds2"]), "1,267"))
        L.append(_row(f"S0 + logit offsets (fp32; {np.round(d['offsets']['s0'], 2).tolist()})",
                      _ms(d["offsets"]["s0_ds2"]), "1,267"))
    if q:
        for tag, g in q["groups"].items():
            nm = "S0" if tag == "S0" else "KD final"
            L.append(_row(f"{nm} INT8 PTQ", _ms(g["ptq_ds2"]), "1,267", _size(q, tag)))
            if "qat_ds2" in g:
                L.append(_row(f"{nm} INT8 KD-QAT" if nm != "S0" else "S0 INT8 QAT", _ms(g["qat_ds2"]), "1,267",
                              _size(q, tag, "qat_bytes")))
            if "ptq_ds2_offsets" in g:
                L.append(_row(f"{nm} INT8 PTQ + logit offsets", _ms(g["ptq_ds2_offsets"]), "1,267", _size(q, tag)))
    L.append("")

    # ---------------- significance
    if d and b:
        fr = d["frozen"]
        f = d["finals"].get(fr["source"])
        if f:
            bs, bm = f["bootstrap_ens_vs_S0"], f["bootstrap_seedmean_vs_S0"]
            sig = bm["ci_lo"] > 0 or bm["ci_hi"] < 0
            L += ["## Is KD better than S0? (paired bootstrap over the 22 DS2 records, "
                  f"{bm['n']} resamples)", "",
                  f"- Frozen KD cell: source **{fr['source']}**, T = {fr['T']}, alpha = {fr['alpha']} "
                  f"(best DS1-OOF macro-F1 of the grid, seeds {d['seeds_grid']}).",
                  f"- Mean over seeds of (KD_i - S0_i): {bm['diff']:+.2f} points, 95 % CI [{bm['ci_lo']:+.2f}, "
                  f"{bm['ci_hi']:+.2f}], P(diff > 0) = {bm['p_gt0']:.2f}.",
                  f"- {len(d['seeds_final'])}-seed ensembles (KD ens - S0 ens): {bs['diff']:+.2f}, 95 % CI "
                  f"[{bs['ci_lo']:+.2f}, {bs['ci_hi']:+.2f}].",
                  f"- Verdict: {'significant' if sig else '**no significant gain**'} at 95 % "
                  "(the CI over patients " + ("excludes" if sig else "includes") + " 0).", ""]

    # ---------------- DS1 OOF table
    L += ["## DS1 out-of-fold (patient-wise CV; the numbers every choice was made on)", "", HEAD]
    if b:
        L.append(_row("S0 (OOF, 10 seeds)", _ms(b["S0_oof"]), "1,267"))
    for t, tj in teachers.items():
        if tj:
            L.append(_row(f"Teacher {t} (per-seed mean)", _ms(tj["oof"])))
            L.append(_row(f"Teacher {t} (seed ensemble)", _ens(tj["oof"])))
    if e and e.get("available"):
        L.append(_row("paper7 LSTM (its own CV OOF)", _single(e["paper7_oof"])))
        L.append(_row("Teacher ResNet+LSTM", _single(e["ens_oof"])))
    if d:
        L.append(_row(f"KD frozen cell (OOF, seeds {d['seeds_grid']})", _ms(d["offsets"]["kd_oof_without"]), "1,267"))
        L.append(_row("KD frozen cell + offsets (OOF; offsets fitted on these beats)", _ms(d["offsets"]["kd_oof_with"]), "1,267"))
    L.append("")

    # ---------------- gates
    L += ["## Teacher gate (OOF macro-F1 must beat S0 by >= 1.0 point; Se_S and PPV_S not both lower)", ""]
    for t, tj in teachers.items():
        if tj and tj.get("gate_line"):
            L.append(f"- {tj['gate_line']}")
    if e and e.get("gate_line"):
        L.append(f"- {e['gate_line']}")
    L.append("")
    for t, tj in teachers.items():
        if tj:
            c = tj["calib_oof"]
            s = tj.get("summary") or {}
            L.append(f"- {t}: T_cal {tj['T_cal']:.3f}; OOF ECE {c['ece_before']:.4f} -> {c['ece_after']:.4f}, NLL "
                     f"{c['nll_before']:.4f} -> {c['nll_after']:.4f}; E* {s.get('E_star')} (fold best epochs "
                     f"{s.get('fold_best_epochs')})")
    L.append("")

    # ---------------- KD grid
    if d:
        L += ["## KD grid (student CV over DS1, OOF macro-F1 N,S,V, mean of seeds "
              f"{d['seeds_grid']}); S0 on the same seeds: {d['s0_oof_grid_seeds']:.2f}", "",
              "| source | T | alpha | OOF macro-F1 | OOF Se_S | OOF PPV_S |", "|---|---|---|---|---|---|"]
        for r in sorted(d["grid"].values(), key=lambda r: -r["oof_macro_f1"]):
            L.append(f"| {r['source']} | {r['T']} | {r['alpha']} | {r['oof_macro_f1']:.2f} | {r['oof_se_S']:.2f} | "
                     f"{r['oof_ppv_S']:.2f} |")
        L.append("")
        if d.get("size_ablation"):
            L += ["## Teacher-size ablation (same T, alpha; resnet_oof source)", "",
                  "| teacher | params | teacher OOF F1 | student OOF F1 | student DS2 F1 |", "|---|---|---|---|---|"]
            for s, r in d["size_ablation"].items():
                L.append(f"| {s} | {r['teacher_params']} | {r['teacher_oof_f1']:.2f} | "
                         f"{r['student_oof']['macro_f1_nsv'][0]:.2f} ± {r['student_oof']['macro_f1_nsv'][1]:.2f} | "
                         f"{r['student_ds2']['macro_f1_nsv'][0]:.2f} ± {r['student_ds2']['macro_f1_nsv'][1]:.2f} |")
            L += ["", "![teacher size](figures/teacher_size.png)", ""]

    # ---------------- quantisation
    if q:
        L += ["## INT8 and ESP32 fit check", ""]
        for tag, g in q["groups"].items():
            L.append(f"- {tag}: PTQ drop on DS2 {g['ptq_drop_ds2']:+.2f} macro-F1 points "
                     f"(target <= {cfg['quantize']['max_int8_drop']}).")
        fc = q.get("fit_check", {})
        L.append(f"- Fit check (deploy seed 0): {json.dumps(fc)}")
        io = q["io_vs_paper3"]
        L.append(f"- Input quantisation KD vs paper3 deployed: ECG {io['kd']['ecg_scale']:.6g}/{io['kd']['ecg_zp']} vs "
                 f"{io['paper3_deployed']['ecg_scale']}/{io['paper3_deployed']['ecg_zp']}; RR {io['kd']['rr_scale']:.6g}/"
                 f"{io['kd']['rr_zp']} vs {io['paper3_deployed']['rr_scale']}/{io['paper3_deployed']['rr_zp']} -> "
                 f"{'CHANGED: update the firmware constants (deploy/model_kd_meta.h)' if io['changed'] else 'unchanged'}.")
        L.append("")

    # ---------------- binary
    for bdef in ("aami", "raw"):
        bj = _j(rd / f"binary_{bdef}.json")
        if not bj:
            continue
        L += [f"## Binary Normal vs Arrhythmia ({bdef}), DS2, threshold fitted on DS1 OOF", "",
              "| model | thr | acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | ROC-AUC | PR-AUC | F1 arr @0.5 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in bj.items():
            if not isinstance(r, dict) or "ds2" not in r:
                continue
            m = r["ds2"]
            c = lambda kk: f"{m[kk][0]:.2f}" if kk in m else ""
            f05 = r.get("ds2_at_0.5", {}).get("f1_arr", [np.nan])[0]
            L.append(f"| {name} | {r['threshold']:.2f} | {c('accuracy')} | {c('sensitivity')} | {c('ppv')} | "
                     f"{c('f1_arr')} | {c('specificity')} | {c('macro_f1')} | {c('roc_auc')} | {c('pr_auc')} | {f05:.2f} |")
        L.append("")

    # ---------------- other class counts
    for kk in (4, 5):
        sub = ROOT / cfg["output"]["results_dir"] / f"mc{kk}"
        bb, dd = _j(sub / "baseline.json"), _j(sub / "distill.json")
        if bb:
            L += [f"## {kk}-class (results/mc{kk})", "", HEAD.replace("macro-F1 (N,S,V)", "macro-F1 (N,S,V)")]
            L.append(_row("S0", _ms(bb["S0_ds2"])))
            if dd:
                for s, f in dd["finals"].items():
                    L.append(_row(f"KD {s}", _ms(f["ds2"])))
            L.append(f"\nmacro-F1 over all {kk} classes: S0 {bb['S0_ds2']['mean_std']['macro_f1_all'][0]:.2f}"
                     + (f", KD {list(dd['finals'].values())[0]['ds2']['mean_std']['macro_f1_all'][0]:.2f}" if dd else "") + "\n")
    out = rd / "results_summary.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")
    return out


def _size(q, tag, key="ptq_bytes"):
    if not q:
        return ""
    v = [r.get(key) for r in q.get("per_seed", []) if r["tag"] == tag and r.get(key)]
    return f"{np.mean(v) / 1024:.1f} KB" if v else ""
