"""improve_E variants (overrides on FZ = p1_faithful.yaml).

keys: data{before,after,leads}, rr[list of RR column names], s_tpl(sub|aami|rand),
      extra_filters, conv2, conv2_k, epochs, ckpts, lr_sched(cosine), ext[dbs],
      ext_classes, aug(warp|wander|warp+wander), nk
"""
from common import BASE_RR

CK_LONG = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150]

VARIANTS = {
    # baseline FZ; trained to 150 epochs with checkpoints (constant LR, so the
    # epoch-100 checkpoint IS the FZ model).  E10 uses the other checkpoints.
    "FZ": {"epochs": 150, "ckpts": CK_LONG},
    # E11 cosine LR over 100 epochs
    "COS": {"lr_sched": "cosine", "ckpts": [50, 100]},
    "COS150": {"lr_sched": "cosine", "epochs": 150, "ckpts": [100, 150]},
    # E3 S template
    "S_aami": {"s_tpl": "aami"},
    "S_rand": {"s_tpl": "rand"},
    # E4 RR features (causal)
    "RR_ratio": {"rr": BASE_RR + ["pre_post_ratio"]},
    "RR_prev": {"rr": BASE_RR + ["pre_prev_ratio"]},
    "RR_short": {"rr": BASE_RR + ["pre_short", "post_short"]},
    "RR_cv": {"rr": BASE_RR + ["local_cv"]},
    "RR_sofar": {"rr": BASE_RR + ["pre_sofar", "post_sofar"]},
    "RR_all": {"rr": BASE_RR + ["pre_post_ratio", "pre_prev_ratio", "pre_short", "post_short",
                                "local_cv"]},
    # C4 reference (NON-causal): global mean replaced by whole-record mean
    "C4_ref": {"rr": ["pre_loc", "pre_recfull", "post_loc", "post_recfull"]},
    # E5 inputs
    "W96": {"data": {"before": 48, "after": 48}},
    "W128": {"data": {"before": 64, "after": 64}},
    "WP96": {"data": {"before": 56, "after": 40}},
    "L2": {"data": {"leads": 2}},
    # E14 capacity
    "F16": {"extra_filters": 5},
    "F24": {"extra_filters": 13},
    "C2": {"conv2": 16, "conv2_k": 8},
    # E12 external S-rich data (train only)
    # all external S/V beats + 20k random external N beats per database
    "X_svdb": {"ext": ["svdb"], "ext_n_max": 20000},
    "X_incart": {"ext": ["incartdb"], "ext_n_max": 20000},
    "X_both": {"ext": ["svdb", "incartdb"], "ext_n_max": 20000},
    # E13 physiological augmentation (one augmented copy of every training beat)
    "A_warp": {"aug": "warp"},
    "A_wander": {"aug": "warp+wander"},
    # cnn-improve-2: combinations of the changes with positive DS1 cv5 OOF dF1 (seed-mean AND
    # 3-seed ensemble): X_both, L2, W128 (X_svdb is the subset of X_both)
    "K_XL": {"ext": ["svdb", "incartdb"], "ext_n_max": 20000, "data": {"leads": 2}},
    "K_XW": {"ext": ["svdb", "incartdb"], "ext_n_max": 20000, "data": {"before": 64, "after": 64}},
    "K_LW": {"data": {"before": 64, "after": 64, "leads": 2}},
    "K_XLW": {"ext": ["svdb", "incartdb"], "ext_n_max": 20000, "data": {"before": 64, "after": 64, "leads": 2}},
    # cnn-improve-2: FZ stopped at 80 epochs (E10: OOF-best epoch passing the bootstrap gate); saved models
    "FZ_E80": {"epochs": 80, "ckpts": [50, 70, 80]},
}
