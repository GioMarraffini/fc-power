"""Pair lists and test helpers shared by the per-cohort paired scripts."""
import json, math
import numpy as np
from scipy.stats import binomtest
from paths import REPO  # noqa: F401
from fcpower.readout import nadeau_bengio

OURS_FULL = ("CKA-big", "CKA-small"); PUB_FULL = ("Brain-Semantoks", "BrainMass")
OURS_WIN = ("CKA-big-144s", "CKA-small-144s"); PUB_WIN = ("BrainHarmonix", "BrainLM-111M", "Brain-JEPA", "BrainLM-650M", "Brain-Semantoks-160s")

def pair_list(avail):
    P = [("FC^0.35", "FC"), ("FC^0.35-144s", "FC-144s"), ("FC^0.35", "CKA-big"), ("FC^0.35", "CKA-small"), ("FC", "CKA-big"), ("FC", "CKA-small"),
         ("CKA-big", "CKA-small"), ("CKA-small-144s", "CKA-big-144s"), ("FC^0.35-144s", "CKA-small-144s"), ("FC^0.35-144s", "CKA-big-144s"),
         ("CKA-small-144s", "FC-144s"), ("CKA-big-144s", "FC-144s")]
    P += [(o, p) for o in OURS_FULL for p in PUB_FULL] + [(o, p) for o in OURS_WIN for p in PUB_WIN]
    return [(a, b) for a, b in P if a in avail and b in avail]

def nb_tests(per, ratio):
    res = {}
    for a, b in pair_list(set(per)):
        t, pv, delta = nadeau_bengio(per[a], per[b], n_test_over_train=ratio); wins = int((np.asarray(per[a]) > np.asarray(per[b])).sum())
        res[f"{a} vs {b}"] = {"delta": delta, "t": t, "p_NB": pv, "wins": wins, "n": len(per[a])}
        print(f"{a} vs {b}: delta={delta:+.4f} t={t:.2f} p_NB={pv:.4g} wins {wins}/{len(per[a])}", flush=True)
    return res

def mcnemar_tests(hits):
    """hits[name]: boolean per-scan vector on the same scans. Exact McNemar (binomial on discordant pairs)."""
    res = {}
    for a, b in pair_list(set(hits)):
        ha, hb = np.asarray(hits[a], bool), np.asarray(hits[b], bool)
        n01 = int((ha & ~hb).sum()); n10 = int((~ha & hb).sum())
        p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
        res[f"{a} vs {b}"] = {"delta": float(ha.mean() - hb.mean()), "a_only": n01, "b_only": n10, "p_mcnemar": float(p), "n": int(len(ha))}
        print(f"{a} vs {b}: delta={ha.mean()-hb.mean():+.4f} a_only={n01} b_only={n10} p={p:.4g}", flush=True)
    return res

def dump(path, obj):
    json.dump(obj, open(path, "w"), indent=1)
