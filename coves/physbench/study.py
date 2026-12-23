"""Train every arm and score it beside untrained rules on held-out spoof families.

Protocol: no vessel is in both training and test. Every spoof draw is independent across seeds,
splits and families. Each arm sees 8,000 genuine windows and one spoof of each. ``oracle`` trains
on the held-out families themselves and gives a lower bound on how detectable they are. ``LR_*`` and ``TREE_*`` are
a logistic regression and boosted trees on the simple rules, trained on the same spoofs as the
network of the same name.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from coves.first.learned_detector import DETECTORS, _standardize
from coves.eval.external_baselines import tie_aware_auc
from coves.eval.generalization import vessel_disjoint_split
from coves.physbench.features import artifact_rules, detector_input, simple_rules
from coves.physbench.spoofs import (
    ABRUPT, FAMILY_ID, HAND, HELD_OUT, NEW_ABRUPT, OUTSIDE, TRAIN_SMOOTH, make_spoofs, velocity,
)
from coves.physbench.trees import train_trees
from coves.physbench.windows import passes_filter

ARMS = {"B": HAND, "B2": ABRUPT, "C": TRAIN_SMOOTH, "D": (*HAND, *TRAIN_SMOOTH), "white": ("white",),
        "oracle": HELD_OUT}
DETECTORS_USED = ("", "LR_", "TREE_")
JOINT_ARM = {"E": (*ABRUPT, *TRAIN_SMOOTH)}               # abrupt and smooth spoofs together, added last
NEW_STEPS, NEW_RAMP = NEW_ABRUPT[:2], NEW_ABRUPT[2:]      # one-fix edges, and a step reached over 2 to 5 fixes
MAIN_BUDGET, BUDGETS = 2.0, (0.5, 1.0, 2.0, 4.0)
TRAIN_SPLIT, TEST_SPLIT = 0, 1


def load_pool(paths) -> tuple[np.ndarray, np.ndarray]:
    parts = [np.load(p) for p in paths]
    w, ids = np.concatenate([p["windows"] for p in parts]), np.concatenate([p["mmsi"] for p in parts])
    ok = passes_filter(w)                              # caches may predate the current filter
    return w[ok], ids[ok]


def pairs(windows, families, key, budget=None):
    """Genuine windows, then one spoof of each. Windows without a valid spoof leave both classes."""
    spoofed, kept, names = make_spoofs(windows, families, key, budget)
    x = np.concatenate([windows[kept], spoofed[kept]])
    return x, np.repeat([0, 1], int(kept.sum())), float(kept.mean()), names[kept]


def train_network(x, y, seed, arch="cnn", epochs=60, batch=256, lr=1e-3):
    """Returns a scoring function and the loss of each epoch."""
    torch.manual_seed(seed)
    xn, mean, std = _standardize(torch.from_numpy(detector_input(x)))
    t = torch.from_numpy(y).float()
    model = DETECTORS[arch](in_ch=xn.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce, losses = nn.BCEWithLogitsLoss(), []
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(xn)).split(batch):
            opt.zero_grad()
            loss = bce(model(xn[idx]), t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(xn))
    model.eval()

    @torch.no_grad()
    def score(w):
        z = (torch.from_numpy(detector_input(w)) - mean) / std
        return torch.cat([model(b) for b in z.split(1024)]).numpy()
    return score, losses


def rule_matrix(w) -> torch.Tensor:
    return torch.from_numpy(np.log1p(np.stack(list(simple_rules(w).values()), 1))).float()


def train_logistic(x, y):
    """Logistic regression on log(1 + rule), fitted by L-BFGS with a small ridge penalty."""
    f, t = rule_matrix(x), torch.from_numpy(y).float()
    mean, std = f.mean(0), f.std(0).clamp_min(1e-6)
    f = (f - mean) / std
    wb = torch.zeros(f.shape[1] + 1, requires_grad=True)
    opt = torch.optim.LBFGS([wb], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(f @ wb[:-1] + wb[-1], t)
        loss = loss + 1e-4 * wb[:-1].pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    wb = wb.detach()
    return lambda w: ((rule_matrix(w) - mean) / std @ wb[:-1] + wb[-1]).numpy()


def tpr_at_fpr(scores, y, fpr=0.01) -> float:
    """Share of spoofs above the score that only ``fpr`` of genuine windows exceed."""
    return float((scores[y == 1] > np.quantile(scores[y == 0], 1 - fpr)).mean())


def test_cells(abrupt: bool = False, new_abrupt: bool = False) -> list[tuple[str, str, float]]:
    """(cell name, family, budget) of every test. ``abrupt`` adds the abrupt mechanisms as test
    families at every budget, and ``new_abrupt`` adds abrupt shapes that no arm trains on. Their
    draws have their own seeds, so the other cells do not change."""
    cells = [(f"unseen:{f}@{b:g}", f, b) for b in BUDGETS for f in HELD_OUT]
    cells += [(f"train:{f}@2", f, 2.0) for f in TRAIN_SMOOTH] + [(f"hand:{f}", f, 2.0) for f in HAND] \
        + [(f"outside:{f}", f, 2.0) for f in OUTSIDE]
    cells += [(f"abrupt:{f}@{b:g}", f, b) for b in BUDGETS for f in ABRUPT] if abrupt else []
    return cells + ([(f"newabrupt:{f}@{b:g}", f, b) for b in BUDGETS for f in NEW_ABRUPT] if new_abrupt else [])


test_cells.__test__ = False


def unseen_mean(table: dict, name: str, i: int, budget: float) -> float:
    return float(np.mean([table[f"unseen:{f}@{budget:g}"][name][i] for f in HELD_OUT]))


def new_vessel_windows(test_pool, mmsi) -> np.ndarray:
    return test_pool[0][~np.isin(test_pool[1], mmsi)]


def draw_split(windows, mmsi, n_train, n_val, seed, new=None) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers of the training windows, and the test windows, for one seed. The test windows
    come from ``new`` when it is given, and otherwise from vessels outside the training set."""
    if new is None:
        tr, va = vessel_disjoint_split(torch.from_numpy(mmsi), n_train, n_val, seed=seed)
        return tr.numpy(), windows[va.numpy()]
    if len(new) < n_val or len(windows) < n_train:
        raise ValueError(f"{len(new)} test windows from new vessels, {len(windows)} training windows")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    tr = rng.choice(len(windows), n_train, replace=False)
    return tr, new[rng.choice(len(new), n_val, replace=False)]


def run_study(windows, mmsi, n_train=8000, n_val=2048, seeds=(0, 1, 2, 3, 4), arch="cnn",
              epochs=60, arms=None, test_pool=None, abrupt_tests=False, new_abrupt_tests=False,
              joint_arm=False) -> dict:
    """Train and test every arm. With ``test_pool`` (windows, mmsi) the arms train on ``windows``
    and are tested on the vessels of ``test_pool`` that never appear in ``mmsi``."""
    arms = {**(arms or ARMS), **(JOINT_ARM if joint_arm else {})}
    new = None if test_pool is None else new_vessel_windows(test_pool, mmsi)
    auc, tpr, kept, losses, peak = {}, {}, {}, {a: [] for a in arms}, {}
    for s in seeds:
        tr, val = draw_split(windows, mmsi, n_train, n_val, s, new)
        train = windows[tr]
        scorers = {}
        for k, (a, fams) in enumerate(arms.items()):
            x, y, share, _ = pairs(train, fams, (s, TRAIN_SPLIT, k))
            kept.setdefault(f"train:{a}", []).append(share)
            scorers[a], h = train_network(x, y, s, arch, epochs)
            losses[a].append(h)
            scorers[f"LR_{a}"] = train_logistic(x, y)
            scorers[f"TREE_{a}"] = train_trees(rule_matrix(x).numpy(), y, seed=s)
        for cell, fam, b in test_cells(abrupt_tests, new_abrupt_tests):
            x, y, share, _ = pairs(val, (fam,), (s, TEST_SPLIT, FAMILY_ID[fam], int(10 * b)), b)
            kept.setdefault(cell, []).append(share)
            half = len(x) // 2
            added = np.linalg.norm(velocity(x[half:]) - velocity(x[:half]), axis=-1).max(1)
            peak.setdefault(cell, []).append([float(q) for q in np.quantile(added, (0.05, 0.25, 0.5, 0.95))])
            rules = rule_matrix(x).numpy()
            scores = {n: f(rules) if n.startswith("TREE_") else f(x) for n, f in scorers.items()}
            scores.update({f"rule:{n}": v for n, v in simple_rules(x).items()})
            scores.update({f"artifact:{n}": v for n, v in artifact_rules(x).items()})
            for n, v in scores.items():
                auc.setdefault(cell, {}).setdefault(n, []).append(tie_aware_auc(v, y))
                tpr.setdefault(cell, {}).setdefault(n, []).append(tpr_at_fpr(v, y))
    names = list(auc[test_cells()[0][0]])
    ids = range(len(seeds))

    def group_mean(group, families):
        return {f"{b:g}": {n: [float(np.mean([auc[f"{group}:{f}@{b:g}"][n][i] for f in families])) for i in ids]
                           for n in names} for b in BUDGETS}
    return {
        "families": list(auc), "unseen_names": [f"unseen:{f}@{MAIN_BUDGET:g}" for f in HELD_OUT],
        "score_names": names, "auc_per_seed": auc, "tpr_per_seed": tpr,
        "per_seed_unseen": {n: [unseen_mean(auc, n, i, MAIN_BUDGET) for i in ids] for n in names},
        "tpr_unseen": {n: [unseen_mean(tpr, n, i, MAIN_BUDGET) for i in ids] for n in names},
        "unseen_by_budget": {f"{b:g}": {n: [unseen_mean(auc, n, i, b) for i in ids] for n in names}
                             for b in BUDGETS},
        "unseen_headline": {n: float(np.mean([unseen_mean(auc, n, i, MAIN_BUDGET) for i in ids]))
                            for n in names},
        "unseen_without_dogleg": {n: [float(np.mean([auc[f"unseen:{f}@{MAIN_BUDGET:g}"][n][i] for f in HELD_OUT
                                                     if f != "dogleg"])) for i in ids] for n in names},
        "abrupt_by_budget": group_mean("abrupt", ABRUPT) if abrupt_tests else None,
        "new_steps_by_budget": group_mean("newabrupt", NEW_STEPS) if new_abrupt_tests else None,
        "new_ramp_by_budget": group_mean("newabrupt", NEW_RAMP) if new_abrupt_tests else None,
        "kept_share": kept, "train_loss": losses, "added_peak_quantiles": peak,
        "config": {"n_train": n_train, "n_val": n_val, "seeds": list(seeds), "arch": arch,
                   "epochs": epochs, "main_budget": MAIN_BUDGET, "pool_n": len(windows),
                   "vessels": int(len(np.unique(mmsi))),
                   "new_vessel_windows": None if new is None else len(new)}}


def paired(res: dict, a: str, b: str, key: str = "per_seed_unseen") -> dict:
    """Mean paired difference a - b over seeds, with a 95% t interval and the seeds above zero."""
    d = np.subtract(res[key][a], res[key][b])
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else float("nan")
    return {"mean": float(d.mean()), "low": float(d.mean() - half), "high": float(d.mean() + half),
            "positive": int((d > 0).sum()), "n": len(d)}


def best_rule(res: dict) -> str:
    """The untrained rule with the highest held-out mean. Chosen on the test set, in its favour.

    Rules are read in one direction, higher meaning more suspicious. ``worst_flipped`` in the table
    shows whether any rule would do better with its sign turned around.
    """
    return max((n for n in res["score_names"] if n.startswith("rule:")), key=res["unseen_headline"].get)


def format_study(res: dict) -> str:
    rule = best_rule(res)
    cols = [d + a for d in DETECTORS_USED for a in ("B", "B2", "C", "D", "white", "oracle")
            if d + a in res["score_names"]] + [rule]
    lines = [f"Held-out families at a peak added velocity of {MAIN_BUDGET:g} knots. {res['config']}", "",
             "| test | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]

    def row(label, d):
        return f"| {label} | " + " | ".join(f"{np.mean(d[c]):.3f}" for c in cols) + " |"
    lines += [row(f, res["auc_per_seed"][f]) for f in res["families"]
              if "@2" in f or f.startswith(("hand", "outside"))]
    lines += [row(f"UNSEEN mean, {b} kn", d) for b, d in res["unseen_by_budget"].items()]
    lines.append(row("UNSEEN mean without dogleg, 2 kn", res["unseen_without_dogleg"]))
    lines.append(row("UNSEEN TPR at 1% FPR", res["tpr_unseen"]))
    art = {n: res["unseen_headline"][n] for n in res["score_names"] if n.startswith("artifact:")}
    lines += ["", "Artifact rules, unseen mean: " + ", ".join(f"{n[9:]} {v:.3f}" for n, v in art.items())]
    lines += ["Untrained rules, unseen mean: " + ", ".join(
        f"{n[5:]} {res['unseen_headline'][n]:.3f}" for n in res["score_names"] if n.startswith("rule:")), ""]
    flipped = max((1 - res["unseen_headline"][n], n[5:]) for n in res["score_names"] if n.startswith("rule:"))
    lines.append(f"worst_flipped: {flipped[1]} would score {flipped[0]:.3f} with its sign turned around")
    comparisons = [(d + "C", d + b) for d in DETECTORS_USED for b in ("B2", "white", "B")]
    comparisons += [(d + "D", d + "B2") for d in DETECTORS_USED]
    comparisons += [(d + a, rule) for d in DETECTORS_USED for a in "CD"] + [("C", "LR_C"), ("C", "TREE_C"), ("D", "C"), ("TREE_D", "TREE_C")]
    for a, b in comparisons:
        if a in cols and b in cols:
            p = paired(res, a, b)
            lines.append(f"{a} - {b}: {p['mean']:+.3f} (95% CI {p['low']:+.3f} to {p['high']:+.3f}), "
                         f"{p['positive']}/{p['n']} seeds positive")
    return "\n".join(lines)
