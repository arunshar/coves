"""Study of the first benchmark: train on one kind of spoof and test on others.

Arm A is the untrained residual of a kinematic model. Arm B trains on the hand-coded spoofs, arm C on the
smooth spoofs and arm D on a mix. The headline is the mean AUC over three held-out kinds of spoof. The table
also gives the increase of the residual that each kind of spoof causes.
"""
from __future__ import annotations

import numpy as np
import torch

from coves.data.datapipes.ais_cache import load_ais_cache, load_ais_caches
from coves.first.augmentation_baselines import (
    AdversarialArm, SmoothNoiseArm, budget_enforced_spoof_random, jitter_spoof_random,
    over_budget_spoof_random, with_curation_renorm,
)
from coves.first.boundary_deception import (
    boundary_spoof_fixed_difficulty, boundary_spoof_random, motion_residual_increment,
    make_family_spoof, make_single_mechanism_spoof, spoof_detour, spoof_oscillation,
    spoof_subtle_teleport, union_spoof_random,
)
from coves.first.deception import anomaly_score_motion, random_spoof
from coves.first.learned_detector import make_pairs, train_detector
from coves.eval.evaluate import roc_auc
from coves.models.kinematic import MotionResidual


# ---------------------------------------------------------------------------
# Test-family registry
# ---------------------------------------------------------------------------

def build_families(unseen_difficulty: float = 0.5,
                   sweep: tuple[float, ...] = (0.2, 0.8)) -> tuple[dict, list]:
    """Return (families, unseen_names).

    families maps a label -> a ``(traj, seed) -> (spoofed, mode)`` spoof source.
    unseen_names lists the held-out families used for the generalization headline.
    """
    families = {
        # in-distribution references (each arm's own training family)
        "handcoded[B-train]": random_spoof,
        "boundary_rand[C-train]": boundary_spoof_random,
        # held-out, unseen by BOTH learned arms
        "unseen:subtle_teleport": make_family_spoof(spoof_subtle_teleport, unseen_difficulty),
        "unseen:detour": make_family_spoof(spoof_detour, unseen_difficulty),
        "unseen:oscillation": make_family_spoof(spoof_oscillation, unseen_difficulty),
    }
    unseen_names = ["unseen:subtle_teleport", "unseen:detour", "unseen:oscillation"]
    # a difficulty sweep on one unseen family to expose where each arm breaks down
    for d in sweep:
        families[f"unseen:subtle_teleport@d{d:g}"] = make_family_spoof(spoof_subtle_teleport, d)
    return families, unseen_names


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------

def _motion_scorer():
    motion = MotionResidual()

    def _score(x: torch.Tensor) -> np.ndarray:
        return anomaly_score_motion(motion, x).cpu().numpy()

    return _score


def _detector_scorer(model, mean: torch.Tensor, std: torch.Tensor, device: str):
    model.eval()

    @torch.no_grad()
    def _score(x: torch.Tensor) -> np.ndarray:
        xn = ((x - mean.cpu()) / std.cpu()).to(device)
        return torch.sigmoid(model(xn)).cpu().numpy()

    return _score


# ---------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------

def default_arms() -> dict:
    """The standard A/B/C/D registry. A=motion is added separately (training-free)."""
    return {"B": None, "C": boundary_spoof_random, "D": union_spoof_random}


def vessel_disjoint_split(groups: torch.Tensor, n_train: int, n_val: int,
                          seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Window indices for train and val such that no vessel appears in both.

    Vessels are shuffled and split by their share of n_train to n_val, and then windows are
    drawn at random within each side. Raises if either side has too few windows.
    """
    g = torch.Generator().manual_seed(seed)
    vessels, inverse, counts = torch.unique(groups, return_inverse=True, return_counts=True)
    order = torch.randperm(len(vessels), generator=g)
    cum = counts[order].cumsum(0)
    cut = int((cum <= groups.shape[0] * n_train / (n_train + n_val)).sum())
    is_train = torch.zeros(len(vessels), dtype=torch.bool)
    is_train[order[:cut]] = True
    mask = is_train[inverse]
    sides = []
    for idx, n in ((mask.nonzero()[:, 0], n_train), ((~mask).nonzero()[:, 0], n_val)):
        if len(idx) < n:
            raise ValueError(f"vessel split leaves {len(idx)} windows, but {n} are needed")
        sides.append(idx[torch.randperm(len(idx), generator=g)[:n]])
    return sides[0], sides[1]


def run_abc_study(pool: torch.Tensor, n_train: int = 2000, n_val: int = 512,
                  seeds: tuple[int, ...] = (0, 1, 2, 3, 4), device: str = "cpu",
                  unseen_difficulty: float = 0.5,
                  sweep: tuple[float, ...] = (0.2, 0.8),
                  arms: dict | None = None,
                  val_pool: torch.Tensor | None = None,
                  groups: torch.Tensor | None = None,
                  renormalize: bool = False, arch: str = "cnn") -> dict:
    """Run the generalization study on a trajectory pool ``(N, T, 5)``.

    ``arms`` maps an arm name to its learned-detector spoof source (``None`` = hand-coded
    ``random_spoof``); the training-free motion arm "A" is always included. Default arms are
    B (hand-coded), C (smooth boundary), D (union). For each seed: split disjoint train/val,
    train every learned arm, score all arms on every test family, and record each seed's mean
    AUC over the unseen families (so the cross-arm deltas can be paired per seed). Aggregate
    mean +/- std over seeds. Returns a structured result dict.

    An arm may also be an object with ``fit(train, seed) -> spoof source``. ``groups`` gives a
    vessel id per window and makes the train/val split vessel-disjoint. ``renormalize`` applies
    curation's position normalisation again after every spoof. ``arch`` picks the detector.
    """
    pool = pool.to(torch.float32)
    if val_pool is not None:
        val_pool = val_pool.to(torch.float32)
    if groups is not None and val_pool is not None:
        raise ValueError("groups and val_pool are separate split protocols; pass one")
    if arms is None:
        arms = default_arms()
    wrap = with_curation_renorm if renormalize else (lambda fn: fn)
    arm_names = ["A"] + list(arms)
    families, unseen_names = build_families(unseen_difficulty=unseen_difficulty, sweep=sweep)
    families = {f: wrap(fn) for f, fn in families.items()}

    auc = {f: {a: [] for a in arm_names} for f in families}
    motion_inc = {f: [] for f in families}
    per_seed_unseen = {a: [] for a in arm_names}        # one mean-over-unseen-families per seed

    for s in seeds:
        g = torch.Generator().manual_seed(s)
        perm = torch.randperm(pool.shape[0], generator=g)
        train = pool[perm[:n_train]]
        if groups is not None:
            tr, va = vessel_disjoint_split(groups, n_train, n_val, seed=s)
            train, val = pool[tr], pool[va]
        elif val_pool is None:
            val = pool[perm[n_train:n_train + n_val]]      # disjoint split of the same pool
        else:
            vg = torch.Generator().manual_seed(s + 99000)  # held-out region: val from a disjoint pool
            val = val_pool[torch.randperm(val_pool.shape[0], generator=vg)[:n_val]]

        # train every learned arm on the SAME split; A is the training-free motion scorer
        models = {}
        for name, fn in arms.items():
            src = fn.fit(train, seed=s) if hasattr(fn, "fit") else (fn or random_spoof)
            models[name] = train_detector(train, seed=s, device=device, spoof_fn=wrap(src), arch=arch)
        scorers = {"A": _motion_scorer()}
        for name, m in models.items():
            scorers[name] = _detector_scorer(*m, device)

        pair_seed = s + 777
        n = val.shape[0]
        seed_unseen = {a: [] for a in arm_names}
        for fname, sfn in families.items():
            # build the held-out genuine-vs-spoofed pairs ONCE, score every arm on the SAME
            # pairs (a literal paired comparison, and ~len(arms)x less spoof generation)
            x, y = make_pairs(val, seed=pair_seed, spoof_fn=sfn)
            y_np = y.numpy()
            for a in arm_names:
                v = roc_auc(scorers[a](x), y_np)
                auc[fname][a].append(v)
                if fname in unseen_names:
                    seed_unseen[a].append(v)
            # physics-boundedness evidence: how much this family raises the motion residual
            motion_inc[fname].append(motion_residual_increment(x[:n], x[n:])["increment"])
        for a in arm_names:
            per_seed_unseen[a].append(float(np.mean(seed_unseen[a])))

    def _ms(xs):
        a = np.asarray(xs, float)
        return float(a.mean()), float(a.std())

    auc_ms = {f: {a: _ms(v) for a, v in arms_d.items()} for f, arms_d in auc.items()}
    inc_ms = {f: _ms(v) for f, v in motion_inc.items()}
    headline = {a: float(np.mean(per_seed_unseen[a])) for a in arm_names}

    # per-seed PAIRED deltas (same split/spoof seed each seed -> a paired comparison)
    def _paired(x, y):
        return [float(xi - yi) for xi, yi in zip(per_seed_unseen[x], per_seed_unseen[y])]
    paired = {}
    for hi, lo in (("C", "B"), ("D", "B"), ("D", "C")):
        if hi in arm_names and lo in arm_names:
            paired[f"{hi}-{lo}"] = _paired(hi, lo)
    for lo in ("J", "S", "P", "C_bud", "C_over"):          # E4: arm C against each baseline
        if "C" in arm_names and lo in arm_names:
            paired[f"C-{lo}"] = _paired("C", lo)

    return {
        "families": list(families),
        "unseen_names": unseen_names,
        "arm_names": arm_names,
        "auc": auc_ms,
        "auc_per_seed": auc,
        "motion_increment": inc_ms,
        "motion_increment_per_seed": motion_inc,
        "unseen_headline": headline,
        "per_seed_unseen": per_seed_unseen,
        "paired_delta": paired,
        "config": {"n_train": int(n_train), "n_val": int(n_val), "seeds": list(seeds),
                   "device": device, "arch": arch, "renormalize": renormalize,
                   "vessel_disjoint": groups is not None, "unseen_difficulty": unseen_difficulty,
                   "sweep": list(sweep), "pool_n": int(pool.shape[0]),
                   "val_pool_n": int(val_pool.shape[0]) if val_pool is not None else None},
    }


def run_abc_study_on_cache(cache: str, **kw) -> dict:
    """Load a cached AIS pool and run the A/B/C/D study on it."""
    return run_abc_study(load_ais_cache(cache), **kw)


def run_abc_study_on_caches(paths, max_per_cache: int | None = None, pool_seed: int = 0,
                            val_paths=None, vessel_disjoint: bool = False, **kw) -> dict:
    """Pool several day/region caches into one training pool and run the study at scale.

    ``paths`` are the training caches (pooled via ``load_ais_caches``). Optionally ``val_paths``
    pools a DISJOINT set of held-out-region caches as the validation pool (the unseen-region
    transfer test); it is passed through as ``val_pool``. ``vessel_disjoint`` splits by MMSI. Remaining kwargs go to ``run_abc_study``.
    """
    if vessel_disjoint:
        pool, kw["groups"] = load_ais_caches(paths, max_per_cache=max_per_cache, seed=pool_seed,
                                             return_mmsi=True)
    else:
        pool = load_ais_caches(paths, max_per_cache=max_per_cache, seed=pool_seed)
    if val_paths is not None:
        kw["val_pool"] = load_ais_caches(val_paths, max_per_cache=max_per_cache, seed=pool_seed + 1)
    return run_abc_study(pool, **kw)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

_ARM_LABEL = {"A": "A(motion)", "B": "B(hand)", "C": "C(smooth)", "D": "D(union)",
              "J": "J(jitter)", "S": "S(smooth)", "P": "P(advers.)"}
_DELTA_MEANING = {
    "C-B": "replacement gain (smooth vs hand-coded)",
    "D-B": "AUGMENTATION gain (smooth added to hand-coded)",
    "D-C": "does hand-coded still add to smooth",
}


def format_abc_table(res: dict, decimals: int = 3) -> str:
    """Render the study result as a paste-ready Markdown table (arbitrary arm set)."""
    d = decimals
    cfg = res["config"]
    arm_names = res.get("arm_names", ["A", "B", "C"])

    def cell(ms):
        return f"{ms[0]:.{d}f}+/-{ms[1]:.{d}f}"

    lines = []
    lines.append(f"Generalization study  (n_train={cfg['n_train']}, n_val={cfg['n_val']}, "
                 f"seeds={cfg['seeds']}, pool_n={cfg['pool_n']}, device={cfg['device']})")
    lines.append("")
    lines.append("AUC = ROC-AUC genuine vs spoofed, mean +/- std over seeds. "
                 "A=real-only/motion, B=hand-coded, C=smooth boundary, D=union(B+C).")
    lines.append("motion-inc = mean motion-residual increment of the spoof over genuine "
                 "(small = near the plausibility boundary).")
    lines.append("")
    head = ("| " + f"{'test family':26}" + " | "
            + " | ".join(f"{_ARM_LABEL.get(a, a):13}" for a in arm_names)
            + " | " + f"{'motion-inc':9}" + " |")
    sep = ("|" + "-" * 28 + "|" + "|".join("-" * 15 for _ in arm_names) + "|" + "-" * 11 + "|")
    lines.append(head)
    lines.append(sep)
    for f in res["families"]:
        cells = " | ".join(f"{cell(res['auc'][f][a]):13}" for a in arm_names)
        inc = f"{res['motion_increment'][f][0]:+.{d}f}"
        lines.append(f"| {f:26} | {cells} | {inc:9} |")

    h = res["unseen_headline"]
    lines.append("")
    lines.append(f"UNSEEN-family headline (mean AUC over {res['unseen_names']}):")
    lines.append("  " + "   ".join(f"{a}={h[a]:.{d}f}" for a in arm_names))

    paired = res.get("paired_delta", {})
    if paired:
        n_seeds = len(cfg["seeds"])
        lines.append("")
        lines.append("Paired per-seed unseen deltas (mean +/- std; k/N seeds positive):")
        for k, vals in paired.items():
            a = np.asarray(vals, float)
            pos = int((a > 0).sum())
            lines.append(f"  {k} = {a.mean():+.{d}f} +/- {a.std():.{d}f}   "
                         f"({pos}/{n_seeds} positive)   {_DELTA_MEANING.get(k, '')}")
    return "\n".join(lines)


def build_arms(mode: str) -> dict:
    """Arm registry for a study mode. 'main' = A/B/C/D; 'ablation' = C diversity ablations;
    'union-sweep' = vary the hand-coded fraction in the union arm to test if upweighting smooth
    recovers the D<C dilution."""
    if mode == "ablation":
        return {"C": boundary_spoof_random,
                "C_fixd": boundary_spoof_fixed_difficulty,           # no difficulty diversity
                "C_drift": make_single_mechanism_spoof("drift")}     # no mechanism diversity
    if mode == "union-sweep":
        from functools import partial
        return {"B": None, "C": boundary_spoof_random,
                "D25": partial(union_spoof_random, p_handcoded=0.25),   # 25% hand-coded, 75% smooth
                "D50": union_spoof_random,                              # the 50/50 union
                "D75": partial(union_spoof_random, p_handcoded=0.75)}   # 75% hand-coded
    if mode == "augment":                                          # generic augmentation
        return {"B": None, "C": boundary_spoof_random,
                "J": jitter_spoof_random, "S": SmoothNoiseArm(), "P": AdversarialArm(),
                "C_bud": budget_enforced_spoof_random, "C_over": over_budget_spoof_random}
    return default_arms()


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="A/B/C/D generalization study on an AIS cache.")
    p.add_argument("--ais-cache", default="data/cache/ais_2023_01_01_T64.pt")
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--n-val", type=int, default=2048)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--device", default="cpu")
    p.add_argument("--unseen-difficulty", type=float, default=0.5)
    p.add_argument("--mode", choices=["main", "ablation", "union-sweep", "augment"], default="main")
    p.add_argument("--sweep", type=float, nargs="+", default=[0.2, 0.8],
                   help="difficulties to add as extra subtle_teleport sweep families (for the figure)")
    args = p.parse_args(argv)
    res = run_abc_study_on_cache(
        args.ais_cache, n_train=args.n_train, n_val=args.n_val,
        seeds=tuple(args.seeds), device=args.device, unseen_difficulty=args.unseen_difficulty,
        sweep=tuple(args.sweep), arms=build_arms(args.mode),
    )
    print(format_abc_table(res))
    return res


if __name__ == "__main__":
    main()
