"""Write every table, plot file and in-text number of the paper from the saved run records.

    python scripts/paper_assets.py --runs runs/mac --out generated
    python scripts/paper_assets.py --runs runs/mac --out generated --example CACHE.npz

No result number with three decimals is typed by hand. ``numbers.tex`` defines one macro per in-text number, and the paper
uses these macros. ``--example`` also writes one genuine window with two spoofs of it, for the
example figure, and needs the curated AIS file.

Intervals: the seed interval is a 95% t interval over the seeds of a paired difference. The vessel
interval combines two half widths as the root of their sum of squares: that of the percentile
bootstrap over vessels alone (read from ``intervals.json``) and that of the seed interval. The
saved bootstrap that draws seeds with replacement is not used, because five seeds make it narrower
than the t interval.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RULE = "rule:distinct_speeds"
HELD_OUT = ("offset_hold", "detour", "weave", "slowdown", "dogleg")
FAMILY_LABEL = {"offset_hold": "Held offset", "detour": "Detour", "weave": "Weave", "slowdown": "Slowdown",
                "dogleg": "Dogleg", "drift": "Drift", "along": "Along-track", "cross": "Cross-track",
                "speed_spike": "Speed spike", "heading_jump": "Course reversal", "teleport": "Teleport",
                "dead_reckoning": "Dead reckoning"}
STUDY = {"Dev": "2026-12-21_physbench_v2", "New": "2026-12-21_physbench_newday",
         "Strict": "2026-12-21_physbench_newday_strict", "East": "2026-12-21_physbench_coast_east",
         "West": "2026-12-21_physbench_coast_west", "Gulf": "2026-12-21_physbench_region"}
INTERVALS = {"New": "2026-12-22_vessel_intervals_newday", "Strict": "2026-12-22_vessel_intervals_strict",
             "East": "2026-12-22_vessel_intervals_coast_east", "West": "2026-12-22_vessel_intervals_coast_west",
             "Gru": "2026-12-22_vessel_intervals_gru", "Transformer": "2026-12-22_vessel_intervals_transformer"}
NETS = {"Gru": "2026-12-21_e3_physbench_gru", "Transformer": "2026-12-21_e3_physbench_transformer"}
ABRUPT_RUN = {"Cnn": "2026-12-22_abrupt_tests_cnn", "Gru": "2026-12-22_abrupt_tests_gru",
              "Transformer": "2026-12-22_abrupt_tests_transformer"}
ABRUPT_INTERVALS = {k: v.replace("abrupt_tests", "vessel_intervals_abrupt") for k, v in ABRUPT_RUN.items()}
EARLIER = {"Cnn": STUDY["Strict"], **NETS}
ABRUPT = ("speed_step", "course_step", "position_jump")
ARMS = ("B", "B2", "white", "C", "D", "oracle")
ARM_NAME = {"B": "Hand", "B2": "Abrupt", "white": "White", "C": "Smooth", "D": "Mix", "oracle": "Oracle"}
SCORE_NAME = {"TREE_": "Tree", "LR_": "Logit", "": "Cnn"}


class Numbers:
    """In-text numbers as LaTeX macros. A name may hold letters only and may be set once."""

    def __init__(self):
        self.items: dict[str, str] = {}

    def add(self, name: str, text: str) -> str:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"macro name {name!r} must hold letters only")
        if name in self.items:
            raise ValueError(f"macro {name} is set twice")
        self.items[name] = text
        return text

    def tex(self) -> str:
        head = "% Written by scripts/paper_assets.py. Do not edit by hand.\n"
        return head + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(self.items.items()))


def auc(x: float) -> str:
    return f"{x:.3f}"


def signed(x: float) -> str:
    return f"{x:+.3f}".replace("-", "$-$").replace("+", "$+$")


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def pct_at_least(x: float) -> str:
    """A lower bound in percent, rounded down so that the printed bound still holds."""
    return f"{np.floor(1000 * x) / 10:.1f}\\%"


def paired(a, b) -> tuple[float, float, float, int]:
    """Mean of a - b over seeds, its 95% t interval, and the number of seeds above zero."""
    d = np.subtract(a, b).astype(float)
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half), int((d > 0).sum())


def combine(vessels: dict, per_seed) -> tuple[float, float, float]:
    """Point and interval whose half width joins the vessel bootstrap and the seed t interval."""
    x = np.asarray(per_seed, float)
    if abs(vessels["point"] - x.mean()) > 1e-9:
        raise ValueError(f"the bootstrap point {vessels['point']} is not the seed mean {x.mean()}")
    seeds = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    half = float(np.hypot((vessels["high"] - vessels["low"]) / 2, seeds))
    return vessels["point"], vessels["point"] - half, vessels["point"] + half


def span(mean: float, low: float, high: float) -> str:
    """A difference with its interval, as the tables print it."""
    return f"{signed(mean)} ({signed(low)}, {signed(high)})"


def loss(mean: float, low: float, high: float) -> str:
    """A negative difference stated as a positive loss, for sentences such as "trails it by"."""
    return f"{-mean:.3f} ({-high:.3f} to {-low:.3f})"


def gain(mean: float, low: float, high: float) -> str:
    return f"{mean:.3f} ({low:.3f} to {high:.3f})"


class Records:
    def __init__(self, runs: Path):
        self.runs, self.cache = Path(runs), {}

    def get(self, name: str, file: str = "metrics.json") -> dict:
        key = (name, file)
        if key not in self.cache:
            self.cache[key] = json.loads((self.runs / name / file).read_text())
        return self.cache[key]

    def result(self, name: str) -> dict:
        return self.get(name)["result"]

    def held(self, name: str, score: str, budget: str = "2") -> list[float]:
        """Per-seed mean AUC over the held-out families at one budget."""
        return self.result(name)["unseen_by_budget"][budget][score]

    def cell(self, name: str, cell: str, score: str, table: str = "auc_per_seed") -> list[float]:
        return self.result(name)[table][cell][score]

    def vessel(self, key: str, quantity: str, per_seed, kind: str = "auc_differences", family=None,
               source=None) -> tuple[float, float, float]:
        """The vessel interval of one quantity: (point, low, high). ``per_seed`` holds the quantity
        for each seed, from the study record."""
        d = self.get(source or INTERVALS[key], "intervals.json")["result"][kind][quantity]
        return combine((d[family] if family else d)["vessels"], per_seed)


def best_rule(res: dict, budget: str = "2") -> str:
    by = res["unseen_by_budget"][budget]
    return max((n for n in by if n.startswith("rule:")), key=lambda n: np.mean(by[n]))


def cell_names(res: dict) -> list[tuple[str, str]]:
    """(cell key, family) of the per-family table: 2-knot cells and the cells without a budget."""
    out = []
    for c in res["auc_per_seed"]:
        fam = c.split(":")[1].split("@")[0]
        if "@2" in c or "@" not in c:
            out.append((c, fam))
    return out


def main_table(rec: Records, num: Numbers) -> str:
    """Held-out mean AUC on the strict new day: detector by training set."""
    rows = [("Boosted trees", "TREE_", STUDY["Strict"], "Strict"), ("Logistic regression", "LR_", STUDY["Strict"], "Strict"),
            ("CNN", "", STUDY["Strict"], "Strict"), ("GRU", "", NETS["Gru"], "Gru"),
            ("Transformer", "", NETS["Transformer"], "Transformer")]
    lines = []
    for label, prefix, run, key in rows:
        vals = {a: float(np.mean(rec.held(run, prefix + a))) for a in ARMS}
        top = max(vals[a] for a in ARMS if a != "oracle")
        cells = [f"\\textbf{{{auc(vals[a])}}}" if vals[a] == top else auc(vals[a]) for a in ARMS]
        seeds = lambda p, q: np.subtract(rec.held(run, p), rec.held(run, q))  # noqa: E731, B023
        diff = rec.vessel(key, f"{prefix}C - {prefix}B2", seeds(prefix + "C", prefix + "B2"))
        lines.append(f"{label} & " + " & ".join(cells) + f" & {span(*diff)} \\\\")
        tag = SCORE_NAME[prefix] if key == "Strict" else key
        for a in ARMS:
            num.add(f"Strict{tag}{ARM_NAME[a]}", auc(vals[a]))
        num.add(f"Strict{tag}SmoothMinusAbrupt", span(*diff))
        num.add(f"Strict{tag}SmoothMinusAbruptSeeds", span(*paired(rec.held(run, prefix + "C"), rec.held(run, prefix + "B2"))[:3]))
        white = rec.vessel(key, f"{prefix}C - {prefix}white", seeds(prefix + "C", prefix + "white"))
        num.add(f"Strict{tag}SmoothMinusWhite", span(*white))
        rule = rec.vessel(key, f"{prefix}C - {RULE}", seeds(prefix + "C", RULE))
        num.add(f"Strict{tag}SmoothMinusRule", span(*rule))
    return "\n".join(lines) + "\n"


def abrupt_block(rec: Records, num: Numbers) -> str:
    """Every arm tested on the three abrupt mechanisms, on the strict test set at up to 2 knots."""
    for key, run in ABRUPT_RUN.items():
        new, old = rec.result(run), rec.result(EARLIER[key])
        for table in ("auc_per_seed", "tpr_per_seed"):
            if any(new[table][c] != old[table][c] for c in old[table]):
                raise ValueError(f"{run} does not repeat the earlier run {EARLIER[key]}")
    first = rec.result(ABRUPT_RUN["Cnn"])
    by = lambda key, score, b="2": rec.result(ABRUPT_RUN[key])["abrupt_by_budget"][b][score]  # noqa: E731
    cell = lambda key, fam, score: rec.cell(ABRUPT_RUN[key], f"abrupt:{fam}@2", score)  # noqa: E731
    rules = [n for n in first["score_names"] if n.startswith("rule:")]
    rule = max(rules, key=lambda n: np.mean(by("Cnn", n)))
    num.add("AbruptRuleName", rule.split(":")[1].replace("_", "\\_"))
    num.add("AbruptRule", auc(float(np.mean(by("Cnn", rule)))))
    lines = []
    for label, prefix, key, tag in (("Boosted trees", "TREE_", "Cnn", "Tree"), ("Logistic regression", "LR_", "Cnn", "Logit"),
                                    ("CNN", "", "Cnn", "Cnn"), ("GRU", "", "Gru", "Gru"),
                                    ("Transformer", "", "Transformer", "Transformer")):
        vals = {a: float(np.mean(by(key, prefix + a))) for a in ARMS}
        top = max(vals[a] for a in ARMS if a != "oracle")
        boot = rec.get(ABRUPT_INTERVALS[key], "intervals.json")["result"]
        if boot["families"] != list(ABRUPT):
            raise ValueError(f"{ABRUPT_INTERVALS[key]} does not cover the abrupt families")
        both = lambda q, p_, q_: combine(boot["auc_differences"][q]["vessels"], np.subtract(by(key, p_), by(key, q_)))  # noqa: E731, B023
        diff = both(f"{prefix}C - {prefix}B2", prefix + "C", prefix + "B2")
        cells = [f"\\textbf{{{auc(vals[a])}}}" if vals[a] == top else auc(vals[a]) for a in ARMS]
        lines.append(f"{label} & " + " & ".join(cells) + f" & {span(*diff)} \\\\")
        for a in ARMS:
            num.add(f"Abrupt{tag}{ARM_NAME[a]}", auc(vals[a]))
        num.add(f"Abrupt{tag}SmoothMinusAbrupt", span(*diff))
        num.add(f"Abrupt{tag}AbruptMinusSmoothSeeds", span(*paired(by(key, prefix + "B2"), by(key, prefix + "C"))[:3]))
        num.add(f"Abrupt{tag}SmoothBelowRule", gain(*paired(by(key, rule), by(key, prefix + "C"))[:3]))
        num.add(f"Abrupt{tag}SmoothBelowRuleVessels", loss(*both(f"{prefix}C - best rule per draw", prefix + "C", rule)))
        num.add(f"Abrupt{tag}AbruptMinusRule", span(*both(f"{prefix}B2 - best rule per draw", prefix + "B2", rule)))
        steps = lambda score: np.mean([cell(key, f, score) for f in ABRUPT[:2]], axis=0)  # noqa: E731
        num.add(f"AbruptSteps{tag}SmoothMinusWhite", span(*paired(steps(prefix + "C"), steps(prefix + "white"))[:3]))
        num.add(f"AbruptPulse{tag}Smooth", auc(float(np.mean(cell(key, "position_jump", prefix + "C")))))
        num.add(f"AbruptPulse{tag}White", auc(float(np.mean(cell(key, "position_jump", prefix + "white")))))
        held = rec.held(ABRUPT_RUN[key], prefix + "B2"), rec.held(ABRUPT_RUN[key], prefix + "white")
        num.add(f"Strict{tag}AbruptMinusWhiteSeeds", span(*paired(*held)[:3]))
    lines.append("\\addlinespace")
    lines.append(f"Best untrained rule & \\multicolumn{{6}}{{c}}{{{auc(float(np.mean(by('Cnn', rule))))}}} & \\\\")
    gains = [float(np.mean(by(k, p + "D")) - np.mean(by(k, p + "C")))
             for p, k in (("TREE_", "Cnn"), ("LR_", "Cnn"), ("", "Cnn"), ("", "Gru"), ("", "Transformer"))]
    num.add("AbruptMixGainMax", f"{max(gains):.3f}")
    num.add("AbruptCourseStepMeanRule", auc(float(np.mean(cell("Cnn", "course_step", rule)))))
    for key in ("Cnn", "Gru", "Transformer"):
        low = rec.result(ABRUPT_RUN[key])["auc_per_seed"]["abrupt:course_step@0.5"]
        num.add(f"AbruptHalfKnotCourseStep{key}SmoothMinusAbruptSeeds", span(*paired(low["C"], low["B2"])[:3]))
    low_rule = max(rules, key=lambda n: np.mean(by("Cnn", n, "0.5")))
    num.add("AbruptHalfKnotCnnSmoothMinusRuleSeeds", span(*paired(by("Cnn", "C", "0.5"), by("Cnn", low_rule, "0.5"))[:3]))
    half = paired(by("Transformer", "B2", "0.5"), by("Transformer", "C", "0.5"))
    num.add("AbruptHalfKnotTransformerAbruptMinusSmoothSeeds", span(*half[:3]))
    tpr = lambda score: float(np.mean([rec.cell(ABRUPT_RUN["Cnn"], f"abrupt:{f}@2", score, "tpr_per_seed")  # noqa: E731
                                       for f in ABRUPT]))
    num.add("AbruptTreeAbruptFound", pct(tpr("TREE_B2")))
    num.add("AbruptTreeSmoothFound", pct(tpr("TREE_C")))
    for fam, tag in (("speed_step", "SpeedStep"), ("course_step", "CourseStep"), ("position_jump", "Pulse")):
        for score, name in (("TREE_B2", "TreeAbrupt"), ("TREE_C", "TreeSmooth")):
            num.add(f"AbruptFam{tag}{name}", auc(float(np.mean(cell("Cnn", fam, score)))))
        best = max(rules, key=lambda n: np.mean(cell("Cnn", fam, n)))
        num.add(f"AbruptFam{tag}Rule", auc(float(np.mean(cell("Cnn", fam, best)))))
    marks = [float(np.mean(v)) for run in ABRUPT_RUN.values() for c, d in rec.result(run)["auc_per_seed"].items()
             if c.startswith("abrupt:") for n, v in d.items() if n.startswith("artifact:")]
    num.add("AbruptMarkRange", f"{min(marks):.3f} to {max(marks):.3f}")
    num.add("AbruptVessels", f"{rec.get(ABRUPT_INTERVALS['Cnn'], 'intervals.json')['result']['n_vessels']:,}")
    return "\n".join(lines) + "\n"


def no_spoof_rows(rec: Records, num: Numbers) -> str:
    """Scores that see no spoof in training, on the same strict-day pairs."""
    strict = rec.result(STUDY["Strict"])
    rule = best_rule(strict)
    if rule != RULE:
        raise ValueError(f"the best rule on the strict day is {rule}, and the paper names {RULE}")
    gt, tr = "2026-12-21_physbench_geotracknet", "2026-12-21_physbench_traisformer"
    for other in (gt, tr):
        for c, _ in cell_names(strict):
            if rec.cell(other, c, RULE) != rec.cell(STUDY["Strict"], c, RULE):
                raise ValueError(f"{other} was not scored on the test pairs of the strict study")
    rows = [("Best untrained rule", rec.held(STUDY["Strict"], RULE), "StrictRule"),
            ("GeoTrackNet, published score", rec.held(gt, "a_contrario"), "StrictGeoPublished"),
            ("GeoTrackNet, likelihood", rec.held(gt, "nll"), "StrictGeoLikelihood"),
            ("TrAISformer, likelihood", rec.held(tr, "nll"), "StrictTraisformer")]
    lines = []
    trees = rec.held(STUDY["Strict"], "TREE_C")
    for label, v, name in rows:
        num.add(name, auc(float(np.mean(v))))
        lines.append(f"{label} & \\multicolumn{{6}}{{c}}{{{auc(float(np.mean(v)))}}} & \\\\")
        if name != "StrictRule":
            num.add(f"{name}BelowTrees", gain(*paired(trees, v)[:3]))
            num.add(f"{name}BelowRule", gain(*paired(rec.held(STUDY["Strict"], RULE), v)[:3]))
    num.add("StrictGeoLikelihoodFound", pct(float(np.mean(rec.result(gt)["tpr_unseen"]["nll"]))))
    num.add("StrictTraisformerFound", pct(float(np.mean(rec.result(tr)["tpr_unseen"]["nll"]))))
    return "\n".join(lines) + "\n"


def family_table(rec: Records, num: Numbers) -> tuple[str, str]:
    """AUC by spoof type on the strict test set at up to 2 knots: the main table, and the rows of
    the smooth training mechanisms, which go to the appendix."""
    s, gt, tr = STUDY["Strict"], "2026-12-21_physbench_geotracknet", "2026-12-21_physbench_traisformer"
    cols = [(s, "TREE_C"), (s, "TREE_B2"), (JOINT_RUN["Cnn"], "TREE_E"), (s, "TREE_D"), (s, "C"), (s, RULE),
            (gt, "nll"), (tr, "nll")]
    names = ("TreeSmooth", "TreeAbrupt", "TreeJoint", "TreeMix", "CnnSmooth", "Rule", "Geo", "Trais")
    lines, own, last = [], [], None
    for c, fam in cell_names(rec.result(s)):
        group = c.split(":")[0]
        if group != "train" and last is not None and group != last:
            lines.append("\\midrule")
        last = group if group != "train" else last
        vals = [float(np.mean(rec.cell(run, c, score))) for run, score in cols]
        top = max(vals)
        (own if group == "train" else lines).append(f"{FAMILY_LABEL[fam]} & " + " & ".join(
            f"\\textbf{{{auc(v)}}}" if v == top else auc(v) for v in vals) + " \\\\")
        for n, v in zip(names, vals):
            num.add(f"Fam{fam.title().replace('_', '')}{n}", auc(v))
        found = float(np.mean(rec.cell(s, c, "TREE_C", "tpr_per_seed")))
        num.add(f"Fam{fam.title().replace('_', '')}TreeSmoothFound", pct(found))
    return "\n".join(lines) + "\n", "\n".join(own) + "\n"


def robust_table(rec: Records, num: Numbers) -> str:
    """Trees on smooth spoofs against trees on abrupt spoofs and the best rule, per test setting."""
    rows = [("Dev", "Development days, new vessels"), ("New", "Test day, first vessel rule"),
            ("Strict", "Test day, strict test set"), ("East", "Train east, test west"),
            ("West", "Train west, test east"), ("Gulf", "Gulf region only")]
    lines = []
    for key, label in rows:
        run, res = STUDY[key], rec.result(STUDY[key])
        rule = best_rule(res)
        c, b2, r = (rec.held(run, n) for n in ("TREE_C", "TREE_B2", rule))
        found = float(np.mean(res["tpr_unseen"]["TREE_C"]))
        if key in INTERVALS and rule == RULE:
            d1 = rec.vessel(key, "TREE_C - TREE_B2", np.subtract(c, b2))
            d2, mark = rec.vessel(key, f"TREE_C - {RULE}", np.subtract(c, r)), ""
        else:
            d1, d2, mark = paired(c, b2)[:3], paired(c, r)[:3], "$^{\\dagger}$"
        lines.append(f"{label} & {auc(np.mean(c))} & {auc(np.mean(b2))} & {auc(np.mean(r))} & "
                     f"{span(*d1)}{mark} & {span(*d2)}{mark} & {pct(found)} \\\\")
        if key != "Strict":
            for n, v in (("TreeSmooth", c), ("TreeAbrupt", b2), ("Rule", r)):
                num.add(f"{key}{n}", auc(float(np.mean(v))))
            num.add(f"{key}TreeSmoothMinusAbrupt", span(*d1))
            num.add(f"{key}TreeSmoothMinusRule", span(*d2))
        num.add(f"{key}TreeSmoothFound", pct(found))
        num.add(f"{key}RuleName", rule.split(":")[1].replace("_", "\\_"))
        four = paired(rec.held(run, "TREE_C", "4"), rec.held(run, best_rule(res, "4"), "4"))
        num.add(f"{key}FourKnotTreeMinusRule", span(*four[:3]))
        num.add(f"{key}FourKnotRuleName", best_rule(res, "4").split(":")[1].replace("_", "\\_"))
        cnn = paired(rec.held(run, "C"), r)
        if key != "Strict":
            num.add(f"{key}CnnSmooth", auc(float(np.mean(rec.held(run, "C")))))
        num.add(f"{key}CnnSmoothMinusRuleSeeds", span(*cnn[:3]))
    lo, hi = rec.vessel("Strict", "TREE_C", rec.result(STUDY["Strict"])["tpr_unseen"]["TREE_C"], "tpr")[1:]
    num.add("StrictTreeSmoothFoundInterval", f"{pct(lo)} to {pct(hi)}")
    for key in ("New", "East", "West"):
        run = STUDY[key]
        num.add(f"{key}CnnSmoothMinusRule", span(*rec.vessel(key, f"C - {RULE}", np.subtract(rec.held(run, "C"), rec.held(run, RULE)))))
    return "\n".join(lines) + "\n"


def region_table(rec: Records, num: Numbers) -> str:
    """Gulf region: GeoTrackNet with and without the place, by distance to a training track."""
    near = rec.get("2026-12-22_region_near_paths_rerun", "near_paths.json")["result"]["summary"]
    bands = ("all", "under 1 km", "1 to 2 km", "2 km or more")
    rows = [("GeoTrackNet likelihood, place visible", "absolute"), ("GeoTrackNet likelihood, place hidden", "hidden"),
            ("Boosted trees, smooth spoofs", "TREE_C"), ("Best untrained rule", RULE)]
    lines = []
    for label, name in rows:
        vals = [near[b]["auc"][name] for b in bands]
        tops = [max(near[b]["auc"].values()) for b in bands]
        lines.append(f"{label} & " + " & ".join(
            f"\\textbf{{{auc(v)}}}" if v == t else auc(v) for v, t in zip(vals, tops)) + " \\\\")
    tag = {"all": "All", "under 1 km": "Near", "1 km or more": "Far", "1 to 2 km": "Mid", "2 km or more": "Distant"}
    short = {"absolute": "Visible", "hidden": "Hidden", "TREE_C": "Tree", RULE: "Rule"}
    for b, t in tag.items():
        num.add(f"Gulf{t}Share", f"{100 * near[b]['share']:.0f}\\%")
        for n, s in short.items():
            num.add(f"Gulf{t}{s}", auc(near[b]["auc"][n]))
        for pair, name in (("absolute - " + RULE, "VisibleMinusRule"), ("absolute - TREE_C", "VisibleMinusTree"),
                           ("TREE_C - " + RULE, "TreeMinusRule")):
            num.add(f"Gulf{t}{name}", span(*near[b]["differences"][pair][:3]))
    a, h, t = "2026-12-21_physbench_region_geotracknet", "2026-12-22_physbench_region_geotracknet_anchored", STUDY["Gulf"]
    for score, s in (("nll", "Likelihood"), ("a_contrario", "Published")):
        vis, hid = rec.held(a, score), rec.held(h, score)
        num.add(f"GulfGeo{s}Visible", auc(float(np.mean(vis))))
        num.add(f"GulfGeo{s}Hidden", auc(float(np.mean(hid))))
        num.add(f"GulfGeo{s}Drop", gain(*paired(vis, hid)[:3]))
        num.add(f"GulfGeo{s}VisibleMinusTree", span(*paired(vis, rec.held(t, "TREE_C"))[:3]))
        num.add(f"GulfGeo{s}HiddenBelowTree", gain(*paired(rec.held(t, "TREE_C"), hid)[:3]))
        num.add(f"GulfGeo{s}HiddenBelowRule", gain(*paired(rec.held(t, RULE), hid)[:3]))
    num.add("GulfGeoLikelihoodVisibleMinusRule", span(*paired(rec.held(a, "nll"), rec.held(t, RULE))[:3]))
    num.add("GulfGeoLikelihoodFound", pct(float(np.mean(rec.result(a)["tpr_unseen"]["nll"]))))
    num.add("GulfWindows", f"{rec.result(t)['config']['pool_n']:,}")
    num.add("GulfVessels", f"{rec.result(t)['config']['vessels']:,}")
    return "\n".join(lines) + "\n"


def budget_plot(rec: Records) -> str:
    """Columns for the plot of held-out mean AUC against the budget, on the strict new day."""
    s, res = STUDY["Strict"], rec.result(STUDY["Strict"])
    cols = {"trees_smooth": (s, "TREE_C"), "trees_abrupt": (s, "TREE_B2"), "trees_oracle": (s, "TREE_oracle"),
            "cnn_smooth": (s, "C"), "gru_smooth": (NETS["Gru"], "C"), "transformer_smooth": (NETS["Transformer"], "C"),
            "geotracknet": ("2026-12-21_physbench_geotracknet", "nll"),
            "traisformer": ("2026-12-21_physbench_traisformer", "nll")}
    lines = ["budget " + " ".join(cols) + " best_rule"]
    for b in res["unseen_by_budget"]:
        vals = [float(np.mean(rec.held(run, score, b))) for run, score in cols.values()]
        rule = float(np.mean(rec.held(s, best_rule(res, b), b)))
        lines.append(f"{b} " + " ".join(f"{v:.4f}" for v in [*vals, rule]))
    return "\n".join(lines) + "\n"


def rules_table(rec: Records) -> str:
    """Every untrained rule on the strict new day, by budget."""
    res = rec.result(STUDY["Strict"])
    rules = sorted((n for n in res["score_names"] if n.startswith("rule:")),
                   key=lambda n: -np.mean(res["unseen_by_budget"]["2"][n]))
    return "".join(f"\\texttt{{{n.split(':')[1]}}} & ".replace("_", "\\_") + " & ".join(
        auc(float(np.mean(res["unseen_by_budget"][b][n]))) for b in res["unseen_by_budget"]) + " \\\\\n" for n in rules)


def validity_table(rec: Records, num: Numbers) -> str:
    """Processing-mark rules and null-spoof detectors, on the development days and the strict day."""
    dev = rec.get("2026-12-21_physbench_curation", "validity_v3.json")
    new = rec.get("2026-12-21_physbench_newday_strict_curation", "validity.json")
    lines = [f"\\texttt{{{n}}} & ".replace("_", "\\_") + f"{auc(dev['heldout_mean'][n])} & {auc(new['heldout_mean'][n])} \\\\"
             for n in dev["heldout_mean"]]
    lines.append("\\midrule")
    lines += [f"Null spoof, {label} & {auc(dev['null_control'][k])} & {auc(new['null_control'][k])} \\\\"
              for k, label in (("network", "CNN"), ("logistic", "logistic regression"), ("trees", "boosted trees"))]
    for tag, v in (("Dev", dev), ("Strict", new)):
        marks, null = v["heldout_mean"].values(), v["null_control"].values()
        num.add(f"{tag}MarkRange", f"{min(marks):.3f} to {max(marks):.3f}")
        num.add(f"{tag}NullRange", f"{min(null):.3f} to {max(null):.3f}")
    num.add("MarkRuleCount", str(len(dev["heldout_mean"])))
    return "\n".join(lines) + "\n"


def old_benchmark(rec: Records, num: Numbers) -> str:
    """The first benchmark: raw and rescaled spoofs, with the untrained scores beside the arms."""
    head, renorm = rec.result("2026-12-21_task3_headline"), rec.result("2026-12-21_control_renormalized_par")
    art, motion = rec.result("2026-12-21_artifact_baseline"), rec.result("2026-12-21_motion_check")
    m = lambda r, k: float(np.mean(r["per_seed_unseen"][k]))  # noqa: E731
    rows = [("Physics residual, untrained (A)", m(head, "A"), m(renorm, "A")),
            ("CNN on hand-coded spoofs (B)", m(head, "B"), m(renorm, "B")),
            ("CNN on smooth spoofs (C)", m(head, "C"), m(renorm, "C")),
            ("CNN on the mix (D)", m(head, "D"), m(renorm, "D")),
            ("Scaling rule, untrained", m(art, "either"), m(art, "renorm:either")),
            ("Consistency rule, untrained", m(motion, "motion_consistency"), m(motion, "renorm:motion_consistency"))]
    for name, (_, raw, fixed) in zip(("OldResidual", "OldHand", "OldSmooth", "OldMix", "OldNormRule", "OldMotion"), rows):
        num.add(f"{name}Raw", auc(raw))
        num.add(f"{name}Rescaled", auc(fixed))
    num.add("OldSmoothDisjoint", auc(m(rec.result("2026-12-21_control_vessel_disjoint"), "C")))
    e4, tm = rec.result("2026-12-21_task6_e4_renormalized"), rec.result("2026-12-21_transfer_matrix")
    for k, name in (("C_bud", "OldBudgetEnforced"), ("C_over", "OldBudgetExceeded"), ("S", "OldSmoothNoise"), ("J", "OldWhiteNoise")):
        num.add(name, auc(m(e4, k)))
    num.add("OldSmoothNoDrift", auc(m(tm, "C_nodrift")))
    num.add("OldSmoothDriftOnly", auc(m(tm, "C_drift")))
    pilot = rec.result("2026-12-21_consistent_pilot")
    num.add("OldConsistentSmooth", auc(m(pilot, "consistent:C")))
    speed = rec.get("2026-12-21_consistent_pilot_rules", "speed_range.json")["auc_per_seed"]
    num.add("OldConsistentRule", auc(float(np.mean([np.mean(v) for v in speed.values()]))))
    return "".join(f"{label} & {auc(raw)} & {auc(fixed)} \\\\\n" for label, raw, fixed in rows)


def other_numbers(rec: Records, num: Numbers) -> None:
    """Numbers that the text states outside the tables."""
    strict, s = rec.result(STUDY["Strict"]), STUDY["Strict"]
    cfg = strict["config"]
    num.add("TrainWindows", f"{cfg['n_train']:,}")
    num.add("TestWindows", f"{cfg['n_val']:,}")
    num.add("DevWindows", f"{cfg['pool_n']:,}")
    num.add("DevVessels", f"{cfg['vessels']:,}")
    days = rec.get("2026-12-23_physbench_curation_utc", "curation.json")["result"]["days"]
    test = days.pop("2023_10_01")
    if sum(d["windows"] for d in days.values()) != cfg["pool_n"]:
        raise ValueError("the curation record and the study hold different numbers of development windows")
    why = rec.get("2026-12-23_physbench_curation_utc", "why_rejected.json")["result"]
    if (why["rejected"], why["kept"]) != (test["rejected"], test["windows"]):
        raise ValueError("the count of rejected windows does not belong to the curation of the test day")
    num.add("CurationTestSlow", pct(why["slow"] / why["rejected"]))
    for tag, part in (("Test", [test]), ("Dev", days.values())):
        kept, rejected = (sum(d[k] for d in part) for k in ("windows", "rejected"))
        num.add(f"Curation{tag}Kept", pct(kept / (kept + rejected)))
    num.add("StrictPoolWindows", f"{cfg['new_vessel_windows']:,}")
    num.add("NewPoolWindows", f"{rec.result(STUDY['New'])['config']['new_vessel_windows']:,}")
    iv = rec.get(INTERVALS["Strict"], "intervals.json")["result"]
    num.add("StrictVessels", f"{iv['n_vessels']:,}")
    num.add("BootstrapDraws", f"{iv['draws']:,}")
    for tag, p in (("Tree", "TREE_"), ("Logit", "LR_")):
        num.add(f"Strict{tag}MixMinusSmooth", span(*rec.vessel(
            "Strict", f"{p}D - {p}C", np.subtract(rec.held(s, p + "D"), rec.held(s, p + "C")))))
    kept = [float(np.mean(v)) for run in (*STUDY.values(), *ABRUPT_RUN.values())
            for v in rec.result(run)["kept_share"].values()]
    num.add("KeptShareMin", pct_at_least(min(kept)))
    for b in strict["unseen_by_budget"]:
        tag = {"0.5": "Half", "1": "One", "2": "Two", "4": "Four"}[b]
        rule = best_rule(strict, b)
        num.add(f"Strict{tag}KnotTree", auc(float(np.mean(rec.held(s, "TREE_C", b)))))
        num.add(f"Strict{tag}KnotRule", auc(float(np.mean(rec.held(s, rule, b)))))
    rule4 = best_rule(strict, "4")
    for key, run in (("Cnn", s), ("Gru", NETS["Gru"]), ("Transformer", NETS["Transformer"])):
        d = paired(rec.held(s, rule4, "4"), rec.held(run, "C", "4"))
        num.add(f"StrictFourKnot{key}BelowRule", f"{d[0]:.3f}")
        num.add(f"StrictFourKnot{key}SeedsBelow", str(d[3]))
    for key, run in (("Fifteen", "2026-12-21_diag_transformer_ep15"), ("Sixty", "2026-12-21_diag_transformer_ep60")):
        num.add(f"DevTransformer{key}SmoothMinusAbrupt", span(*paired(rec.held(run, "C"), rec.held(run, "B2"))[:3]))
    for fam in ("speed_spike", "heading_jump"):
        tag = fam.title().replace("_", "")
        num.add(f"Fam{tag}TreeMixExact", auc(float(np.mean(rec.cell(s, f"hand:{fam}", "TREE_D")))))
    for fam in HELD_OUT:
        cells = [rec.cell(s, f"unseen:{fam}@2", n) for n in ("TREE_C", RULE)]
        num.add(f"Fam{fam.title().replace('_', '')}TreeMinusRule", span(*rec.vessel(
            "Strict", f"TREE_C - {RULE}", np.subtract(*cells), "family_differences", fam)))
    omad = rec.result("2026-12-21_outside_omad_T24")["auc_per_seed"]
    for cell, tag in (("outside:A1", "OutsidePoint"), ("outside:A2", "OutsideRoute")):
        for k, name in (("C", "Smooth"), ("B", "Hand"), ("rule_roughness", "Rule"), ("oracle", "Oracle")):
            num.add(f"{tag}{name}", auc(float(np.mean(omad[cell][k]))))
    t8 = rec.result("2026-12-21_task8_traisformer_seed0")
    num.add("OldTraisformerSeedZero", auc(t8["per_seed_unseen"]["renorm:nll"][0]))
    num.add("OldSmoothSeedZero", auc(rec.result("2026-12-21_control_renormalized_par")["per_seed_unseen"]["C"][0]))
    q = np.mean([strict["added_peak_quantiles"][f"unseen:{f}@2"] for f in HELD_OUT], axis=(0, 1))
    num.add("PeakAddedMedian", f"{q[2]:.2f}")
    num.add("PeakAddedFifth", f"{q[0]:.2f}")


def more_numbers(rec: Records, num: Numbers) -> None:
    """Comparisons between arms."""
    s, strict = STUDY["Strict"], rec.result(STUDY["Strict"])
    for label, prefix, run, key in (("Tree", "TREE_", s, "Strict"), ("Logit", "LR_", s, "Strict"), ("Cnn", "", s, "Strict"),
                                    ("Gru", "", NETS["Gru"], "Gru"), ("Transformer", "", NETS["Transformer"], "Transformer")):
        num.add(f"Strict{label}SmoothMinusHand", span(*paired(rec.held(run, prefix + "C"), rec.held(run, prefix + "B"))[:3]))
    num.add("StrictCnnSmoothFound", pct(float(np.mean(strict["tpr_unseen"]["C"]))))
    num.add("StrictRuleFound", pct(float(np.mean(strict["tpr_unseen"][RULE]))))
    rules = [n for n in strict["score_names"] if n.startswith("rule:")]
    best = {f: max(rules, key=lambda n: np.mean(rec.cell(s, f"unseen:{f}@2", n))) for f in HELD_OUT}
    for name, score in (("Tree", "TREE_C"), ("Cnn", "C")):
        own = np.mean([rec.cell(s, f"unseen:{f}@2", score) for f in HELD_OUT], axis=0)
        per = np.mean([rec.cell(s, f"unseen:{f}@2", best[f]) for f in HELD_OUT], axis=0)
        num.add(f"Strict{name}MinusFamilyRules", span(*paired(own, per)[:3]))
    f = "offset_hold"
    num.add("FamOffsetHoldBestRuleName", best[f].split(":")[1].replace("_", "\\_"))
    num.add("FamOffsetHoldBestRule", auc(float(np.mean(rec.cell(s, f"unseen:{f}@2", best[f])))))
    d = paired(rec.cell(s, f"unseen:{f}@2", best[f]), rec.cell(s, f"unseen:{f}@2", "TREE_C"))
    num.add("FamOffsetHoldTreeBelowBestRule", gain(*d[:3]))
    num.add("FamOffsetHoldTreeBelowBestRuleSeeds", str(d[3]))
    nd = strict["unseen_without_dogleg"]
    num.add("StrictTreeNoDoglegSmoothMinusAbrupt", span(*paired(nd["TREE_C"], nd["TREE_B2"])[:3]))
    head, renorm = rec.result("2026-12-21_task3_headline"), rec.result("2026-12-21_control_renormalized_par")
    for tag, r in (("Raw", head), ("Rescaled", renorm)):
        u = r["per_seed_unseen"]
        num.add(f"OldSmoothMinusHand{tag}", span(*paired(u["C"], u["B"])[:3]))
        num.add(f"OldMixMinusSmooth{tag}", span(*paired(u["D"], u["C"])[:3]))
    motion = rec.result("2026-12-21_motion_check")["per_seed_unseen"]["renorm:motion_consistency"]
    num.add("OldMotionMinusSmooth", span(*paired(motion, renorm["per_seed_unseen"]["C"])[:3]))
    art = rec.result("2026-12-21_artifact_baseline")["per_seed_unseen"]["either"]
    num.add("OldNormRuleMinusSmooth", span(*paired(art, head["per_seed_unseen"]["C"])[:3]))
    dev = STUDY["Dev"]
    num.add("DevTreeMinusCnn", gain(*paired(rec.held(dev, "TREE_C"), rec.held(dev, "C"))[:3]))
    num.add("DevTransformerFifteenAbrupt", auc(float(np.mean(rec.held("2026-12-21_diag_transformer_ep15", "B2")))))
    gulf, a, h = STUDY["Gulf"], "2026-12-21_physbench_region_geotracknet", "2026-12-22_physbench_region_geotracknet_anchored"
    num.add("GulfTreeOracle", auc(float(np.mean(rec.held(gulf, "TREE_oracle")))))
    num.add("GulfTrainWindows", f"{rec.result(gulf)['config']['n_train']:,}")
    num.add("GulfTestWindows", f"{rec.result(gulf)['config']['n_val']:,}")
    national = float(np.mean(rec.held("2026-12-21_physbench_geotracknet", "nll")))
    num.add("GulfHiddenAboveNational", f"{float(np.mean(rec.held(h, 'nll'))) - national:.3f}")
    for run, tag in ((a, "Visible"), (h, "Hidden")):
        num.add(f"GulfDeadReckoning{tag}", auc(float(np.mean(rec.cell(run, "outside:dead_reckoning", "nll")))))
        num.add(f"GulfGeoPublishedFound{tag}", pct(float(np.mean(rec.result(run)["tpr_unseen"]["a_contrario"]))))
    for key in ("New", "East", "West"):
        num.add(f"{key}Vessels", f"{rec.get(INTERVALS[key], 'intervals.json')['result']['n_vessels']:,}")
    for fam, tag in (("speed_spike", "HandSpikePeak"), ("heading_jump", "HandJumpPeak")):
        num.add(tag, f"{np.mean(strict['added_peak_quantiles'][f'hand:{fam}'], axis=0)[2]:.1f}")
    for b, tag in (("0.5", "Half"), ("1", "One"), ("4", "Four")):
        num.add(f"Strict{tag}KnotOracle", auc(float(np.mean(rec.held(s, "TREE_oracle", b)))))


def review_numbers(rec: Records, num: Numbers) -> None:
    """Further numbers of the text."""
    s, strict = STUDY["Strict"], rec.result(STUDY["Strict"])
    rules = [n for n in strict["score_names"] if n.startswith("rule:")]
    found = max(rules, key=lambda n: np.mean(strict["tpr_unseen"][n]))
    num.add("StrictBestFoundRuleName", found.split(":")[1].replace("_", "\\_"))
    num.add("StrictBestFoundRule", pct(float(np.mean(strict["tpr_unseen"][found]))))
    for name, score in (("Tree", "TREE_C"), ("Cnn", "C")):
        d = paired(strict["tpr_unseen"][score], strict["tpr_unseen"][found])
        num.add(f"Strict{name}FoundMinusRule", f"{100 * d[0]:+.1f} ({100 * d[1]:+.1f}, {100 * d[2]:+.1f}) points"
                .replace("-", "$-$").replace("+", "$+$"))
    dead = "outside:dead_reckoning"
    for score, tag in (("TREE_B", "Hand"), ("TREE_white", "White"), ("TREE_oracle", "Oracle")):
        num.add(f"FamDeadReckoningTree{tag}", auc(float(np.mean(rec.cell(s, dead, score)))))
    num.add("FamDeadReckoningReversedRule", auc(1.0 - float(np.mean(rec.cell(s, dead, "rule:turn_median")))))
    gulf, geo = STUDY["Gulf"], "2026-12-21_physbench_region_geotracknet"
    rest = [f for f in HELD_OUT if f != "dogleg"]
    for name, run, score in (("Geo", geo, "nll"), ("Tree", gulf, "TREE_C"), ("Rule", gulf, RULE)):
        num.add(f"GulfNoDogleg{name}", auc(float(np.mean([rec.cell(run, f"unseen:{f}@2", score) for f in rest]))))
        for fam in ("dogleg", "offset_hold", "detour"):
            num.add(f"Gulf{fam.title().replace('_', '')}{name}", auc(float(np.mean(rec.cell(run, f"unseen:{fam}@2", score)))))
    num.add("GulfHalfKnotGeoMinusTree", span(*paired(rec.held(geo, "nll", "0.5"), rec.held(gulf, "TREE_C", "0.5"))[:3]))
    num.add("GulfFourKnotGeoMinusTree", span(*paired(rec.held(geo, "nll", "4"), rec.held(gulf, "TREE_C", "4"))[:3]))
    num.add("GulfLogitSmooth", auc(float(np.mean(rec.held(gulf, "LR_C")))))
    st = rec.get("2026-12-22_benchmark_stats_v2", "stats.json")["result"]
    mid = st["quantiles"].index(0.5)
    for fam, tag in (("position_jump", "Pulse"), ("speed_step", "SpeedStep"), ("course_step", "CourseStep"),
                     ("drift", "Drift"), ("along", "Along"), ("cross", "Cross")):
        num.add(f"Shift{tag}", f"{st['largest_shift_km'][f'{fam}@2'][mid]:.2f}")
    box = st["fullest_boxes"][0]
    a = rec.get(gulf)["args"]["region"]
    num.add("GulfBoxIsFullest", "yes" if [box["south"], box["west"]] == [int(a[0]), int(a[1])] else "no")
    num.add("TestSharePerSeed", f"{100 * strict['config']['n_val'] / strict['config']['new_vessel_windows']:.0f}\\%")


JOINT_RUN = {"Cnn": "2026-12-22_joint_arm_cnn", "Gru": "2026-12-22_joint_arm_gru",
             "Transformer": "2026-12-22_joint_arm_transformer"}
JOINT_GROUPS = {"Held": ("unseen_by_budget", "unseen"), "Abrupt": ("abrupt_by_budget", "abrupt"),
                "New": ("new_steps_by_budget", "newsteps"), "Ramp": ("new_ramp_by_budget", "newramp")}
JOINT_DETECTORS = (("Boosted trees", "TREE_", "Cnn", "Tree"), ("Logistic regression", "LR_", "Cnn", "Logit"),
                   ("CNN", "", "Cnn", "Cnn"), ("GRU", "", "Gru", "Gru"), ("Transformer", "", "Transformer", "Transformer"))


def joint_table(rec: Records, num: Numbers) -> str:
    """Abrupt, smooth and joint training on three groups of test shapes, beside the best untrained rule."""
    for key, run in JOINT_RUN.items():
        new, old = rec.result(run), rec.result(ABRUPT_RUN[key])
        for table in ("auc_per_seed", "tpr_per_seed"):
            if any(new[table][c][n] != v for c in old[table] for n, v in old[table][c].items()):
                raise ValueError(f"{run} does not repeat the earlier run {ABRUPT_RUN[key]}")
    by = lambda key, group, score: rec.result(JOINT_RUN[key])[JOINT_GROUPS[group][0]]["2"][score]  # noqa: E731
    first = rec.result(JOINT_RUN["Cnn"])
    rules = [n for n in first["score_names"] if n.startswith("rule:")]
    best = {g: max(rules, key=lambda n: np.mean(by("Cnn", g, n))) for g in JOINT_GROUPS}  # noqa: B023

    def interval(key, group, quantity, a, b, flip=False):
        """Vessel interval of score a minus score b in one group, from the saved bootstrap and the seeds."""
        source = f"2026-12-22_vessel_intervals_joint_{key.lower()}_{JOINT_GROUPS[group][1]}"
        d = rec.get(source, "intervals.json")["result"]["auc_differences"][quantity]["vessels"]
        point, low, high = combine(d, np.subtract(by(key, group, a), by(key, group, b)))
        return (-point, -high, -low) if flip else (point, low, high)
    lines = []
    for label, prefix, key, tag in JOINT_DETECTORS:
        cells = []
        for group in ("Held", "Abrupt", "New"):
            vals = {a: float(np.mean(by(key, group, prefix + a))) for a in ("B2", "C", "E")}
            cells += [f"\\textbf{{{auc(v)}}}" if v == max(vals.values()) else auc(v) for v in vals.values()]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        for group in JOINT_GROUPS:
            for arm, name in (("B2", "Abrupt"), ("C", "Smooth"), ("E", "Joint")):
                num.add(f"J{group}{tag}{name}", auc(float(np.mean(by(key, group, prefix + arm)))))
            num.add(f"J{group}{tag}JointMinusRule", span(*interval(
                key, group, f"{prefix}E - best rule per draw", prefix + "E", best[group])))
        num.add(f"JHeld{tag}JointMinusSmooth", span(*interval(key, "Held", f"{prefix}E - {prefix}C", prefix + "E", prefix + "C")))
        num.add(f"JAbrupt{tag}JointMinusAbrupt", span(*interval(key, "Abrupt", f"{prefix}E - {prefix}B2", prefix + "E", prefix + "B2")))
        num.add(f"JNew{tag}AbruptMinusRule", span(*interval(
            key, "New", f"{prefix}B2 - best rule per draw", prefix + "B2", best["New"])))
        num.add(f"JNew{tag}AbruptMinusSmooth", span(*interval(
            key, "New", f"{prefix}C - {prefix}B2", prefix + "C", prefix + "B2", flip=True)))
    lines.append("\\midrule")
    lines.append("Best untrained rule & " + " & ".join(
        f"\\multicolumn{{3}}{{c}}{{{auc(float(np.mean(by('Cnn', g, best[g]))))}}}" for g in ("Held", "Abrupt", "New")) + " \\\\")
    for group in JOINT_GROUPS:
        num.add(f"J{group}Rule", auc(float(np.mean(by("Cnn", group, best[group])))))
        num.add(f"J{group}RuleName", best[group].split(":")[1].replace("_", "\\_"))
    four = lambda key, group, score: rec.result(JOINT_RUN[key])[JOINT_GROUPS[group][0]]["4"][score]  # noqa: E731
    for group in ("Held", "Abrupt", "New"):
        rule = max(rules, key=lambda n: np.mean(four("Cnn", group, n)))  # noqa: B023
        for label, prefix, key, tag in JOINT_DETECTORS:
            num.add(f"JFour{group}{tag}JointMinusRule", span(*paired(four(key, group, prefix + "E"), four(key, group, rule))[:3]))
    low = lambda key, group, score, b: rec.result(JOINT_RUN[key])[JOINT_GROUPS[group][0]][b][score]  # noqa: E731
    for b, word in (("0.5", "Half"), ("1", "One")):
        rule = max(rules, key=lambda n: np.mean(low("Cnn", "Abrupt", n, b)))  # noqa: B023
        for label, prefix, key, tag in JOINT_DETECTORS:
            num.add(f"J{word}Abrupt{tag}JointMinusRule", span(*paired(
                low(key, "Abrupt", prefix + "E", b), low(key, "Abrupt", rule, b))[:3]))
            num.add(f"J{word}Held{tag}JointMinusSmooth", span(*paired(
                low(key, "Held", prefix + "E", b), low(key, "Held", prefix + "C", b))[:3]))
    pulse = "abrupt:position_jump@2"
    pulse_rule = max(rules, key=lambda n: np.mean(rec.cell(JOINT_RUN["Cnn"], pulse, n)))
    for label, prefix, key, tag in JOINT_DETECTORS:
        num.add(f"JPulse{tag}JointMinusRule", span(*paired(
            rec.cell(JOINT_RUN[key], pulse, prefix + "E"), rec.cell(JOINT_RUN[key], pulse, pulse_rule))[:3]))
    num.add("JPulseRule", auc(float(np.mean(rec.cell(JOINT_RUN["Cnn"], pulse, pulse_rule)))))
    marks = [float(np.mean(v)) for c, d in first["auc_per_seed"].items() if c.startswith("newabrupt:") and c.endswith("@2")
             for n, v in d.items() if n.startswith("artifact:")]
    num.add("JNewMarkRange", f"{min(marks):.3f} to {max(marks):.3f}")
    cell = lambda c, score: float(np.mean(rec.cell(JOINT_RUN["Cnn"], c, score)))  # noqa: E731
    for c, tag in (("outside:dead_reckoning", "DeadReckoning"), ("hand:speed_spike", "SpeedSpike"),
                   ("hand:heading_jump", "CourseReversal"), ("hand:teleport", "Teleport")):
        num.add(f"JTreeJoint{tag}", auc(cell(c, "TREE_E")))
    num.add("JHeldTreeJointFound", pct(float(np.mean(first["tpr_unseen"]["TREE_E"]))))
    for c, tag in (("hand:speed_spike", "SpeedSpike"), ("hand:heading_jump", "CourseReversal"), ("hand:teleport", "Teleport")):
        num.add(f"HandBestRule{tag}", auc(max(cell(c, n) for n in rules)))
    offset = "unseen:offset_hold@2"
    num.add("JOffsetHoldRule", auc(max(cell(offset, n) for n in rules)))
    for label, prefix, key, tag in JOINT_DETECTORS:
        num.add(f"JOffsetHold{tag}Joint", auc(float(np.mean(rec.cell(JOINT_RUN[key], offset, prefix + "E")))))
    families = [c for c in first["auc_per_seed"] if c.startswith("unseen:") and c.endswith("@2") and "dogleg" not in c]
    if len(families) != 4:
        raise ValueError("expected four held-out smooth shapes without the dogleg")
    rest = lambda key, score: np.mean([rec.cell(JOINT_RUN[key], c, score) for c in families], axis=0)  # noqa: E731
    rule = max(rules, key=lambda n: rest("Cnn", n).mean())
    for label, prefix, key, tag in JOINT_DETECTORS:
        num.add(f"JNoDogleg{tag}JointMinusRule", span(*paired(rest(key, prefix + "E"), rest(key, rule))[:3]))
        num.add(f"JNoDogleg{tag}JointMinusSmooth", span(*paired(rest(key, prefix + "E"), rest(key, prefix + "C"))[:3]))
        for shape, word in (("detour", "Detour"), ("weave", "Weave")):
            c = f"unseen:{shape}@2"
            num.add(f"J{word}{tag}JointMinusSmooth", span(*paired(
                rec.cell(JOINT_RUN[key], c, prefix + "E"), rec.cell(JOINT_RUN[key], c, prefix + "C"))[:3]))
    # The oracle arm trains on the held-out smooth shapes, so it is a second arm that sees smooth spoofs only.
    for label, prefix, key, tag in JOINT_DETECTORS:
        for group in ("Abrupt", "New"):
            num.add(f"J{group}{tag}Oracle", auc(float(np.mean(by(key, group, prefix + "oracle")))))
            num.add(f"J{group}{tag}OracleMinusRule", span(*paired(by(key, group, prefix + "oracle"), by(key, group, best[group]))[:3]))
            if np.mean(by(key, group, prefix + "C")) >= np.mean(by(key, group, best[group])):
                raise ValueError(f"the smooth arm of {label} no longer trails the best rule on the {group} group")
    ramp_rule = max(rules, key=lambda n: np.mean(four("Cnn", "Ramp", n)))
    num.add("JFourRampRuleName", ramp_rule.split(":")[1].replace("_", "\\_"))
    for label, prefix, key, tag in JOINT_DETECTORS:
        num.add(f"JFourRamp{tag}JointMinusRule", span(*paired(four(key, "Ramp", prefix + "E"), four(key, "Ramp", ramp_rule))[:3]))
        num.add(f"JOneRamp{tag}JointMinusRule", span(*paired(
            low(key, "Ramp", prefix + "E", "1"), low(key, "Ramp", ramp_rule, "1"))[:3]))
        num.add(f"JHalfNew{tag}JointMinusRule", span(*paired(
            low(key, "New", prefix + "E", "0.5"), low(key, "New", max(rules, key=lambda n: np.mean(
                low("Cnn", "New", n, "0.5"))), "0.5"))[:3]))
    half_rule = max(rules, key=lambda n: np.mean(low("Cnn", "Held", n, "0.5")))
    for label, prefix, key, tag in JOINT_DETECTORS:
        num.add(f"JHalfHeld{tag}JointMinusRule", span(*paired(
            low(key, "Held", prefix + "E", "0.5"), low(key, "Held", half_rule, "0.5"))[:3]))
    for group in ("Held", "Abrupt", "New"):
        rule = max(rules, key=lambda n: np.mean(four("Cnn", group, n)))  # noqa: B023
        num.add(f"JFour{group}RuleName", rule.split(":")[1].replace("_", "\\_"))
    new_cells = [d for c, d in first["auc_per_seed"].items() if c.startswith("newabrupt:")]
    constant = [n for n in new_cells[0] if n.startswith("artifact:") and all(v == 0.5 for d in new_cells for v in d[n])]
    num.add("JNewMarkConstantCount", str(len(constant)))
    num.add("JNewMarkCount", str(sum(n.startswith("artifact:") for n in new_cells[0])))
    # The best detector that did not train on the held-out shapes, against the best rule, at every budget.
    gaps = {}
    for b in first["unseen_by_budget"]:
        top_rule = max(np.mean(first["unseen_by_budget"][b][n]) for n in rules)
        top = max(float(np.mean(rec.result(JOINT_RUN[key])["unseen_by_budget"][b][prefix + arm]))
                  for label, prefix, key, tag in JOINT_DETECTORS for arm in ("B", "B2", "C", "D", "white", "E"))
        gaps[b] = top - top_rule
    if not (0 < max(gaps.values()) < 0.1 and 0 < gaps["4"] < 0.02):
        raise ValueError(f"the gap between the best detector and the best rule left its stated bounds: {gaps}")
    # Statements that the text makes in words.
    sign = lambda key, c, a, b: float(np.mean(rec.cell(JOINT_RUN[key], c, a)) - np.mean(rec.cell(JOINT_RUN[key], c, b)))  # noqa: E731
    two = lambda key, group, score: float(np.mean(by(key, group, score)))  # noqa: E731
    words = [best["Held"] == "rule:distinct_speeds", best["Ramp"] == ramp_rule == "rule:speed_sd",
             max(rules, key=lambda n: np.mean(four("Cnn", "Held", n))) == "rule:speed_line_residual",
             all(two("Cnn", g, "LR_E") > two("Cnn", g, best[g]) for g in ("Abrupt", "New")),
             two("Cnn", "Held", "LR_E") < two("Cnn", "Held", best["Held"])]
    for key in ("Cnn", "Gru", "Transformer"):
        words += [sign(key, f"unseen:{f}@2", "E", "C") > 0 for f in ("offset_hold", "slowdown", "dogleg")]
        words += [sign(key, f"unseen:{f}@2", "E", "C") < 0 for f in ("detour", "weave")]
        words += [two(key, "Ramp", "E") > two(key, "Ramp", ramp_rule),
                  np.mean(four(key, "Ramp", "E")) < np.mean(four(key, "Ramp", ramp_rule)),
                  two(key, "New", "oracle") > two(key, "New", best["New"]),
                  two(key, "Abrupt", "oracle") < two(key, "Abrupt", best["Abrupt"])]
    for prefix in ("TREE_", "LR_"):
        g = "New"
        words += [two("Cnn", "Ramp", prefix + "E") < two("Cnn", "Ramp", ramp_rule),
                  np.mean(four("Cnn", "Ramp", prefix + "E")) < np.mean(four("Cnn", "Ramp", ramp_rule)),
                  two("Cnn", g, prefix + "oracle") < two("Cnn", g, best[g])] 
        words += [two("Cnn", "Abrupt", prefix + "oracle") < two("Cnn", "Abrupt", best["Abrupt"])]
    lead = {(b, g, tag): float(np.mean(low(key, g, prefix + "E", b)) - max(np.mean(low("Cnn", g, n, b)) for n in rules))
            for b in ("0.5", "1", "4") for g in JOINT_GROUPS for _, prefix, key, tag in JOINT_DETECTORS}
    nets = ("Cnn", "Gru", "Transformer")
    words += [lead["4", "Held", tag] < 0 for tag in ("Tree", "Logit", *nets)]
    words += [lead["4", g, tag] > 0 for g in ("Abrupt", "New") for tag in ("Tree", "Logit")]
    words += [lead["4", g, tag] < 0 for g in ("Abrupt", "New") for tag in nets]
    words += [lead["0.5", g, "Tree"] > 0 for g in ("Held", "Abrupt", "New")]
    words += [lead["0.5", "Abrupt", tag] < 0 for tag in nets] + [lead["1", "Ramp", tag] > 0 for tag in nets]
    words += [np.mean(low(key, "Held", "E", "0.5")) < np.mean(low(key, "Held", "C", "0.5")) for key in nets]
    if not all(words):
        raise ValueError(f"a statement in the text about the joint arm no longer holds: {words}")
    return "\n".join(lines) + "\n"


CONSTANT_RUN = "2026-12-23_constant"


def constant_table(rec: Records, num: Numbers) -> str:
    """The arm that trains on one constant added velocity, beside the arm that trains on the shape."""
    r = rec.get(CONSTANT_RUN, "constant.json")["result"]
    joint, groups, lines = rec.result(JOINT_RUN["Cnn"]), r["groups"], []
    if r["seeds"] != joint["config"]["seeds"]:
        raise ValueError("the constant control and the joint arm used other seeds")
    words = {"smooth": "Held", "abrupt": "Abrupt", "newsteps": "New"}
    arm = {"smooth": "C", "abrupt": "B2", "newsteps": "B2"}
    for label, det, tag in DETECTORS:
        cells = []
        for g, word in words.items():
            d = groups[g]["detectors"][det]
            k, own = (float(np.mean(d["auc"][a])) for a in ("K", arm[g]))
            cells += [auc(k), auc(own)]
            num.add(f"Const{word}{tag}", auc(k))
            num.add(f"Const{word}{tag}ShapeMinusConstant", span(*(d["shape arm - K"][x] for x in ("mean", "low", "high"))))
            num.add(f"Const{word}{tag}MinusRule", span(*(d["K - best rule"][x] for x in ("mean", "low", "high"))))
        c = {a: float(np.mean(groups["constant"]["detectors"][det]["auc"][a])) for a in ("K", "C", "B2", "E")}
        cells += [auc(c["K"]), auc(c["E"])]
        num.add(f"ConstOwn{tag}", auc(c["K"]))
        num.add(f"ConstOwn{tag}Joint", auc(c["E"]))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    best = {g: float(np.mean(d["best_rule_auc"])) for g, d in groups.items()}
    num.add("ConstOwnRule", auc(best["constant"]))
    marks = rec.get(CONSTANT_RUN + "_marks", "marks.json")["result"]
    if not marks["within_limits"]:
        raise ValueError("a mark rule left its limits on the constant spoof")
    num.add("ConstMarkRange", f"{min(marks['mean'].values()):.3f} to {max(marks['mean'].values()):.3f}")
    every = [d for g in words for d in groups[g]["detectors"].values()]
    k_auc = [float(np.mean(d["auc"]["K"])) for d in every]
    share = [d["share of the skill"] for d in every]
    lead = [d["shape arm - K"] for d in every]
    joint_own = [float(np.mean(d["auc"]["E"])) for d in groups["constant"]["detectors"].values()]
    own = [float(np.mean(d["auc"]["K"])) for d in groups["constant"]["detectors"].values()]
    nets = [float(np.mean(groups["constant"]["detectors"][n]["auc"][a])) for n in ("cnn", "gru", "transformer") for a in ("B2", "C", "E")]
    num.add("ConstArmRange", f"{min(k_auc):.3f} to {max(k_auc):.3f}")
    num.add("ConstLeadRange", f"{min(x['mean'] for x in lead):.3f} to {max(x['mean'] for x in lead):.3f}")
    num.add("ConstShareRange", f"{100 * min(share):.0f}\\% to {100 * max(share):.0f}\\%")
    num.add("ConstOwnRange", f"{min(own):.3f} to {max(own):.3f}")
    num.add("ConstOwnJointRange", f"{min(joint_own):.3f} to {max(joint_own):.3f}")
    num.add("ConstOwnNetworksRange", f"{min(nets):.3f} to {max(nets):.3f}")
    read = r["reading"]
    if not (read["reading"] == "K1" and read["constant_arm_above_the_best_rule"] == ["trees on newsteps"]
            and len(read["constant_velocity_found_above_chance"]) == 5 and max(joint_own) < 0.6):
        raise ValueError(f"the text on the constant control no longer holds: {read}")
    lines += ["\\midrule", "Best untrained rule & " + " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{auc(best[g])}}}" for g in (*words, "constant")) + " \\\\"]
    return "\n".join(lines) + "\n"


def joint_found_table(rec: Records, num: Numbers) -> str:
    """Share found at 1% false alarms with abrupt, smooth and joint training, beside the best rule at that point."""
    groups = {"Held": [f"unseen:{f}@2" for f, _ in SMOOTH_SHAPES], "New": [f"newabrupt:{f}@2" for f in ("diag_step", "box")],
              "Abrupt": [f"abrupt:{f}@2" for f in ("speed_step", "course_step", "position_jump")]}

    def found(key, group, score):
        return float(np.mean([rec.cell(JOINT_RUN[key], c, score, "tpr_per_seed") for c in groups[group]]))
    order, lines, share = ("Held", "Abrupt", "New"), [], {}
    for label, prefix, key, tag in JOINT_DETECTORS:
        share[tag] = {g: [found(key, g, prefix + a) for a in ("B2", "C", "E")] for g in order}
        lines.append(f"{label} & " + " & ".join(f"{100 * v:.1f}" for g in order for v in share[tag][g]) + " \\\\")
        num.add(f"JAbrupt{tag}JointFound", pct(share[tag]["Abrupt"][2]))
        num.add(f"JNew{tag}JointFound", pct(share[tag]["New"][2]))
    num.add("JHeldLogitJointFound", pct(share["Logit"]["Held"][2]))
    num.add("JHeldLogitSmoothFound", pct(share["Logit"]["Held"][1]))
    num.add("JAbruptCnnAbruptFound", pct(share["Cnn"]["Abrupt"][0]))
    nets_only = ("Cnn", "Gru", "Transformer")
    nets = [share[t][g][2] for t in nets_only for g in order]
    num.add("JNetJointFoundRange", f"{100 * min(nets):.1f}\\% to {100 * max(nets):.1f}\\%")
    rules = [n for n in rec.result(JOINT_RUN["Cnn"])["score_names"] if n.startswith("rule:")]
    num.add("JHeldRuleFound", pct(max(found("Cnn", "Held", n) for n in rules)))
    lines += ["\\midrule", "Best rule & " + " & ".join(
        f"\\multicolumn{{3}}{{c}}{{{100 * max(found('Cnn', g, n) for n in rules):.1f}}}" for g in order) + " \\\\"]
    kept = {t: [share[t][g][2] / share[t][g][0] for g in ("Abrupt", "New")] for t in share}
    if not (min(kept["Tree"]) > 0.5 and max(kept["Cnn"] + kept["Gru"]) < 0.5
            and all(share[t][g][2] < share[t][g][0] for t in ("Tree", *nets_only) for g in ("Abrupt", "New"))
            and all(share["Logit"][g][2] > share["Logit"][g][0] for g in ("Abrupt", "New"))):
        raise ValueError(f"the text on joint training at a low false alarm rate no longer holds: {share}")
    return "\n".join(lines) + "\n"


DETECTORS = (("Boosted trees", "trees", "Tree"), ("Logistic regression", "logistic", "Logit"), ("CNN", "cnn", "Cnn"),
             ("GRU", "gru", "Gru"), ("Transformer", "transformer", "Transformer"))
SMOOTH_SHAPES = (("offset_hold", "Offset"), ("detour", "Detour"), ("weave", "Weave"), ("slowdown", "Slowdown"), ("dogleg", "Dogleg"))


def matched_table(rec: Records, num: Numbers) -> str:
    """Smooth and step training with peak speed and displacement matched, on three groups of test shapes."""
    r = rec.get("2026-12-23_matched", "matched.json")["result"]
    if r["reading"]["reading"] != "M1" or len(r["reading"]["networks_that_agree"]) != 3:
        raise ValueError("the text says that all five detector types follow the shape with size matched")
    d, lines = r["differences"], []
    labels = DETECTORS
    groups = (("unseen", "Held"), ("steps", "Steps"), ("newsteps", "New"))
    for label, det, tag in labels:
        cells = []
        for g, name in groups:
            x = d[g]["detectors"][det]
            for pair, a, b, word in (("CM - BM", "CM", "BM", "Matched"), ("C - BS", "C", "BS", "Unmatched")):
                point, low, high = combine(x[pair]["vessels"], np.subtract(x["auc"][a], x["auc"][b]))
                num.add(f"{word}{name}{tag}", span(point, low, high))
                if word == "Matched":
                    smooth, steps = float(np.mean(x["auc"][a])), float(np.mean(x["auc"][b]))
                    cells += [f"\\textbf{{{auc(smooth)}}}" if smooth > steps else auc(smooth),
                              f"\\textbf{{{auc(steps)}}}" if steps > smooth else auc(steps), span(point, low, high)]
                    sign = 1 if g == "unseen" else -1
                    if sign * (low if sign > 0 else high) <= 0:
                        raise ValueError(f"the matched interval of {det} on {g} holds zero")
            num.add(f"StepsOnly{name}{tag}", auc(float(np.mean(x["auc"]["BS"]))))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\midrule", "Best untrained rule & " + " & ".join(
        f"\\multicolumn{{3}}{{c}}{{{auc(float(np.mean(d[g]['best_rule_auc'])))}}}" for g, _ in groups) + " \\\\"]
    left = r["reading"]["share_of_the_tree_lead_that_is_left"]
    num.add("MatchedLeadLeft", f"{100 * min(left.values()):.0f}\\%")
    num.add("MatchedKeptShare", pct_at_least(min(t["kept_share"]["CM"] for t in r["training"])))
    for arm, tag in (("C", "Smooth"), ("BS", "Steps"), ("CM", "MatchedSmooth"), ("BM", "MatchedSteps")):
        for key, name, digits in (("peak_knots", "Peak", 2), ("mean_knots", "Mean", 2), ("largest_shift_km", "Shift", 1),
                                  ("last_shift_km", "Last", 1)):
            v = np.mean([t["size_quantiles"][arm][key][2] for t in r["training"]])
            num.add(f"Size{tag}{name}", f"{v:.{digits}f}")
    cell = lambda f, det, arm: r["auc_per_seed"][f"unseen:{f}@2"][f"{det}_{arm}"]  # noqa: E731
    for f, name in SMOOTH_SHAPES:
        for _, det, tag in labels:
            p = {"trees": "TREE", "logistic": "LR"}.get(det, det)
            v = paired(cell(f, p, "CM"), cell(f, p, "BM"))
            num.add(f"MatchedShape{name}{tag}", span(*v[:3]))
            if (det == "trees" and v[1] <= 0) or (det not in ("trees", "logistic") and (
                    (f in ("detour", "weave") and v[1] <= 0) or (f == "dogleg" and v[2] >= 0))):
                raise ValueError(f"the text on the matched arms no longer holds for {det} on {f}")
    for g, name in groups[1:]:
        kept = [np.mean(np.subtract(x["auc"]["CM"], x["auc"]["BM"])) / np.mean(np.subtract(x["auc"]["C"], x["auc"]["BS"]))
                for det, x in d[g]["detectors"].items() if det in ("cnn", "gru", "transformer")]
        num.add(f"MatchedNetworksLeft{name}", f"{100 * min(kept):.0f}\\% to {100 * max(kept):.0f}\\%")
    by = r["group_by_budget"]
    for b, word in (("0.5", "Half"), ("1", "One"), ("4", "Four")):
        for g, name in groups:
            for _, det, tag in labels:
                p = {"trees": "TREE_", "logistic": "LR_"}.get(det, f"{det}_")
                num.add(f"Matched{word}{name}{tag}", span(*paired(by[g][b][p + "CM"], by[g][b][p + "BM"])[:3]))
    return "\n".join(lines) + "\n"


def strict_table(rec: Records, num: Numbers) -> str:
    """Smooth minus step training with four quantities matched, beside the control with two, on the same windows."""
    r = rec.get("2026-12-23_strict_matched", "matched.json")["result"]
    d, by, lines = r["differences"], r["group_by_budget"], []
    if r["reading"]["reading"] != "T2" or r["reading"]["networks_with_a_smooth_side_lead"]:
        raise ValueError("the text says that no network leads on the smooth shapes with four quantities matched")
    for label, det, tag in DETECTORS:
        cells, p = [], {"trees": "TREE", "logistic": "LR"}.get(det, det)
        for g, name in (("unseen", "Held"), ("steps", "Steps"), ("newsteps", "New")):
            x = d[g]["detectors"][det]
            for pair, a, b, word in (("CM4 - BM4", "CM4", "BM4", "Four"), ("CM2 - BM2", "CM2", "BM2", "Two")):
                point, low, high = combine(x[pair]["vessels"], np.subtract(x["auc"][a], x["auc"][b]))
                num.add(f"Strict{word}{name}{tag}", span(point, low, high))
                cells.append(span(point, low, high))
                sign = 1 if low > 0 else -1 if high < 0 else 0
                expected = -1 if g != "unseen" else 1 if word == "Two" or det in ("trees", "logistic") else \
                    -1 if det == "transformer" else 0
                if sign != expected:
                    raise ValueError(f"the text on {word} matched quantities no longer holds for {det} on {g}")
                num.add(f"Auc{word}{name}{tag}Smooth", auc(float(np.mean(x["auc"][a]))))
                num.add(f"Auc{word}{name}{tag}Steps", auc(float(np.mean(x["auc"][b]))))
            for b, word in (("0.5", "Half"), ("1", "One"), ("4", "Four")):
                num.add(f"StrictFour{word}{name}{tag}", span(*paired(by[g][b][p + "_CM4"], by[g][b][p + "_BM4"])[:3]))
        for f, name in SMOOTH_SHAPES:
            c = r["auc_per_seed"][f"unseen:{f}@2"]
            num.add(f"StrictShape{name}{tag}", span(*paired(c[p + "_CM4"], c[p + "_BM4"])[:3]))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        auc_of, prefix = {k: np.asarray(v) for k, v in d["unseen"]["detectors"][det]["auc"].items()}, f"{p}_"
        smooth, steps = paired(auc_of["CM4"], auc_of["CM2"]), paired(auc_of["BM4"], auc_of["BM2"])
        num.add(f"StrictSmoothArm{tag}", span(*smooth[:3]))
        num.add(f"StrictStepArm{tag}", span(*steps[:3]))
        most = [np.mean([r["auc_per_seed"][f"unseen:{f}@2"][prefix + arm] for f, _ in SMOOTH_SHAPES if f != "dogleg"], axis=0)
                for arm in ("CM4", "BM4")]
        num.add(f"StrictNoDogleg{tag}", span(*paired(*most)[:3]))
        found = [np.mean([r["tpr_per_seed"][f"unseen:{f}@2"][prefix + arm] for f, _ in SMOOTH_SHAPES], axis=0)
                 for arm in ("CM4", "BM4")]
        num.add(f"StrictFound{tag}Smooth", f"{100 * found[0].mean():.1f}\\%")
        num.add(f"StrictFound{tag}Steps", f"{100 * found[1].mean():.1f}\\%")
        low_high = lambda g, b: paired(by[g][b][prefix + "CM4"], by[g][b][prefix + "BM4"])[1:3]  # noqa: E731
        words = [low_high("newsteps", "4")[1] < 0]
        if det in ("trees", "logistic"):
            words += [low_high("unseen", b)[0] > 0 and low_high("newsteps", b)[1] < 0 for b in ("0.5", "1", "2", "4")]
        else:
            shape = lambda f: paired(*(r["auc_per_seed"][f"unseen:{f}@2"][prefix + arm] for arm in ("CM4", "BM4")))  # noqa: E731
            words += [low_high("unseen", "4")[1] < 0, steps[1] > 0, shape("dogleg")[2] < 0, shape("detour")[1] > 0, shape("weave")[1] > 0]
        half = paired(*(rec.get("2026-12-23_matched", "matched.json")["result"]["group_by_budget"]["newsteps"]["0.5"][prefix + arm]
                        for arm in ("CM", "BM")))
        words.append(half[2] < 0 if det in ("trees", "logistic") else half[1] > 0)
        if det in ("cnn", "gru"):
            words += [low_high("unseen", "0.5")[0] > 0, low_high("unseen", "1")[0] > 0, low_high("newsteps", "0.5")[0] > 0,
                      smooth[1] < 0 < smooth[2], paired(*most)[1] > 0, paired(*found)[1] > 0]
        if not all(words):
            raise ValueError(f"a detail in the text on four matched quantities no longer holds for {det}: {words}")
    for folder in ("2026-12-23_matched", "2026-12-23_strict_matched"):       # "within 0.1 at every budget, 0.03 at 4 knots"
        for b, scores in rec.get(folder, "matched.json")["result"]["group_by_budget"]["unseen"].items():
            mean = {k: float(np.mean(v)) for k, v in scores.items() if not k.startswith("artifact:")}
            best = max(v for k, v in mean.items() if k.startswith("rule:"))
            if max(v for k, v in mean.items() if not k.startswith("rule:")) - best >= (0.03 if b == "4" else 0.1):
                raise ValueError(f"the text on the distance to the best rule no longer holds in {folder} at {b} knots")
    num.add("StrictKeptShare", pct_at_least(min(t["kept_share"]["CM4"] for t in r["training"])))
    for arm, tag in (("CM4", "Four"), ("CM2", "Two")):
        num.add(f"StrictDrift{tag}", f"{100 * np.mean([t['families'][arm]['drift'] for t in r['training']]):.0f}\\%")
    course = [rec.get(f"2026-12-23_strict_matched_time_course_seed{s}", "time_course.json")["result"] for s in r["seeds"]]
    if any(c["kept_share"] != t["kept_share"] for c, t in zip(course, r["training"], strict=True)):
        raise ValueError("the rebuilt training sets are not those of the strict matched study")
    for arm, tag in (("BM4", "Four"), ("BM2", "Two")):
        num.add(f"StrictOnset{tag}", f"{np.mean([c['quantiles'][arm]['onset'][2] for c in course]):.2f}")
        num.add(f"StrictChanged{tag}", f"{100 * np.mean([c['quantiles'][arm]['changed_share'][2] for c in course]):.0f}\\%")
    for arm, tag in (("CM4", "FourSmooth"), ("BM4", "FourSteps"), ("CM2", "TwoSmooth"), ("BM2", "TwoSteps")):
        for key, name, digits in (("peak_knots", "Peak", 2), ("mean_knots", "Mean", 2), ("largest_shift_km", "Shift", 1),
                                  ("last_shift_km", "Last", 1)):
            num.add(f"Size{tag}{name}", f"{np.mean([t['size_quantiles'][arm][key][2] for t in r['training']]):.{digits}f}")
    return "\n".join(lines) + "\n"


def matched_review_numbers(rec: Records, num: Numbers) -> None:
    """Time course of the matched spoofs, and the exploratory checks of the review (three seeds)."""
    course = [rec.get(f"2026-12-23_matched_time_course_seed{s}", "time_course.json")["result"] for s in range(20, 25)]
    for c, s in zip(course, rec.get("2026-12-23_matched", "matched.json")["result"]["training"], strict=True):
        if c["kept_share"] != s["kept_share"]:
            raise ValueError("the rebuilt training sets are not those of the matched study")
    for arm, tag in (("BS", "Steps"), ("BM", "MatchedSteps")):
        num.add(f"Onset{tag}", f"{np.mean([c['quantiles'][arm]['onset'][2] for c in course]):.2f}")
        num.add(f"Changed{tag}", f"{100 * np.mean([c['quantiles'][arm]['changed_share'][2] for c in course]):.0f}\\%")
    from coves.physbench.matched import GROUPS

    planned = rec.get("2026-12-23_strict_matched", "matched.json")["result"]["auc_per_seed"]
    planned = {cell.split(":")[1]: v for cell, v in planned.items()}
    for file in ("cnn4.json", "cnnc2.json"):             # the planned run repeats the three seeds of the review
        for key, v in rec.get("2026-12-23_matched_review_exploratory", file).items():
            _, shape, budget, name = key.split("|")
            if planned[f"{shape}@{budget}"][name][:3] != v:
                raise ValueError(f"the planned run does not repeat the review check {key}")

    def lead(file, group, det, a, b):
        r = rec.get("2026-12-23_matched_review_exploratory", file)
        mean = lambda arm: np.mean([r[f"{group}|{f}|2|{det}_{arm}"] for f in GROUPS[group]], axis=0)  # noqa: E731
        return paired(mean(a), mean(b))
    for tag, file, group, det, a, b in (
            ("EdgeHeldTree", "cnn.json", "unseen", "TREE", "RA", "ST"), ("EdgeHeldLogit", "cnn.json", "unseen", "LR", "RA", "ST"),
            ("EdgeHeldCnn", "cnn.json", "unseen", "cnn", "RA", "ST"), ("EdgeHeldGru", "gru.json", "unseen", "gru", "RA", "ST"),
            ("EdgeNewTree", "cnn.json", "newsteps", "TREE", "RA", "ST"), ("EdgeNewLogit", "cnn.json", "newsteps", "LR", "RA", "ST"),
            ("EdgeNewCnn", "cnn.json", "newsteps", "cnn", "RA", "ST"), ("EdgeNewGru", "gru.json", "newsteps", "gru", "RA", "ST")):
        v = lead(file, group, det, a, b)
        num.add(f"Review{tag}", span(*v[:3]))
        firm = tag != "EdgeHeldCnn"
        if (v[1] > 0 or v[2] < 0) != firm:
            raise ValueError(f"the text on the review check {tag} no longer holds: {v}")


def published_audit(rec: Records, num: Numbers) -> str:
    """Untrained scores on the released benchmark of Hwang et al., beside the best model of their Table 6."""
    first = rec.get("2026-12-22_hwang_audit", "audit.json")["result"]
    r = rec.get("2026-12-22_hwang_audit_v2", "audit.json")["result"]      # the same audit with two more conventions
    if any(r["point_rules"][k][n] != v for k, d in first["point_rules"].items() for n, v in d.items()) or any(
            r[k] != first[k] for k in ("labels", "split", "grid", "motion", "paper_table6")):
        raise ValueError("the second audit run does not repeat the first")
    best, lines = r["paper_table6"], []
    rows = (("a1", "Point", "cross_track_km", "Cross-track distance", "PointRule"),
            ("a2", "Route", "speed_off_grid", "Off-grid speed (mark)", "RouteMark"),
            ("a2", "Route", "speed_change", "Speed change", "RouteSpeed"))
    for kind, label, rule, name, tag in rows:
        for t, length in (("T12", "Short"), ("T24", "Long")):
            mean = r["point_rules"][f"{kind}_{t}_5pct"][rule]["mean"]
            paper = best[f"{kind}_{t}"]
            cells = [auc(mean["auroc"]), auc(mean["average_precision"]), auc(paper["auroc"] / 100), auc(paper["auprc"] / 100)]
            lines.append(f"{label}, {t[1:]} & {name} & " + " & ".join(cells) + " \\\\")
            num.add(f"Hw{tag}{length}Auc", auc(mean["auroc"]))
            num.add(f"Hw{tag}{length}Ap", auc(mean["average_precision"]))
            if tag != "RouteSpeed":
                num.add(f"Hw{label}Best{length}Auc", auc(paper["auroc"] / 100))
                num.add(f"Hw{label}Best{length}Ap", auc(paper["auprc"] / 100))
        if tag != "RouteSpeed":
            lines.append("\\addlinespace")
    for t, length in (("T12", "Short"), ("T24", "Long")):
        zero = r["point_rules"][f"a1_{t}_5pct"]["cross_track_km_zero_ends"]["mean"]
        num.add(f"HwPointRuleZeroEnds{length}Auc", auc(zero["auroc"]))
        num.add(f"HwRouteTenthGrid{length}Auc", auc(r["point_rules"][f"a2_{t}_5pct"]["speed_off_tenth_grid"]["mean"]["auroc"]))
        mean_gap = r["motion"][t]["mean"]["median_gap_knots"]
        num.add(f"HwGapMeanClean{length}", f"{mean_gap['clean']:.2f}")
        num.add(f"HwGapMeanInjection{length}", f"{mean_gap['a2_injection_phase']:.2f}")
        num.add(f"HwGapMeanRecovery{length}", f"{mean_gap['a2_recovery_phase']:.2f}")
        five = r["labels"][f"a2_{t}_5pct"]
        num.add(f"HwRouteLabeledFive{length}", f"{five['windows'] - five['normal_windows']:,}")
        num.add(f"HwRouteUnlabeledFive{length}", f"{five['modified_outside_ratio']:,}")
        lab, split = r["labels"], r["split"]
        for ratio, tag in (("10pct", "Ten"), ("5pct", "Five"), ("1pct", "One")):
            num.add(f"HwModifiedNormal{tag}{length}", pct(lab[f"a1_{t}_{ratio}"]["modified_share_of_normal"]))
        num.add(f"HwModifiedCount{length}", f"{lab[f'a1_{t}_10pct']['modified_for_other_type']:,}")
        num.add(f"HwNormalCount{length}", f"{lab[f'a1_{t}_10pct']['normal_windows']:,}")
        num.add(f"HwVoyageShared{length}", f"{100 * split[f'a1_{t}']['mean']['voyage_in_train']:.0f}\\%")
        grid, gap = r["grid"][t]["time_steps"], r["motion"][t]["end"]["median_gap_knots"]
        num.add(f"HwOffGridRoute{length}", pct(grid["a2_points"]))
        num.add(f"HwOffGridClean{length}", pct(grid["clean_windows"]))
        num.add(f"HwGapClean{length}", f"{gap['clean']:.2f}")
        phases = {k: v for k, v in gap.items() if "recover" in k or "inject" in k}
        for k, v in phases.items():
            num.add(f"HwGap{'Recovery' if 'recover' in k else 'Injection'}{length}", f"{v:.2f}")
        for labels, tag in (("released", "Released"), ("cleaned", "Cleaned")):
            w = r["window_rules"][f"a2_{t}_1pct"][labels]["roughness_max"]["mean"]
            num.add(f"HwRoughFoundOne{tag}{length}", pct(w["detection_at_1pct_false_alarms"]))
    if not all(r["window_values_identical_a1_a2"].values()):
        raise ValueError("the audit no longer finds identical windows in the two files")
    return "\n".join(lines).removesuffix("\\addlinespace") + "\n"


def wilson(k: int, n: int) -> str:
    """95% Wilson interval of a share, in percent."""
    z, p = 1.959964, k / n
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return " to ".join(pct(float(v / (1 + z * z / n))) for v in (mid - half, mid + half))


def stale_numbers(rec: Records, num: Numbers) -> None:
    """The recheck of the position jumps: records of the same vessel that appear a second time."""
    r = rec.get("2026-12-23_event_stale_v3", "stale.json")["result"]
    first = rec.get("2026-12-23_event_stale", "stale.json")["result"]
    if any(r["days"][d][k] != v for d in first["days"] for k, v in first["days"][d].items()):
        raise ValueError("the last run of the stale-record recheck does not repeat the first")
    if not r["reading"]["S1"]:
        raise ValueError("the text says that most jumps look like stale records, and Reading S1 does not hold")
    for day, tag in (("event", "Event"), ("next_day", "Next"), ("control4", "January"), ("control1", "October")):
        d, w = r["days"][day], r["windows"][day]
        num.add(f"Stale{tag}Share", pct(d["share_of_jumps_in_stale_excursions"]))
        num.add(f"Stale{tag}EarlierOnly", pct(d["jumps_in_earlier_only_excursions"] / d["jumps"]))
        num.add(f"Stale{tag}OtherVessel", pct(d["share_on_the_path_of_another_vessel"]))
        num.add(f"Stale{tag}Copies", pct(d["share_of_jumps_in_exact_copy_excursions"]))
        num.add(f"Stale{tag}Returning", pct(d["share_of_jumps_in_excursions"]))
        num.add(f"Stale{tag}ShortJumps", pct(d["jumps_of_at_most_55_s_in_stale_excursions"] / d["jumps_of_at_most_55_s"]))
        num.add(f"Stale{tag}VesselsLeft", str(d["vessels_with_jump_without_stale"]))
        num.add(f"Stale{tag}VesselShareLeft", pct(d["vessels_with_jump_without_stale"] / d["vessels"]))
        num.add(f"Stale{tag}Windows", pct(w["removed"]["all"]["share"]))
        num.add(f"Stale{tag}WindowsNoJump", pct(w["removed"]["no_jump"]["share"]))
        x = d["exploratory"]
        num.add(f"Stale{tag}MostlyStale", str(x["vessels_with_at_least_half_of_their_jumps_stale"]))
        num.add(f"Stale{tag}TwoVessels", pct(x["most_jumps_of_two_vessels"] / d["jumps"]))
        num.add(f"Stale{tag}FullPath", pct(x["share_of_jumps_stale_if_the_path_keeps_excursion_fixes"]))
        num.add(f"Stale{tag}Turned", pct(x["share_of_turned_excursions_on_own_earlier_path"]))
        num.add(f"Stale{tag}RestCopies", pct(x["share_of_jumps_in_exact_copy_excursions_with_vessels_at_rest"]))
        num.add(f"Stale{tag}EqualEarlier", str(x["equal_spans_earlier_only_excursions"]))
        num.add(f"Stale{tag}EqualLater", str(x["equal_spans_later_only_excursions"]))
        num.add(f"Stale{tag}NoExcursionVessels", str(x["vessels_with_jump_without_any_excursion"]))
        num.add(f"Stale{tag}NoExcursionWindows", pct(w["all_excursions_removed"]["all"]["share"]))
        if x["stale_single_fixes_of_a_moving_vessel"]:
            for key, name in (("speed_as_the_old_fix_nearby", "SpeedOld"), ("course_as_the_old_fix_nearby", "CourseOld"),
                              ("speed_as_the_fix_before_the_jump", "SpeedBefore"),
                              ("course_as_the_fix_before_the_jump", "CourseBefore")):
                num.add(f"Stale{tag}{name}", f"{100 * x[key]:.0f}\\%")
        num.add(f"Stale{tag}WindowsWithJump", str(w["removed"]["windows_with_jump"]))
    top = [r["days"][d]["most_common_copy_lags"][0] for d in ("event", "next_day")]
    if top[0]["seconds"] != top[1]["seconds"]:
        raise ValueError("the most common lag of the copied records differs between the two days")
    num.add("StaleLag", f"{top[0]['seconds']:,}")
    num.add("StaleEventLagVessels", str(top[0]["vessels"]))
    num.add("StaleNextLagVessels", str(top[1]["vessels"]))
    num.add("StaleVesselsOnBothDays", f"{r['vessels_on_event_and_next_day']:,}")


def event_table(rec: Records, num: Numbers) -> str:
    """Share of windows above the 2023 threshold on the day of the reported event and on the next day."""
    r = rec.get("2026-12-22_event_study_v2a", "study.json")["result"]
    s, sets = r["scores"], r["sets"]
    first, again = (rec.get(f"2026-12-22_event_study{v}", "study.json")["result"] for v in ("", "_v2b"))
    plain = lambda v: {k: x for k, x in v.items() if k != "extra"} if isinstance(v, dict) else v  # noqa: E731
    if any(plain(again["scores"][n][k]) != v for n, row in first["scores"].items() for k, v in row.items()):
        raise ValueError("the run with the earlier training pool does not repeat the first event study")
    consistent = ("TREE_B2", "TREE_C", "TREE_E", "CNN_B2", "CNN_C")
    if not r["readings"]["E1"] or any(s[n]["responds"] for n in consistent):
        raise ValueError("the text says that the motion gap rule responds, and that no rule on reported motion "
                         "and no detector trained on consistent spoofs does")
    if not all(s[n]["responds"] for n in ("TREE_B", "TREE_D")):
        raise ValueError("the text says that trees trained on hand-coded spoofs and on the mix respond")
    if s["rule:motion_gap_max"]["event"]["jump"]["share"] != 1:
        raise ValueError("the motion gap rule no longer flags every window with a jump")
    if any(v["extra"]["next_day"]["responds"] for v in s.values()):
        raise ValueError("a score now responds against the next day, and the text says that none does")
    share = lambda v: f"{100 * v:.1f}"  # noqa: E731
    rows = (("rule:motion_gap_max", "Motion gap rule", "EventGap"),
            ("TREE_B", "Trees, hand-coded", "EventTreeHand"), ("TREE_C", "Trees, smooth", "EventTreeSmooth"),
            ("TREE_B2", "Trees, abrupt", "EventTreeAbrupt"), ("TREE_E", "Trees, joint", "EventTreeJoint"),
            ("CNN_C", "CNN, smooth", "EventCnnSmooth"), ("CNN_B2", "CNN, abrupt", "EventCnnAbrupt"))
    lines = []
    for key, label, tag in rows:
        e = s[key]["event"]["all"]
        after = s[key]["extra"]["next_day"]["shares"]
        cells = [share(s[key]["control4"]), *(f"{share(x['share'])} ({share(x['low'])}, {share(x['high'])})"
                                              for x in (e, after["all"])), share(s[key]["event"]["no_jump"]["share"])]
        num.add(f"{tag}Next", f"{share(after['all']['share'])}\\%")
        num.add(f"{tag}Jump", f"{share(s[key]['event']['jump']['share'])}\\%")
        per_seed = s[key].get("per_seed", {}).get("event", {}).get("jump")
        if per_seed:
            num.add(f"{tag}JumpRange", f"{share(min(per_seed))}\\% to {share(max(per_seed))}\\%")
        num.add(f"{tag}NextNoJump", f"{share(after['no_jump']['share'])}\\%")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        num.add(f"{tag}Event", f"{share(e['share'])}\\%")
        num.add(f"{tag}EventInterval", f"{share(e['low'])}\\% to {share(e['high'])}\\%")
        num.add(f"{tag}Normal", f"{share(s[key]['control4'])}\\%")
        num.add(f"{tag}NoJump", f"{share(s[key]['event']['no_jump']['share'])}\\%")
    quiet = [s[k]["event"]["all"]["share"] for k in s if k.startswith("rule:") and k.split(":")[1] in r["readings"]["reported_motion_rules"]]
    num.add("EventReportedRulesRange", f"{share(min(quiet))}\\% to {share(max(quiet))}\\%")
    num.add("EventCnnSmoothRatio", f"{s['CNN_C']['event']['all']['share'] / s['CNN_C']['control4']:.1f}")
    num.add("EventCnnAbruptRatio", f"{s['CNN_B2']['event']['all']['share'] / s['CNN_B2']['control4']:.1f}")
    num.add("EventReportedRulesCount", str(len(quiet)))
    gap = s["rule:motion_gap_max"]
    after = [s[k]["extra"]["next_day"]["shares"]["all"]["share"] for k in s
             if k.startswith("rule:") and k.split(":")[1] in r["readings"]["reported_motion_rules"]]
    num.add("EventReportedRulesNextRange", f"{share(min(after))}\\% to {share(max(after))}\\%")
    num.add("EventGapNextRatio", f"{gap['event']['all']['share'] / gap['extra']['next_day']['shares']['all']['share']:.1f}")
    own = gap["extra"]["next_day"]["own_thresholds"]["event"]["all"]
    num.add("EventGapOwnThreshold", f"{share(own['share'])}\\% ({share(own['low'])}\\% to {share(own['high'])}\\%)")
    num.add("EventGapRatio", f"{gap['event']['all']['share'] / gap['control4']:.1f}")
    for key, tag in (("event", "Event"), ("control1", "ControlOne"), ("control4", "ControlFour"),
                     ("next_day", "NextDay")):
        num.add(f"{tag}Windows", f"{sets[key]['subsets']['all']['windows']:,}")
        num.add(f"{tag}WindowVessels", f"{sets[key]['subsets']['all']['vessels']:,}")
    num.add("EventJumpWindows", str(sets["event"]["subsets"]["jump"]["windows"]))
    num.add("NextDayJumpWindows", str(sets["next_day"]["subsets"]["jump"]["windows"]))
    num.add("EventGapNoJumpLate", f"{share(gap['event']['no_jump_late']['share'])}\\%")
    num.add("EventGapLate", f"{share(gap['event']['late']['share'])}\\%")
    num.add("EventGapEarly", f"{share(gap['event']['early']['share'])}\\%")
    num.add("EventTreeMixEvent", f"{share(s['TREE_D']['event']['all']['share'])}\\%")
    num.add("EventTreeMixNormal", f"{share(s['TREE_D']['control4'])}\\%")
    num.add("EventSpeedMaxNormal", f"{share(s['rule:speed_max']['control4'])}\\%")
    num.add("EventFilterRejects", pct(sets["event"]["share_failing_passes_filter"]))
    if not rec.get("2026-12-22_event_gate", "gate.json")["result"]["verdict"]["visible"]:
        raise ValueError("the gate no longer finds the event visible against the two days of 2023")
    g = rec.get("2026-12-22_event_gate_v3", "gate.json")["result"]
    if g["verdict"]["visible"]:
        raise ValueError("the gate now finds the event visible against the next day too")
    num.add("GateNextRatio", f"{g['verdict']['ratio_part']['ratio']:.1f}")
    num.add("GatePlaceholderCount", str(g["rule"]["placeholder_identifiers_removed"]))
    num.add("GateStepLimitMinutes", f"{g['rule']['max_gap_s'] / 60:g}")
    for day in g["days"]:
        tag = {"AIS_2024_12_31": "GateEvent", "AIS_2023_01_01": "GateJanuary", "AIS_2023_10_01": "GateOctober",
               "ais-2025-01-01": "GateNext"}[day["day"]]
        num.add(f"{tag}Vessels", f"{day['vessels_in_box']:,}")
        num.add(f"{tag}Jumping", f"{day['vessels_with_jump']:,}")
        num.add(f"{tag}JumpShare", pct(day["share_of_vessels_with_jump"]))
        num.add(f"{tag}EveningShare", f"{100 * sum(day['jumps_by_utc_hour'][19:]) / day['jumps']:.0f}\\%")
        num.add(f"{tag}MedianJump", f"{day['jump_km']['p50']:.0f}~km")
        num.add(f"{tag}ShortSteps", pct(day["share_of_steps_of_at_most_55_s"]))
        num.add(f"{tag}ShortJumps", pct(day["share_of_jumps_of_at_most_55_s"]))
        num.add(f"{tag}MinuteJumping", str(day["vessels_with_jump_of_at_least_60_s"]))
        num.add(f"{tag}SameTenMinutes", str(day["max_vessels_same_10min_bin"]))
        num.add(f"{tag}JumpInterval", wilson(day["vessels_with_jump"], day["vessels_in_box"]))
        num.add(f"{tag}Placeholders", str(day["placeholder_ids_in_box"]))
        num.add(f"{tag}KeepOneCoordinate", pct(day["share_of_jumps_keeping_one_coordinate"]))
    return "\n".join(lines) + "\n"


def stats_numbers(rec: Records, num: Numbers) -> str:
    """Descriptive numbers of the benchmark, and the table of how far each family moves a track."""
    st = rec.get("2026-12-22_benchmark_stats", "stats.json")["result"]
    mid = st["quantiles"].index(0.5)
    for key, tag in (("dev", "Dev"), ("strict", "Strict")):
        shape = st[key]["shape"]
        num.add(f"{tag}StepSeconds", f"{shape['step_seconds'][mid]:.0f}")
        num.add(f"{tag}DurationMinutes", f"{shape['duration_minutes'][mid]:.0f}")
        num.add(f"{tag}MedianSpeed", f"{shape['median_speed_knots'][mid]:.1f}")
        num.add(f"{tag}ExtentKm", f"{shape['extent_km'][mid]:.0f}")
        num.add(f"{tag}CappedTwo", pct(st[key]["capped"]["2"]))
        num.add(f"{tag}CappedFour", pct(st[key]["capped"]["4"]))
    if st["dev"]["windows"] != rec.result(STUDY["Strict"])["config"]["pool_n"]:
        raise ValueError("the statistics and the studies use different development pools")
    num.add("StrictSetVessels", f"{st['strict']['vessels']:,}")
    num.add("GridMarkShare", pct(st["dev"]["grid_marks"]["either"]))
    ties = [v["genuine_at_top"] for v in st["geotracknet_ties"].values()]
    num.add("GeoTieShareRange", f"{100 * min(ties):.1f}\\% to {100 * max(ties):.1f}\\%")
    num.add("GeoTieSeedsAboveOnePercent", str(sum(t > 0.01 for t in ties)))
    lines = []
    for fam in HELD_OUT:
        vals = [st["largest_shift_km"][f"{fam}@{b}"][mid] for b in ("0.5", "1", "2", "4")]
        lines.append(f"{FAMILY_LABEL[fam]} & " + " & ".join(f"{v:.2f}" for v in vals) + " \\\\")
        num.add(f"Shift{fam.title().replace('_', '')}", f"{vals[2]:.2f}")
    return "\n".join(lines) + "\n"


def example(cache: Path, index_seed: int = 0) -> str:
    """One genuine window with a smooth and a hand-coded spoof of it, in km from the first fix."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from coves.physbench.spoofs import spoof_window
    from coves.physbench.windows import COG, SEC, SOG, local_km

    d = np.load(cache)
    w = d["windows"]
    km = local_km(w)
    speed = np.median(w[..., SOG], -1)
    extent = np.ptp(km, axis=1).max(-1)
    ok = np.flatnonzero((speed > 8) & (speed < 12) & (extent > 8) & (extent < 15))
    i = int(ok[np.random.default_rng(index_seed).integers(len(ok))])
    g = w[i]
    smooth = spoof_window(g, "detour", 2.0, np.random.default_rng(1))
    hand = spoof_window(g, "teleport", 2.0, np.random.default_rng(1))
    cols = [(g[:, SEC] - g[0, SEC]) / 60.0]
    for x in (g, smooth, hand):
        k = local_km(np.stack([g[0], *x])[None])[0, 1:]
        cols += [k[:, 0], k[:, 1], x[:, SOG], x[:, COG]]
    names = "minute " + " ".join(f"{a}_{b}" for a in ("genuine", "smooth", "hand") for b in ("east", "north", "speed", "course"))
    return names + "\n" + "\n".join(" ".join(f"{v:.4f}" for v in row) for row in np.stack(cols, 1)) + "\n"


def sign_of(text: str) -> str:
    """'+', '-' or '0' for a printed difference with its interval, where '0' means that the interval holds zero."""
    value = re.fullmatch(r"(\S+) \((\S+), (\S+)\)", text.replace("$", ""))
    if not value:
        raise ValueError(f"{text!r} is not a difference with an interval")
    low, high = float(value.group(2)), float(value.group(3))
    return "+" if low > 0 else "-" if high < 0 else "0"


# What the text of the appendix says about its tables. Each row names a table row and gives the sign for
# the trees, the logistic regression, the CNN, the GRU and the Transformer. A dot means that the text is silent.
TEXT_SIGNS = {
    "JHalfHeld{}JointMinusRule": "+-+++", "JHeld{}JointMinusRule": "+-+++", "JFourHeld{}JointMinusRule": "--.0-",
    "JHalfAbrupt{}JointMinusRule": "++---", "JOneAbrupt{}JointMinusRule": "++++0", "JAbrupt{}JointMinusRule": "+++++",
    "JFourAbrupt{}JointMinusRule": "++0--", "JHalfNew{}JointMinusRule": "++++0", "JNew{}JointMinusRule": "+++++",
    "JFourNew{}JointMinusRule": "++---", "JOneRamp{}JointMinusRule": "0-+++", "JRamp{}JointMinusRule": "--+++",
    "JFourRamp{}JointMinusRule": "-----", "JPulse{}JointMinusRule": "++---",
    "JHeld{}JointMinusSmooth": "..+++", "JNoDogleg{}JointMinusSmooth": "..+++",
    "MatchedShapeDetour{}": "+++++", "MatchedShapeWeave{}": "+++++", "MatchedShapeSlowdown{}": "+++00",
    "MatchedShapeOffset{}": "++000", "MatchedShapeDogleg{}": "+----",
    "StrictShapeDetour{}": "+.+++", "StrictShapeWeave{}": "+.+++", "StrictShapeSlowdown{}": "+.0--",
    "StrictShapeOffset{}": "+.+0-", "StrictShapeDogleg{}": "+----", "StrictNoDogleg{}": "..++.",
    "MatchedFourHeld{}": "++000", "MatchedOneNew{}": "--000", "MatchedHalfNew{}": "--+++", "MatchedHalfSteps{}": "--+00",
    "StrictFourHalfHeld{}": "++++0", "StrictFourOneHeld{}": "++++0", "StrictFourFourHeld{}": "++---",
    "StrictFourHalfNew{}": "--++.", "StrictFourOneNew{}": "--+..", "StrictFourFourNew{}": "-----",
}


def check_text_signs(items: dict[str, str]) -> None:
    """Stop the build when a table no longer shows the sign that the appendix states."""
    for name, signs in TEXT_SIGNS.items():
        for detector, want in zip(("Tree", "Logit", "Cnn", "Gru", "Transformer"), signs):
            got = sign_of(items[name.format(detector)]) if want != "." else want
            if got != want:
                raise ValueError(f"{name.format(detector)} has sign {got}, and the text says {want}")


PUBLISHED = "2026-12-23_detector_"
LONG = "agrebi_absolute_norm_long_arms"  # trained later, with all three arms
PUBLISHED_GROUPS = {"Held": ("smooth", HELD_OUT), "Abrupt": ("abrupt", ABRUPT), "New": ("newsteps", ("diag_step", "box"))}
HAND_SHAPES = ("speed_spike", "heading_jump", "teleport")
SUPERVISED_ROWS = (("MultiRocket-Hydra", "multirocket_motion", "paired", "Mrh"), ("GRU of Agrebi et al.", "agrebi_absolute_norm", "logit", "Agr"))
# (label, record, score, training) of every row of the appendix table, grouped by detector
PUBLISHED_FORMS = (
    ("MultiRocket-Hydra (chosen form)", (("motion, joint", "multirocket_motion", "joint:paired"), ("motion, smooth", "multirocket_motion", "smooth:paired"),
                                         ("motion, abrupt", "multirocket_motion", "abrupt:paired"), ("motion, joint, published penalties", "multirocket_motion", "joint:published"),
                                         ("state, joint", "multirocket_state", "joint:paired"), ("state, joint, published penalties", "multirocket_state", "joint:published"))),
    ("GRU of Agrebi et al.", (("absolute position, joint", "agrebi_absolute_norm", "joint:logit"), ("absolute position, smooth", "agrebi_absolute_norm", "smooth:logit"),
                              ("absolute position, abrupt", "agrebi_absolute_norm", "abrupt:logit"), ("longer training, joint", LONG, "joint:logit"),
                              ("longer training, smooth", LONG, "smooth:logit"), ("longer training, abrupt", LONG, "abrupt:logit"),
                              ("longer training, joint, first run", "agrebi_absolute_norm_long", "joint:logit"),
                              ("relative position, joint", "agrebi_relative_norm", "joint:logit"), ("notebook inputs, joint", "agrebi_absolute_norm_notebook", "joint:logit"),
                              ("predicted position, joint", "agrebi_absolute_norm_predicted", "joint:logit"))),
    ("OmniAnomaly", (("motion, mean step", "omni_motion", "genuine:mean"), ("motion, largest step", "omni_motion", "genuine:max"), ("motion, last step", "omni_motion", "genuine:last"),
                     ("state, mean step", "omni_state", "genuine:mean"), ("state, largest step", "omni_state", "genuine:max"), ("state, last step", "omni_state", "genuine:last"))),
    ("Isolation forest", (("15 rules", "forest_default", "genuine:rules"), ("8 channels", "forest_default", "genuine:channels"))))
READINGS = {"multirocket": ("multirocket_motion", "multirocket_state"), "one_class": ("omni_motion", "omni_state", "forest_default"),
            "agrebi_a": ("agrebi_absolute_norm", "agrebi_relative_norm"),
            "agrebi_b": ("agrebi_absolute_norm_notebook", "agrebi_absolute_norm_predicted", "agrebi_absolute_norm_long")}


def published_mean(rec: Records, form: str, score: str, shapes, table: str = "auc") -> float:
    r = rec.get((PUBLISHED if form != LONG else "2026-12-24_detector_") + form, "detector.json")["result"]
    if r["seeds"] != rec.result(JOINT_RUN["Cnn"])["config"]["seeds"]:
        raise ValueError(f"{form} used other seeds than our detectors")
    return float(np.mean([r[table][f][score] for f in shapes]))


def published_contrast(rec: Records, form: str, group: str, name: str) -> dict:
    if form == LONG:
        res, form = rec.get("2026-12-24_detector_readings_agrebi_long_arms", "readings.json")["result"], form.removesuffix("_arms")
    else:
        res = rec.get(PUBLISHED + "readings_" + next(f for f, forms in READINGS.items() if form in forms), "readings.json")["result"]
    return res[form.replace("_", " ", 1)]["groups"][PUBLISHED_GROUPS[group][0]]["contrasts"][name]


def published_rows(rec: Records, num: Numbers) -> str:
    """The two supervised published detectors, as rows of the main table."""
    lines = []
    for label, form, score, tag in SUPERVISED_ROWS:
        cells = []
        for group, (_, shapes) in PUBLISHED_GROUPS.items():
            vals = {a: published_mean(rec, form, f"{a}:{score}", shapes) for a in ("abrupt", "smooth", "joint")}
            cells += [f"\\textbf{{{auc(v)}}}" if v == max(vals.values()) else auc(v) for v in vals.values()]
            for a, v in vals.items():
                num.add(f"Pub{group}{tag}{a.capitalize()}", auc(v))
            for name, other in (("Rule", "best rule"), ("Ours", "best of ours"), ("Trees", "our joint trees")):
                c = published_contrast(rec, form, group, f"joint:{score} - {other}")
                num.add(f"Pub{group}{tag}JointMinus{name}", span(c["seeds"]["mean"], c["vessels"]["low"], c["vessels"]["high"]))
            c = published_contrast(rec, form, group, f"smooth:{score} - abrupt:{score}")
            num.add(f"Pub{group}{tag}TreesGap", auc(-published_contrast(rec, form, group, f"joint:{score} - our joint trees")["seeds"]["mean"]))
            num.add(f"Pub{group}{tag}SmoothMinusAbrupt", span(c["seeds"]["mean"], c["vessels"]["low"], c["vessels"]["high"]))
            num.add(f"Pub{group}{tag}AbruptMinusSmooth", span(-c["seeds"]["mean"], -c["vessels"]["high"], -c["vessels"]["low"]))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    want = {("multirocket_motion", "joint:paired"): ("trails", "leads", "leads"), ("agrebi_absolute_norm", "joint:logit"): ("no clear difference",) * 3}
    for (form, score), verdicts in want.items():
        got = tuple(published_contrast(rec, form, g, f"{score} - best rule")["verdict"] for g in PUBLISHED_GROUPS)
        if got != verdicts:
            raise ValueError(f"the text on {form} against the best rule no longer holds: {got}")
    for _, form, score, _ in SUPERVISED_ROWS:
        got = tuple(published_contrast(rec, form, g, f"smooth:{score} - abrupt:{score}")["verdict"] for g in PUBLISHED_GROUPS)
        if got != ("leads", "trails", "trails"):
            raise ValueError(f"the text says that the skill of {form} follows the training shape: {got}")
    return "\n".join(lines) + "\n"


def published_table(rec: Records, num: Numbers) -> str:
    """Every form of the four published detectors: AUC and share found on the three groups, and AUC outside the generator."""
    groups, lines, found = [g[1] for g in PUBLISHED_GROUPS.values()], [], []
    for title, forms in PUBLISHED_FORMS:
        lines += [("\\addlinespace\n" if lines else "") + f"\\multicolumn{{9}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for label, form, score in forms:
            share = [published_mean(rec, form, score, g, "tpr") for g in groups]
            found.append(share[0])
            lines.append(f"{label} & " + " & ".join([auc(published_mean(rec, form, score, g)) for g in groups] + [f"{100 * v:.1f}" for v in share]
                                                    + [auc(published_mean(rec, form, score, HAND_SHAPES)), auc(published_mean(rec, form, score, ("dead_reckoning",)))]) + " \\\\")
    num.add("PubMostSmoothFound", pct(max(found)))
    trees = float(np.mean(rec.result(STUDY["Strict"])["tpr_unseen"]["TREE_C"])) if "tpr_unseen" in rec.result(STUDY["Strict"]) else None
    if trees is not None and max(found) >= trees:
        raise ValueError("a published detector finds more smooth spoofs than our trees, so the abstract must quote it")
    for tag, form, score in (("OmniMean", "omni_motion", "genuine:mean"), ("OmniMax", "omni_motion", "genuine:max"), ("ForestRules", "forest_default", "genuine:rules"),
                             ("AgrLong", LONG, "joint:logit"), ("AgrRelative", "agrebi_relative_norm", "joint:logit"),
                             ("MrhPublished", "multirocket_motion", "joint:published")):
        for g, (_, shapes) in PUBLISHED_GROUPS.items():
            num.add(f"Pub{g}{tag}", auc(published_mean(rec, form, score, shapes)))
            c = published_contrast(rec, form, g, f"{score} - best rule")
            num.add(f"Pub{g}{tag}MinusRule", span(c["seeds"]["mean"], c["vessels"]["low"], c["vessels"]["high"]))
        num.add(f"PubDead{tag}", auc(published_mean(rec, form, score, ("dead_reckoning",))))
    for form, scores in (("omni_motion", ("mean", "max", "last")), ("omni_state", ("mean", "max", "last")), ("forest_default", ("rules", "channels"))):
        for s in scores:
            for g in PUBLISHED_GROUPS:
                for other in ("best rule", "our joint trees"):
                    if published_contrast(rec, form, g, f"genuine:{s} - {other}")["verdict"] != "trails":
                        raise ValueError(f"the text says that {form} {s} trails the {other} everywhere")
    arms = tuple(published_contrast(rec, LONG, g, "smooth:logit - abrupt:logit")["verdict"] for g in PUBLISHED_GROUPS)
    if arms != ("leads", "trails", "trails"):
        raise ValueError(f"the text says that the longer Agrebi GRU follows the training shape: {arms}")
    for form in (LONG, "agrebi_absolute_norm_long", "agrebi_relative_norm"):
        if any(published_contrast(rec, form, g, "joint:logit - best rule")["verdict"] != "leads" for g in PUBLISHED_GROUPS):
            raise ValueError(f"the text names {form} as a form that leads the best rule in all three groups")
    every = [("multirocket_motion", "joint:paired"), ("multirocket_state", "joint:paired")] + [(f, "joint:logit") for f in ("agrebi_absolute_norm", LONG, *READINGS["agrebi_b"], "agrebi_relative_norm")]
    if any(published_contrast(rec, f, g, f"{s} - best of ours")["verdict"] == "leads" for f, s in every for g in PUBLISHED_GROUPS):
        raise ValueError("a published detector leads the best of ours, and the text says that none does")
    sizes = rec.get("2026-12-23_null_by_size", "null_by_size.json")["result"]["paired"]
    if sizes["reading"] != "S2":
        raise ValueError("the text on the null check of MultiRocket-Hydra follows Reading S2")
    for size, word in (("0.005", "Tiny"), ("0.02", "Small"), ("0.05", "Usual"), ("0.1", "Large")):
        num.add(f"PubNull{word}", auc(float(np.mean(list(sizes["auc"][size].values())))))
    five = [rec.get(f"{PUBLISHED}null_multirocket_seed{s}", "record.json")["result"]["auc"]["paired"] for s in (20, 21, 22, 23, 24)]
    num.add("PubNullMrh", auc(float(np.mean(five))))
    num.add("PubNullAgr", auc(rec.get(f"{PUBLISHED}null_agrebi_seed20", "record.json")["result"]["auc"]["logit"]))
    num.add("PubTinySize", "0.005")
    num.add("PubChoiceMargin", f"{0.005:.3f}")  # CHOICE_MARGIN of detector_study.py, a test compares them
    gaps = [published_mean(rec, "agrebi_absolute_norm_long", "joint:logit", s) - published_mean(rec, LONG, "joint:logit", s) for s in groups]
    if min(gaps) <= 0:
        raise ValueError("the text says that the first run of the longer Agrebi GRU scores higher in every group")
    num.add("PubLongRunGap", auc(max(gaps)))
    return "\n".join(lines) + "\n"


DAY2 = "2026-12-24_day2_"


def second_day_table(rec: Records, num: Numbers) -> str:
    """The claims of the joint and the shape study on 15 November 2023, beside the first test day."""
    day = {1: (JOINT_RUN, "2026-12-22_vessel_intervals_joint_{}_{}"),
           2: ({k: DAY2 + k.lower() for k in JOINT_RUN}, DAY2 + "intervals_{}_{}")}
    signs, lines = {}, []

    def cell(d, key, group, score):
        return np.asarray(rec.result(day[d][0][key])[JOINT_GROUPS[group][0]]["2"][score])

    def diff(d, key, group, quantity, a, b):
        source = day[d][1].format(key.lower(), JOINT_GROUPS[group][1])
        x = rec.get(source, "intervals.json")["result"]["auc_differences"][quantity]["vessels"]
        return combine(x, cell(d, key, group, a) - cell(d, key, group, b))

    def sign(d):
        return "+" if d[1] > 0 else "-" if d[2] < 0 else "0"
    rules = [n for n in rec.result(day[2][0]["Cnn"])["score_names"] if n.startswith("rule:")]
    best = {(d, g): max(rules, key=lambda n: cell(d, "Cnn", g, n).mean()) for d in day for g in ("Held", "Abrupt", "New")}  # noqa: B023
    for label, prefix, key, tag in JOINT_DETECTORS:
        cells = []
        for g in ("Held", "Abrupt", "New"):
            for d in day:
                lead = diff(d, key, g, f"{prefix}E - best rule per draw", prefix + "E", best[d, g])
                shape = diff(d, key, g, f"{prefix}C - {prefix}B2", prefix + "C", prefix + "B2")
                signs[d, tag, g] = (sign(lead), sign(shape))
                if d == 2:
                    num.add(f"DayTwo{g}{tag}JointMinusRule", span(*lead))
                    num.add(f"DayTwo{g}{tag}SmoothMinusAbrupt", span(*shape))
            cells += [auc(cell(2, key, g, prefix + "E").mean()), span(*lead)]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule\nBest untrained rule & " + " & ".join(f"{auc(cell(2, 'Cnn', g, best[2, g]).mean())} & " for g in ("Held", "Abrupt", "New")) + "\\\\")
    lines.append("\\midrule\n\\multicolumn{7}{l}{\\emph{Smooth minus abrupt training}} \\\\")
    for label, prefix, key, tag in JOINT_DETECTORS:
        lines.append(f"{label} & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{num.items[f'DayTwo{g}{tag}SmoothMinusAbrupt']}}}" for g in ("Held", "Abrupt", "New")) + " \\\\")
    nets = ("Cnn", "Gru", "Transformer")
    want = {(2, "Tree", "Held"): ("+", "+"), (2, "Tree", "Abrupt"): ("+", "-"), (2, "Tree", "New"): ("+", "-"),
            (2, "Logit", "Held"): ("-", "+"), (2, "Logit", "Abrupt"): ("0", "-"), (2, "Logit", "New"): ("+", "-")}
    want |= {(2, n, "Held"): ("+", "-" if n == "Transformer" else "+") for n in nets} | {(2, n, "Abrupt"): ("0", "-") for n in nets} | {(2, n, "New"): ("+", "-") for n in nets}
    wrong = {k: (signs[k], v) for k, v in want.items() if signs[k] != v}
    if wrong:
        raise ValueError(f"the text on the second test day no longer holds: {wrong}")
    first = rec.result(JOINT_RUN["Cnn"])["config"]
    second = rec.result(day[2][0]["Cnn"])["config"]
    if second["seeds"] != first["seeds"] or second["n_val"] != first["n_val"]:
        raise ValueError("the two test days used other seeds or sizes")
    num.add("DayTwoWindows", f"{second['new_vessel_windows']:,}")
    num.add("DayTwoNewRule", auc(cell(2, "Cnn", "New", best[2, "New"]).mean()))
    num.add("DayTwoAbruptCnnJoint", auc(cell(2, "Cnn", "Abrupt", "E").mean()))
    checks = rec.get(DAY2 + "validity", "validity.json")
    marks, null = list(checks["heldout_mean"].values()), list(checks["null_control"].values())
    num.add("DayTwoMarkRange", f"{min(marks):.3f} to {max(marks):.3f}")
    num.add("DayTwoNullRange", f"{min(null):.3f} to {max(null):.3f}")
    if not all(0.48 <= v <= 0.52 for v in marks + null):
        raise ValueError("a validity check fails on the second test day")
    pool = rec.get(DAY2 + "windows", "pool.json")
    if pool["windows_kept"] != second["new_vessel_windows"]:
        raise ValueError("the second test day was scored on another set of windows")
    num.add("DayTwoVessels", f"{pool['vessels_kept']:,}")
    num.add("DayTwoAbruptRule", auc(cell(2, "Cnn", "Abrupt", best[2, "Abrupt"]).mean()))
    num.add("DayTwoTreeSmoothFound", pct(float(np.mean(rec.result(day[2][0]["Cnn"])["tpr_unseen"]["TREE_C"]))))
    return "\n".join(lines) + "\n"


DAY2_FORMS = (("MultiRocket-Hydra, joint", "multirocket_motion", "joint:paired"), ("MultiRocket-Hydra, smooth", "multirocket_motion", "smooth:paired"),
              ("MultiRocket-Hydra, abrupt", "multirocket_motion", "abrupt:paired"),
              ("Agrebi GRU, joint", "agrebi_absolute_norm", "joint:logit"), ("Agrebi GRU, smooth", "agrebi_absolute_norm", "smooth:logit"),
              ("Agrebi GRU, abrupt", "agrebi_absolute_norm", "abrupt:logit"),
              ("Agrebi GRU, longer training, joint", "agrebi_absolute_norm_long", "joint:logit"),
              ("Agrebi GRU, longer training, smooth", "agrebi_absolute_norm_long", "smooth:logit"),
              ("Agrebi GRU, longer training, abrupt", "agrebi_absolute_norm_long", "abrupt:logit"),
              ("OmniAnomaly, mean step", "omni_motion", "genuine:mean"), ("Isolation forest, 15 rules", "forest_default", "genuine:rules"))
DAY2_READINGS = {"multirocket_motion": "multirocket", "agrebi_absolute_norm": "agrebi", "agrebi_absolute_norm_long": "agrebi_long",
                 "omni_motion": "one_class", "forest_default": "one_class"}


def second_day_published(rec: Records, num: Numbers) -> str:
    """The main forms of the published detectors on the second test day, with their difference from the best rule."""
    lines, verdict = [], {}
    first = {f: rec.get(("2026-12-24_detector_" if f + "_arms" == LONG else PUBLISHED) + (LONG if f + "_arms" == LONG else f), "detector.json") for f in DAY2_READINGS}
    for label, form, score in DAY2_FORMS:
        r = rec.get(DAY2 + form, "detector.json")
        if [{a: n[a].get("best_validation_loss") for a in n} for n in r["result"]["notes"]] != [
                {a: n[a].get("best_validation_loss") for a in n} for n in first[form]["result"]["notes"]]:
            raise ValueError(f"{form} was not trained as on the first test day")
        con = rec.get(f"{DAY2}readings_{DAY2_READINGS[form]}", "readings.json")["result"][form.replace("_", " ", 1)]["groups"]
        cells = []
        for g, (short, shapes) in PUBLISHED_GROUPS.items():
            c = con[short]["contrasts"][f"{score} - best rule"]
            verdict[form, score, g] = c["verdict"]
            cells += [auc(float(np.mean([r["result"]["auc"][s][score] for s in shapes]))), span(c["seeds"]["mean"], c["vessels"]["low"], c["vessels"]["high"])]
            other = score.replace("joint", "smooth") + " - " + score.replace("joint", "abrupt")
            if score.startswith("joint"):
                verdict[form, "shape", g] = con[short]["contrasts"][other]["verdict"]
                verdict[form, "ours", g] = con[short]["contrasts"][f"{score} - best of ours"]["verdict"]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    second_day_verdicts(verdict)
    return "\n".join(lines) + "\n"


def second_day_verdicts(verdict: dict) -> None:
    """Stop when a statement of the text on the published detectors of the second day fails."""
    def row(form, score):
        return tuple(verdict[form, score, g] for g in PUBLISHED_GROUPS)
    none = "no clear difference"
    want = {("multirocket_motion", "joint:paired"): ("trails", "leads", "leads"), ("agrebi_absolute_norm", "joint:logit"): (none,) * 3,
            ("agrebi_absolute_norm_long", "joint:logit"): ("leads",) * 3, ("omni_motion", "genuine:mean"): ("trails",) * 3,
            ("forest_default", "genuine:rules"): ("trails",) * 3}
    want |= {(f, "shape"): ("leads", "trails", "trails") for f in ("multirocket_motion", "agrebi_absolute_norm", "agrebi_absolute_norm_long")}
    wrong = {k: row(*k) for k, v in want.items() if row(*k) != v}
    if wrong or any(v == "leads" for (_, s, _), v in verdict.items() if s == "ours"):
        raise ValueError(f"the text on the published detectors of the second day no longer holds: {wrong}")


def mix_table(rec: Records, num: Numbers) -> str:
    """Kinds of vessels in the development windows and in the strict test set, by vessel and by window."""
    r = rec.get("2026-12-23_vessel_mix", "mix.json")["result"]
    strict = rec.result(STUDY["Strict"])["config"]
    if (r["development"]["windows"], r["test"]["windows"]) != (strict["pool_n"], strict["new_vessel_windows"]):
        raise ValueError("the vessel mix was counted on other windows than the study used")

    def share(part, field, unit, label):
        return pct(r[part][field][unit].get(label, 0) / r[part][unit])
    cells = [(p, u) for p in ("development", "test") for u in ("vessels", "windows")]
    rows = [(k, "kind", k) for k in ("Sailing and pleasure", "Towing and tug", "Cargo", "Tanker", "Fishing", "Passenger",
                                     "Other", "Not reported")]
    rows += [(f"Transceiver class {c}", "transceiver_class", c) for c in "AB"]
    for tag, part in (("Dev", "development"), ("Test", "test")):
        num.add(f"Mix{tag}Pleasure", f"{100 * r[part]['kind']['vessels']['Sailing and pleasure'] / r[part]['vessels']:.0f}\\%")
    lines = [f"{label} & " + " & ".join(share(p, field, u, key) for p, u in cells) + " \\\\" for label, field, key in rows]
    return "\n".join([*lines[:8], "\\midrule", *lines[8:]]) + "\n"


def build(runs: Path) -> dict[str, str]:
    """File name -> text of every asset that needs only the run records."""
    rec, num = Records(runs), Numbers()
    files = {"tab_arms.tex": "\\multicolumn{8}{l}{\\emph{Tested on the five held-out smooth shapes}} \\\\\n"
             + main_table(rec, num) + "\\addlinespace\n" + no_spoof_rows(rec, num)
             + "\\midrule\n\\multicolumn{8}{l}{\\emph{Tested on the three abrupt mechanisms}} \\\\\n"
             + abrupt_block(rec, num),
             "tab_robust.tex": robust_table(rec, num),
             "tab_region.tex": region_table(rec, num), "tab_rules.tex": rules_table(rec),
             "tab_validity.tex": validity_table(rec, num), "tab_old.tex": old_benchmark(rec, num),
             "fig_budget.dat": budget_plot(rec)}
    files["tab_family.tex"], files["tab_family_train.tex"] = family_table(rec, num)
    other_numbers(rec, num)
    more_numbers(rec, num)
    files["tab_shift.tex"] = stats_numbers(rec, num)
    review_numbers(rec, num)
    num.add("StrictSpeedLineRule", auc(float(np.mean(rec.result(STUDY["Strict"])["unseen_by_budget"]["2"]["rule:speed_line_residual"]))))
    ours, rule_row = joint_table(rec, num).split("\\midrule\n")
    files["tab_main.tex"] = f"{ours}\\midrule\n{published_rows(rec, num)}\\midrule\n{rule_row}"
    files["tab_day_two.tex"] = second_day_table(rec, num)
    files["tab_published_day_two.tex"] = second_day_published(rec, num)
    files["tab_published.tex"] = published_table(rec, num)
    files["tab_hwang.tex"] = published_audit(rec, num)
    files["tab_matched.tex"] = matched_table(rec, num)
    files["tab_strict.tex"] = strict_table(rec, num)
    matched_review_numbers(rec, num)
    files["tab_event.tex"] = event_table(rec, num)
    stale_numbers(rec, num)
    files["tab_mix.tex"] = mix_table(rec, num)
    files["tab_joint_found.tex"] = joint_found_table(rec, num)
    files["tab_constant.tex"] = constant_table(rec, num)
    check_text_signs(num.items)
    files["numbers.tex"] = num.tex()
    return files


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default="runs/mac")
    p.add_argument("--out", required=True)
    p.add_argument("--example", default=None, help="curated .npz file for the example figure")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = build(Path(a.runs))
    if a.example:
        files["fig_example.dat"] = example(Path(a.example))
    for name, text in files.items():
        (out / name).write_text(text)
    print(f"wrote {len(files)} files to {out}")


if __name__ == "__main__":
    main()
