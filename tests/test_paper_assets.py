"""Tests for the script that writes the paper's tables and in-text numbers from the run records."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from test_physbench_published import _script

RUNS = Path(__file__).parents[1] / "runs" / "mac"
A = _script("paper_assets")


def test_formats():
    assert A.auc(0.75949) == "0.759" and A.pct(0.0981) == "9.8\\%"
    assert A.pct_at_least(0.99551) == "99.5\\%" and A.pct_at_least(0.996) == "99.6\\%"
    assert A.signed(0.2181) == "$+$0.218" and A.signed(-0.0139) == "$-$0.014"
    assert A.span(0.1, -0.02, 0.3) == "$+$0.100 ($-$0.020, $+$0.300)"
    assert A.loss(-0.126, -0.131, -0.121) == "0.126 (0.121 to 0.131)"
    assert A.gain(0.161, 0.156, 0.165) == "0.161 (0.156 to 0.165)"


def test_paired_interval_is_the_t_interval_of_the_differences():
    a, b = [0.8, 0.7, 0.9, 0.6, 0.75], [0.7, 0.72, 0.7, 0.5, 0.7]
    d = np.subtract(a, b)
    low, high = stats.t.interval(0.95, 4, loc=d.mean(), scale=stats.sem(d))
    assert A.paired(a, b) == pytest.approx((d.mean(), low, high, 4))


def test_vessel_interval_joins_the_vessel_bootstrap_and_the_seed_t_interval():
    seeds = np.array([0.20, 0.22, 0.21, 0.25, 0.22])
    point, low, high = A.combine({"point": 0.22, "low": 0.19, "high": 0.25}, seeds)
    t_half = stats.t.ppf(0.975, 4) * seeds.std(ddof=1) / 5 ** 0.5
    assert point == 0.22 and high - point == pytest.approx(np.hypot(0.03, t_half)) == pytest.approx(point - low)
    assert high - low >= max(0.06, 2 * t_half)                  # never narrower than either part
    with pytest.raises(ValueError, match="seed mean"):
        A.combine({"point": 0.30, "low": 0.19, "high": 0.25}, seeds)


def test_macro_names_hold_letters_only_and_are_set_once():
    n = A.Numbers()
    n.add("StrictTree", "0.759")
    with pytest.raises(ValueError, match="letters"):
        n.add("Strict2", "1")
    with pytest.raises(ValueError, match="twice"):
        n.add("StrictTree", "0.760")
    assert n.tex().endswith("\\newcommand{\\StrictTree}{0.759}\n")


def test_assets_repeat_the_run_records():
    files = A.build(RUNS)
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\n", files["numbers.tex"]))
    assert len(macros) == files["numbers.tex"].count("\\newcommand")
    strict = json.loads((RUNS / A.STUDY["Strict"] / "metrics.json").read_text())["result"]
    assert macros["StrictTreeSmooth"] == f"{np.mean(strict['per_seed_unseen']['TREE_C']):.3f}" == "0.759"
    assert macros["StrictRule"] == f"{np.mean(strict['per_seed_unseen'][A.RULE]):.3f}"
    assert macros["StrictTreeSmoothMinusAbrupt"] == "$+$0.218 ($+$0.208, $+$0.228)"
    assert macros["StrictTransformerSmoothMinusAbrupt"].startswith("$-$0.014")
    assert macros["OldNormRuleRaw"] == "0.956" and macros["OldSmoothRaw"] == "0.875"
    assert macros["GulfGeoLikelihoodVisible"] == "0.796" and macros["GulfGeoLikelihoodHidden"] == "0.635"
    assert macros["GulfNearVisible"] == "0.920" and macros["GulfDistantTree"] == "0.795"
    assert macros["StrictTreeSmoothFound"] == "9.8\\%"
    trees = [line for line in files["tab_arms.tex"].splitlines() if line.startswith("Boosted trees & ")]
    assert len(trees) == 2 and "\\textbf{0.759}" in trees[0] and trees[0].endswith("\\\\")
    abrupt = json.loads((RUNS / A.ABRUPT_RUN["Cnn"] / "metrics.json").read_text())["result"]["abrupt_by_budget"]["2"]
    assert f"\\textbf{{{np.mean(abrupt['TREE_B2']):.3f}}}" in trees[1] and macros["AbruptTreeAbrupt"] == "0.834"
    assert macros["AbruptTreeSmooth"] == f"{np.mean(abrupt['TREE_C']):.3f}" and trees[1].count("$-$") == 3
    assert macros["AbruptRule"] == f"{max(np.mean(v) for n, v in abrupt.items() if n.startswith('rule:')):.3f}"
    assert "Drift" in files["tab_family_train.tex"] and "Drift" not in files["tab_family.tex"]
    rows = [line for line in files["fig_budget.dat"].splitlines()[1:]]
    assert [r.split()[0] for r in rows] == ["0.5", "1", "2", "4"]
    assert float(rows[2].split()[1]) == pytest.approx(np.mean(strict["per_seed_unseen"]["TREE_C"]), abs=5e-5)
    assert all(len(r.split()) == 10 for r in rows)


def test_a_changed_best_rule_stops_the_build(tmp_path):
    import shutil
    shutil.copytree(RUNS / A.STUDY["Strict"], tmp_path / A.STUDY["Strict"])
    for other in ("2026-12-21_physbench_geotracknet", "2026-12-21_physbench_traisformer"):
        shutil.copytree(RUNS / other, tmp_path / other)
    f = tmp_path / A.STUDY["Strict"] / "metrics.json"
    r = json.loads(f.read_text())
    r["result"]["unseen_by_budget"]["2"]["rule:speed_max"] = [0.99] * 5
    f.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="best rule"):
        A.no_spoof_rows(A.Records(tmp_path), A.Numbers())


def test_joint_table_repeats_the_joint_runs():
    files = A.build(RUNS)
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\n", files["numbers.tex"]))
    cnn = json.loads((RUNS / A.JOINT_RUN["Cnn"] / "metrics.json").read_text())["result"]
    gru = json.loads((RUNS / A.JOINT_RUN["Gru"] / "metrics.json").read_text())["result"]
    held, new = cnn["unseen_by_budget"]["2"], cnn["new_steps_by_budget"]["2"]
    assert macros["JHeldTreeJoint"] == f"{np.mean(held['TREE_E']):.3f}" == "0.716"
    assert macros["JHeldTreeSmooth"] == macros["StrictTreeSmooth"] and macros["JAbruptTreeAbrupt"] == macros["AbruptTreeAbrupt"]
    assert macros["JNewTreeAbrupt"] == f"{np.mean(new['TREE_B2']):.3f}" and macros["JNewRule"] == f"{np.mean(new['rule:speed_step_max']):.3f}"
    assert macros["JHeldGruJoint"] == f"{np.mean(gru['unseen_by_budget']['2']['E']):.3f}"
    assert macros["JRampRuleName"] == "speed\\_sd" and macros["JHeldRule"] == macros["StrictRule"]
    rows = files["tab_main.tex"].splitlines()
    assert [r.split(" & ")[0] for r in rows[:5]] == ["Boosted trees", "Logistic regression", "CNN", "GRU", "Transformer"]
    assert all(r.count("\\textbf") == 3 and r.count(" & ") == 9 for r in rows[:5]) and rows[5] == "\\midrule"
    assert rows[0].split(" & ")[3] == "0.716" and rows[0].split(" & ")[2] == "\\textbf{0.759}"
    assert [r.split(" & ")[0] for r in rows[6:9]] == ["MultiRocket-Hydra", "GRU of Agrebi et al.", "\\midrule"] and len(rows) == 10
    assert rows[9].startswith("Best untrained rule") and rows[9].count("\\multicolumn{3}{c}") == 3
    # the interval of a difference is centred on the mean of the seeds and is at least as wide as the seed interval
    d = np.subtract(held["TREE_E"], held["rule:distinct_speeds"])
    point, low, high = (float(x.replace("$+$", "+").replace("$-$", "-").strip("(),"))
                        for x in macros["JHeldTreeJointMinusRule"].split())
    assert point == pytest.approx(d.mean(), abs=5e-4) and low > 0
    assert high - low >= 2 * stats.t.ppf(0.975, 4) * stats.sem(d) - 1e-3
    four = np.subtract(cnn["unseen_by_budget"]["4"]["TREE_E"], cnn["unseen_by_budget"]["4"]["rule:speed_line_residual"])
    assert macros["JFourHeldTreeJointMinusRule"].startswith(A.signed(four.mean()))
    half = cnn["abrupt_by_budget"]["0.5"]
    rule = max((n for n in half if n.startswith("rule:")), key=lambda n: np.mean(half[n]))
    assert macros["JHalfAbruptCnnJointMinusRule"].startswith(A.signed(np.subtract(half["E"], half[rule]).mean()))
    four_shapes = [c for c in cnn["auc_per_seed"] if c.startswith("unseen:") and c.endswith("@2") and "dogleg" not in c]
    mean = lambda n: np.mean([cnn["auc_per_seed"][c][n] for c in four_shapes], axis=0)  # noqa: E731
    best = max((n for n in cnn["score_names"] if n.startswith("rule:")), key=lambda n: mean(n).mean())
    assert macros["JNoDoglegTreeJointMinusRule"].startswith(A.signed((mean("TREE_E") - mean(best)).mean()))
    assert macros["StrictSpeedLineRule"] == "0.666" and float(macros["HandBestRuleTeleport"]) > 0.95
    pulse = cnn["auc_per_seed"]["abrupt:position_jump@2"]
    assert macros["JPulseRule"] == f"{max(np.mean(v) for n, v in pulse.items() if n.startswith('rule:')):.3f}"


def test_audit_table_repeats_the_saved_audit():
    files = A.build(RUNS)
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\n", files["numbers.tex"]))
    r = json.loads((RUNS / "2026-12-22_hwang_audit" / "audit.json").read_text())["result"]
    point = r["point_rules"]["a1_T12_5pct"]["cross_track_km"]["mean"]
    assert macros["HwPointRuleShortAuc"] == f"{point['auroc']:.3f}" == "0.825"
    assert macros["HwPointBestShortAuc"] == f"{r['paper_table6']['a1_T12']['auroc'] / 100:.3f}" == "0.546"
    assert macros["HwRouteMarkLongAuc"] == f"{r['point_rules']['a2_T24_5pct']['speed_off_grid']['mean']['auroc']:.3f}"
    assert macros["HwModifiedNormalTenShort"] == "11.1\\%" and macros["HwModifiedCountShort"] == "6,289"
    assert macros["HwVoyageSharedShort"] == "96\\%" and macros["HwGapRecoveryShort"] == "6.93"
    second = json.loads((RUNS / "2026-12-22_hwang_audit_v2" / "audit.json").read_text())["result"]
    zero = second["point_rules"]["a1_T12_5pct"]["cross_track_km_zero_ends"]["mean"]["auroc"]
    assert macros["HwPointRuleZeroEndsShortAuc"] == f"{zero:.3f}" == "0.785" and macros["HwRouteTenthGridShortAuc"] == "0.956"
    assert macros["HwRouteLabeledFiveShort"] == "3,144" and macros["HwRouteUnlabeledFiveShort"] == "3,145"
    rows = [x for x in files["tab_hwang.tex"].splitlines() if " & " in x]
    assert len(rows) == 6 and rows[0].split(" & ") == ["Point, 12", "Cross-track distance", "0.825", "0.079", "0.546", "0.028 \\\\"]


def test_event_table_repeats_the_saved_study():
    files = A.build(RUNS)
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\n", files["numbers.tex"]))
    s = json.loads((RUNS / "2026-12-22_event_study_v2a" / "study.json").read_text())["result"]["scores"]
    gap = s["rule:motion_gap_max"]
    assert macros["EventGapEvent"] == f"{100 * gap['event']['all']['share']:.1f}\\%" == "8.6\\%"
    assert macros["EventGapRatio"] == f"{gap['event']['all']['share'] / gap['control4']:.1f}"
    assert macros["EventTreeSmoothEvent"] == "1.3\\%" and macros["GateEventJumping"] == "404"
    rows = files["tab_event.tex"].splitlines()
    assert len(rows) == 7 and rows[0].startswith("Motion gap rule") and "8.6 (7.5, 9.7)" in rows[0]
    assert macros["EventGapNoJumpLate"] == f"{100 * gap['event']['no_jump_late']['share']:.1f}\\%" == "3.4\\%"
    assert macros["GateStepLimitMinutes"] == "7" and macros["GatePlaceholderCount"] == "4"
    quiet = [v["event"]["all"]["share"] for k, v in s.items() if k.startswith("rule:") and not v["responds"]
             and k[5:] not in ("path_over_net",)]
    assert macros["EventReportedRulesCount"] == str(len(quiet)) == "11"
    after = gap["extra"]["next_day"]["shares"]
    assert macros["EventGapNext"] == f"{100 * after['all']['share']:.1f}\\%" == "3.8\\%" and "3.8 (3.0, 4.6)" in rows[0]
    assert macros["EventCnnAbruptJump"] == "49.3\\%" and macros["EventCnnSmoothJump"] == "21.9\\%"
    assert macros["GateNextMinuteJumping"] == "212" and macros["GateEventShortJumps"] == "55.5\\%"
    assert macros["GateNextJumping"] == "270" and macros["GateNextRatio"] == "1.4"
    assert macros["GateNextEveningShare"] == "80\\%" and macros["GateEventEveningShare"] == "66\\%"


def test_stale_record_numbers_come_from_the_saved_run():
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\n", A.build(RUNS)["numbers.tex"]))
    d = json.loads((RUNS / "2026-12-23_event_stale_v3" / "stale.json").read_text())["result"]["days"]
    assert macros["StaleEventShare"] == f"{100 * d['event']['share_of_jumps_in_stale_excursions']:.1f}\\%" == "67.6\\%"
    assert macros["StaleNextShare"] == "72.6\\%" and macros["StaleEventWindows"] == "7.0\\%"
    assert macros["StaleEventSpeedOld"] == "92\\%" and macros["StaleEventVesselsLeft"] == "158" and macros["StaleLag"] == "67,620"
    assert macros["EventCnnAbruptJumpRange"] == "20.9\\% to 73.0\\%"
    rec = A.Records(RUNS)
    rec.get("2026-12-23_event_stale_v3", "stale.json")["result"]["reading"]["S1"] = False
    with pytest.raises(ValueError, match="Reading S1"):
        A.stale_numbers(rec, A.Numbers())


def test_matched_table_and_its_guards():
    files = A.build(RUNS)
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\n", files["numbers.tex"]))
    r = json.loads((RUNS / "2026-12-23_matched" / "matched.json").read_text())["result"]
    trees = r["differences"]["unseen"]["detectors"]["trees"]["auc"]
    assert macros["MatchedHeldTree"].startswith(f"$+$0.{round(1000 * (sum(trees['CM']) - sum(trees['BM'])) / 5):03d}")
    assert macros["MatchedLeadLeft"] == "99\\%" and macros["MatchedKeptShare"] == "98.3\\%"
    rows = [x for x in files["tab_matched.tex"].splitlines() if " & " in x]
    assert len(rows) == 6 and rows[0].count("textbf") == 3 and rows[5].count("multicolumn") == 3
    for change in (lambda x: x["reading"].update(reading="M2"),
                   lambda x: x["auc_per_seed"]["unseen:dogleg@2"].update(cnn_CM=[0.9] * 5)):
        rec = A.Records(RUNS)
        change(rec.get("2026-12-23_matched", "matched.json")["result"])
        with pytest.raises(ValueError):
            A.matched_table(rec, A.Numbers())


def test_strict_table_and_its_guards():
    files = A.build(RUNS)
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\n", files["numbers.tex"]))
    r = json.loads((RUNS / "2026-12-23_strict_matched" / "matched.json").read_text())["result"]
    x = r["differences"]["unseen"]["detectors"]["transformer"]["auc"]
    assert macros["StrictFourHeldTransformer"].startswith(f"$-$0.{round(1000 * (sum(x['BM4']) - sum(x['CM4'])) / 5):03d}")
    rows = files["tab_strict.tex"].splitlines()
    assert len(rows) == 5 and all(row.count(" & ") == 6 for row in rows)

    def level(rec):                                      # the CNN gets a clear lead on the smooth shapes
        x = rec["differences"]["unseen"]["detectors"]["cnn"]
        x["auc"]["CM4"] = [v + 0.1 for v in x["auc"]["BM4"]]
        x["CM4 - BM4"]["vessels"] = {"point": 0.1, "low": 0.09, "high": 0.11}
    def late(rec):                                       # the networks lose their lead of step training at 4 knots
        rec["group_by_budget"]["newsteps"]["4"]["gru_CM4"] = [0.99] * 5
    assert (macros["StrictOnsetFour"], macros["StrictOnsetTwo"]) == ("0.53", "0.69")
    for change in (lambda x: x["reading"].update(reading="T1"), level, late):
        rec = A.Records(RUNS)
        change(rec.get("2026-12-23_strict_matched", "matched.json")["result"])
        with pytest.raises(ValueError, match="matched"):
            A.strict_table(rec, A.Numbers())


def test_review_numbers_and_their_guard():
    rec, num = A.Records(RUNS), A.Numbers()
    A.matched_review_numbers(rec, num)
    assert num.items["ReviewEdgeHeldCnn"].startswith("$-$0.05") and num.items["OnsetMatchedSteps"] == "0.70"
    r = rec.get("2026-12-23_matched_review_exploratory", "cnn4.json")
    for f in ("offset_hold", "detour", "weave", "slowdown", "dogleg"):
        r[f"unseen|{f}|2|cnn_CM4"] = [0.9, 0.91, 0.92]
    with pytest.raises(ValueError, match="does not repeat the review check"):
        A.matched_review_numbers(rec, A.Numbers())
    rec = A.Records(RUNS)
    r = rec.get("2026-12-23_matched_review_exploratory", "cnn.json")
    for f in ("offset_hold", "detour", "weave", "slowdown", "dogleg"):
        r[f"unseen|{f}|2|cnn_RA"] = [0.9, 0.91, 0.92]
    with pytest.raises(ValueError, match="text on the review check"):
        A.matched_review_numbers(rec, A.Numbers())


def test_wilson_interval():
    assert A.wilson(50, 100) == "40.4\\% to 59.6\\%" and A.wilson(0, 10).startswith("0.0")


def test_build_stops_when_a_statement_in_the_text_fails():
    def broken(change):
        rec = A.Records(RUNS)
        change(rec)
        return rec
    def event(rec):
        rec.get("2026-12-22_event_study_v2a", "study.json")["result"]["scores"]["CNN_B2"]["responds"] = True
    with pytest.raises(ValueError, match="no detector trained on consistent spoofs"):
        A.event_table(broken(event), A.Numbers())
    def joint(rec):
        rec.result(A.JOINT_RUN["Gru"])["unseen_by_budget"]["4"]["E"] = [0.99] * 5
    with pytest.raises(ValueError):
        A.joint_table(broken(joint), A.Numbers())


def test_joint_statements_in_the_text_have_numbers():
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\n", A.build(RUNS)["numbers.tex"]))
    assert (macros["JNewCnnOracle"], macros["JNewGruOracle"], macros["JNewTransformerOracle"]) == ("0.732", "0.777", "0.771")
    assert macros["JFourHeldRuleName"] == "speed\\_line\\_residual" and macros["JNewMarkConstantCount"] == "10"
    assert macros["JFourRampCnnJointMinusRule"].startswith("$-$0.050")
    assert macros["JOneRampCnnJointMinusRule"].startswith("$+$0.062") and macros["JHalfNewTreeJointMinusRule"].startswith("$+$0.042")
    assert macros["JWeaveGruJointMinusSmooth"].startswith("$-$0.057")


def test_signs_that_the_appendix_states():
    assert A.sign_of("$+$0.006 ($+$0.001, $+$0.010)") == "+" and A.sign_of("$-$0.02 ($-$0.03, $-$0.01)") == "-"
    assert A.sign_of("$+$0.006 ($-$0.001, $+$0.010)") == "0"
    with pytest.raises(ValueError, match="not a difference"):
        A.sign_of("0.759")
    items = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\n", A.build(RUNS)["numbers.tex"]))
    A.check_text_signs(items)
    items["JHeldCnnJointMinusRule"] = "$-$0.066 ($-$0.081, $-$0.051)"
    with pytest.raises(ValueError, match="JHeldCnnJointMinusRule has sign -"):
        A.check_text_signs(items)


def test_event_numbers_name_the_detectors_that_respond():
    items = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\n", A.build(RUNS)["numbers.tex"]))
    study = json.loads((RUNS / "2026-12-22_event_study_v2a" / "study.json").read_text())["result"]["scores"]
    assert study["TREE_B"]["responds"] and study["TREE_D"]["responds"]
    assert items["EventTreeMixNormal"] == f"{100 * study['TREE_D']['control4']:.1f}\\%"


def test_published_detector_tables_and_their_guards():
    rec, num = A.Records(RUNS), A.Numbers()
    main, forms = A.published_rows(rec, num), A.published_table(rec, num)
    merged = json.loads((RUNS / "2026-12-23_detector_multirocket_motion/detector.json").read_text())["result"]
    want = np.mean([merged["auc"][f]["joint:paired"] for f in A.HELD_OUT])
    assert num.items["PubHeldMrhJoint"] == f"{want:.3f}" and f"{want:.3f}" in main and f"{want:.3f}" in forms
    assert main.count("\\\\") == 2 and all(row.count("&") == 9 for row in main.splitlines())
    rows = [r for r in forms.splitlines() if "multicolumn" not in r and "addlinespace" not in r]
    assert len(rows) == 24 and all(r.count("&") == 8 for r in rows)
    changed = rec.get("2026-12-23_detector_readings_multirocket", "readings.json")
    changed["result"]["multirocket motion"]["groups"]["smooth"]["contrasts"]["joint:paired - best rule"]["verdict"] = "leads"
    with pytest.raises(ValueError, match="against the best rule no longer holds"):
        A.published_rows(rec, A.Numbers())


def test_second_day_table_and_its_guard():
    rec, num = A.Records(RUNS), A.Numbers()
    table = A.second_day_table(rec, num)
    run = json.loads((RUNS / "2026-12-24_day2_cnn/metrics.json").read_text())["result"]
    joint, rules = run["unseen_by_budget"]["2"]["TREE_E"], {n: v for n, v in run["unseen_by_budget"]["2"].items() if n.startswith("rule:")}
    best = max(rules, key=lambda n: np.mean(rules[n]))
    assert table.startswith(f"Boosted trees & {np.mean(joint):.3f} & ")
    assert num.items["DayTwoHeldTreeJointMinusRule"].startswith(A.signed(np.mean(joint) - np.mean(rules[best])))
    assert num.items["DayTwoWindows"] == "3,236" and num.items["DayTwoAbruptCnnJointMinusRule"].count("$-$") == 1
    rec.get("2026-12-24_day2_intervals_cnn_abrupt", "intervals.json")["result"]["auc_differences"]["E - best rule per draw"]["vessels"]["high"] = 0.013
    rec.get("2026-12-24_day2_intervals_cnn_abrupt", "intervals.json")["result"]["auc_differences"]["E - best rule per draw"]["vessels"]["low"] = 0.011
    rec.result("2026-12-24_day2_cnn")["abrupt_by_budget"]["2"]["E"] = [np.mean(run["abrupt_by_budget"]["2"]["E"])] * 5
    with pytest.raises(ValueError):
        A.second_day_table(rec, A.Numbers())


def test_published_detectors_on_the_second_day_and_their_guard():
    rec = A.Records(RUNS)
    rows = A.second_day_published(rec, A.Numbers()).splitlines()
    merged = json.loads((RUNS / "2026-12-24_day2_multirocket_motion/detector.json").read_text())["result"]
    assert len(rows) == 11 and all(r.count(" & ") == 6 for r in rows)
    assert rows[0].startswith(f"MultiRocket-Hydra, joint & {np.mean([merged['auc'][f]['joint:paired'] for f in A.HELD_OUT]):.3f} & ")
    res = rec.get("2026-12-24_day2_readings_multirocket", "readings.json")["result"]["multirocket motion"]["groups"]
    res["abrupt"]["contrasts"]["joint:paired - best rule"]["verdict"] = "trails"
    with pytest.raises(ValueError, match="second day no longer holds"):
        A.second_day_published(rec, A.Numbers())
