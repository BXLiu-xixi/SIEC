"""Recompute the released metrics from the frame-level CSVs using Python 3."""
import csv
from collections import Counter
from math import isclose, sqrt, log, hypot
from statistics import mean, median, stdev
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scores(counts):
    tn, fp, fn, tp = counts
    total = sum(counts)
    require((tp + fn) * (tn + fp) > 0, "Both reference classes are required")
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    f1 = 2 * tp / (2 * tp + fp + fn)
    f0 = 2 * tn / (2 * tn + fp + fn)
    den = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(evaluated_frames=total, TP=tp, TN=tn, FP=fp, FN=fn,
                accuracy_pct=100 * (tp + tn) / total,
                balanced_accuracy_pct=50 * (recall + specificity),
                precision_pct=100 * tp / (tp + fp) if tp + fp else None,
                recall_pct=100 * recall, specificity_pct=100 * specificity,
                f1_pct=100 * f1, macro_f1_pct=50 * (f1 + f0),
                MCC=(tp * tn - fp * fn) / den if den else None)


def check_scores(row, counts):
    for field, value in scores(counts).items():
        ok = (row[field] == "") if value is None else isclose(
            float(row[field]), value, rel_tol=1e-8, abs_tol=1e-8)
        require(ok, f"{row.get('video_id', 'pooled')} {row['method']} {field}")


def check_decisions(names, switches):
    decisions = list(rows("results/decisions.csv"))
    by_video = {r["video_id"]: r for r in decisions}
    require(len(decisions) == len(names) and set(by_video) == names, "Decision coverage")
    for name, row in by_video.items():
        require(0.5 <= float(row["dominant_weight"]) <= 1, name)
        closer = float(row["other_distance_deg"]) < float(row["dominant_distance_deg"])
        tighter = float(row["other_spread_deg"]) < float(row["dominant_spread_deg"])
        selected = "Alternative" if closer and tighter else "Dominant"
        require(row["criteria_disagree"] == str(int(closer)), name)
        require(row["selected_component"] == selected, name)
        require((name in switches) == (selected == "Alternative"), name)
        if name in switches:
            require(isclose(float(switches[name]["dominant_weight_pct"]),
                            100 * float(row["dominant_weight"]), abs_tol=1e-7), name)
            require(row["evaluated_frames"] == switches[name]["evaluated_frames"], name)
    require(len(switches) == 5, "Table 3 selection count")
    require(sum(int(r["evaluated_frames"]) for r in switches.values()) == 33058, "Table 3 frames")
    return by_video


def component(row):
    """Return the log density up to a common constant for the fitted bivariate normal."""
    yaw, pitch = float(row["yaw_deg"]), float(row["pitch_deg"])
    yy, yp, py, pp = (float(row["cov_" + key + "_deg2"]) for key in ("yy", "yp", "py", "pp"))
    det = yy * pp - yp * py
    require(yy > 0 and det > 0 and isclose(yp, py, abs_tol=1e-10), row["video_id"])
    log_det = log(det)

    def density(y, p):
        a, b = y - yaw, p - pitch
        return -0.5 * (log_det + (pp * a * a - (yp + py) * a * b + yy * b * b) / det)

    return density


def check_estimates(name, preds, params, decision):
    models = {}
    for key in ("l2cs", "6drepnet"):
        d, a = (params[name, key, c] for c in ("Dominant", "Alternative"))
        require(float(d["weight"]) >= 0.5 and isclose(float(d["weight"]) + float(a["weight"]), 1), name)
        require(d["fit_frames"] == a["fit_frames"], name)
        models[key] = component(d), component(a)
        if key == "l2cs":
            require(isclose(float(d["weight"]), float(decision["dominant_weight"])), name)
            for prefix, row in (("dominant", d), ("other", a)):
                distance = hypot(float(row["yaw_deg"]), float(row["pitch_deg"]))
                spread = sqrt(float(row["cov_yy_deg2"]) + float(row["cov_pp_deg2"]))
                require(isclose(distance, float(decision[prefix + "_distance_deg"])), name)
                require(isclose(spread, float(decision[prefix + "_spread_deg"])), name)
    estimates = list(rows(f"results/estimates/{name}.csv"))
    require(len(estimates) == len(preds), name)
    fitted = Counter()
    for i, (e, pred) in enumerate(zip(estimates, preds)):
        expected = {"always_contact": "1", "always_non_contact": "0"}
        for key, field, threshold in (("nitec", "nitec_score", 0.5), ("chong_09", "chong_score", 0.9)):
            expected[key] = "" if not e[field] else str(int(float(e[field]) >= threshold))
        for key, (dominant, alternative) in models.items():
            y, p = e[key + "_yaw_deg"], e[key + "_pitch_deg"]
            if bool(y) != bool(p):
                raise ValueError(f"Missing angle for {name} {key} frame {i}")
            if not y:
                for angle in (5, 15, 25):
                    expected[f"{key}_{angle}deg"] = ""
                expected[key + "_gmm_weight"] = ""
                if key == "l2cs":
                    expected["l2cs_adaptive_gmm"] = ""
                continue
            fitted[key] += 1
            yaw, pitch = float(y), float(p)
            radius = max(abs(yaw), abs(pitch))
            # Equal priors make a posterior of at least 0.5 equivalent to
            # the selected component having the larger or equal density.
            diff = dominant(yaw, pitch) - alternative(yaw, pitch)
            for angle in (5, 15, 25):
                expected[f"{key}_{angle}deg"] = str(int(radius <= angle))
            expected[key + "_gmm_weight"] = str(int(diff >= 0))
            if key == "l2cs":
                use_other = decision["selected_component"] == "Alternative"
                expected["l2cs_adaptive_gmm"] = str(int(diff <= 0 if use_other else diff >= 0))
        require(int(e["frame"]) == i and all(pred[k] == v for k, v in expected.items()),
                f"{name} frame {i} prediction mismatch")
    for key in models:
        require(fitted[key] == int(params[name, key, "Dominant"]["fit_frames"]), name)


def check_dataset(videos, totals):
    require(len({v["participant_id"] for v in videos}) == 36 and
            len({v["session_id"] for v in videos}) == 23, "Participant/session counts")
    lengths = [int(v["frames"]) for v in videos]
    require((min(lengths), median(lengths), max(lengths)) == (2040, 5940, 21480), "Video lengths")
    require(sum(lengths) == 426900 and sum(totals["l2cs_adaptive_gmm"]) == 412418, "Frame counts")
    require(sum(int(v["eye_contact"]) for v in videos) == 312798 and
            sum(int(v["no_eye_contact"]) for v in videos) == 114102, "Annotation counts")
    bounds = [0, 3600, 5400, 7200, 9000, float("inf")]
    print("Table 1 | Frames per video | Videos | Contact | Non-contact | Total")
    for lo, hi in zip(bounds, bounds[1:]):
        group = [v for v in videos if lo <= int(v["frames"]) < hi]
        label = f"{lo}-{hi - 1}" if hi != float("inf") else f">={lo}"
        print(label, len(group), *(sum(int(v[k]) for v in group)
                                   for k in ("eye_contact", "no_eye_contact", "frames")), sep=" | ")


def main():
    videos = list(rows("videos.csv"))
    pooled = {r["method"]: r for r in rows("results/pooled_metrics.csv")}
    individual = {(r["video_id"], r["method"]): r
                  for r in rows("results/per_video_metrics.csv")}
    switches = {r["video_id"]: r for r in rows("results/component_switches.csv")}
    names = {r["video_id"] for r in videos}
    require(len(names) == len(videos) == 65 and len(pooled) == 13, "Unexpected release size")
    require(len(individual) == len(videos) * len(pooled), "Incomplete per-video metrics")
    decisions = check_decisions(names, switches)
    ba_fields = {"l2cs_gmm_weight": "weight_ba_pct", "l2cs_adaptive_gmm": "adaptive_ba_pct",
                 "l2cs_15deg": "l2cs_15deg_ba_pct", "chong_09": "chong_09_ba_pct"}
    param_rows = list(rows("results/gmm_parameters.csv"))
    params = {(r["video_id"], r["model"], r["component"]): r for r in param_rows}
    require(len(params) == len(param_rows) == 4 * len(videos), "GMM parameters")
    for folder in ("annotations", "results/predictions", "results/estimates"):
        require({p.stem for p in (ROOT / folder).glob("*.csv")} == names, folder)
    totals = {m: [0] * 4 for m in pooled}
    video_ba = {m: [] for m in pooled}
    for video in videos:
        name = video["video_id"]
        labels = list(rows(f"annotations/{name}.csv"))
        preds = list(rows(f"results/predictions/{name}.csv"))
        require(len(labels) == len(preds) == int(video["frames"]), name)
        check_estimates(name, preds, params, decisions[name])
        counts = {m: [0] * 4 for m in pooled}
        frequencies = Counter()
        changed = False
        for i, (a, p) in enumerate(zip(labels, preds)):
            require(int(a["frame"]) == int(p["frame"]) == i, f"{name} frame {i}")
            require(abs(float(a["time_sec"]) - i / int(video["fps"])) < 1e-6, name)
            y = a["eye_contact"]
            frequencies[y] += 1
            values = [p[m] for m in pooled]
            require(all(x in ("", "0", "1") for x in [y] + values), name)
            valid = y != "" and "" not in values
            require(p["common_valid"] == str(int(valid)), f"{name} mask {i}")
            if valid:
                changed |= p["l2cs_gmm_weight"] != p["l2cs_adaptive_gmm"]
                offset = 2 * int(y)
                for method in pooled:
                    counts[method][offset + int(p[method])] += 1
        for key, field in (("1", "eye_contact"), ("0", "no_eye_contact"), ("", "unlabelled")):
            require(frequencies[key] == int(video[field]), name)
        require(changed == (name in switches), name)
        require(int(decisions[name]["evaluated_frames"]) == int(video["evaluated"]), name)
        for method, c in counts.items():
            require(sum(c) == int(video["evaluated"]), name)
            check_scores(individual[name, method], c)
            video_ba[method].append(scores(c)["balanced_accuracy_pct"])
            if method in ba_fields:
                require(isclose(float(decisions[name][ba_fields[method]]), video_ba[method][-1],
                                abs_tol=1e-7), f"{name} {method} BA")
            totals[method] = [x + y for x, y in zip(totals[method], c)]
            if changed and method in ("l2cs_15deg", "l2cs_gmm_weight", "l2cs_adaptive_gmm"):
                require(isclose(float(switches[name][method + "_ba_pct"]),
                                scores(c)["balanced_accuracy_pct"], rel_tol=1e-8), name)
    summary = {r["method"]: r for r in rows("results/video_summary.csv")}
    for method in pooled:
        check_scores(pooled[method], totals[method])
        values = video_ba[method]
        ours = video_ba["l2cs_adaptive_gmm"]
        tests = {"mean_video_ba_pct": mean(values), "sd_video_ba_pct": stdev(values),
                 "median_video_ba_pct": median(values),
                 "adaptive_higher": sum(a > b for a, b in zip(ours, values)),
                 "adaptive_lower": sum(a < b for a, b in zip(ours, values)),
                 "equal_ba": sum(a == b for a, b in zip(ours, values))}
        for key, val in tests.items():
            require(isclose(float(summary[method][key]), val, abs_tol=1e-6), f"{method} {key}")
    check_dataset(videos, totals)
    print(f"Verified {len(videos)} videos and {len(pooled)} methods.")
    print(f"Verified {len(decisions)} decisions and all {len(switches)} switches in Table 3.")
    print(f"Common frames = {sum(totals['l2cs_adaptive_gmm']):,}")
    for method, c in totals.items():
        print(f"{method:24s} BA = {scores(c)['balanced_accuracy_pct']:.2f}%")


if __name__ == "__main__":
    main()
