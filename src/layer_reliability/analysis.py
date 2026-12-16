"""Patient-level paired contrast and bootstrap analysis for the 24-fit pilot.

Implements the exact protocol estimands from docs/pilot-protocol.md:
- Reversal penalty: R(p, t) = mean_lesion[NLL(reversed) - NLL(aligned)]
- Primary contrast: [R(early, correlated) - R(early, randomized)]
                  - [R(late, correlated) - R(late, randomized)]
- Patient-level bootstrap uncertainty carrying all lesions, cue versions,
  and model predictions together.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from .calibration import binary_metrics, sample_nll


def _load_predictions(pilot_dir: Path) -> dict[tuple[str, str, int], dict[str, dict[str, dict[str, Any]]]]:
    """Load predictions indexed by (arm, regime, seed) -> condition -> patient_id -> row."""
    data: dict[tuple[str, str, int], dict[str, dict[str, dict[str, Any]]]] = {}
    for pred_file in sorted(pilot_dir.glob("*/predictions.csv")):
        with pred_file.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (row["arm"], row["regime"], int(row["seed"]))
                cond = row["condition"]
                pid = row["patient_id"]
                data.setdefault(key, {}).setdefault(cond, {})[pid] = {
                    "label": int(row["label"]),
                    "raw_logit": float(row["raw_logit"]),
                    "calibrated_logit": float(row["calibrated_logit"]),
                    "temperature": float(row["temperature"]),
                }
    return data


def _reversal_penalty(
    fit_preds: dict[str, dict[str, dict[str, Any]]],
    patient_ids: list[str],
    logit_field: str,
) -> float:
    aligned = fit_preds["aligned"]
    reversed_ = fit_preds["reversed"]
    diffs = []
    for pid in patient_ids:
        lbl = aligned[pid]["label"]
        nll_rev = sample_nll(lbl, reversed_[pid][logit_field], temperature=1.0)
        nll_ali = sample_nll(lbl, aligned[pid][logit_field], temperature=1.0)
        diffs.append(nll_rev - nll_ali)
    return sum(diffs) / len(diffs)


def _signed_logit_shift(
    fit_preds: dict[str, dict[str, dict[str, Any]]],
    patient_ids: list[str],
    logit_field: str,
) -> float:
    """Mean signed shift toward cue: positive when aligned increases correct-class logit."""
    aligned = fit_preds["aligned"]
    reversed_ = fit_preds["reversed"]
    shifts = []
    for pid in patient_ids:
        sign = 1.0 if aligned[pid]["label"] == 1 else -1.0
        shifts.append(sign * (aligned[pid][logit_field] - reversed_[pid][logit_field]))
    return sum(shifts) / len(shifts)


def _percentile(sorted_vals: list[float], q: float) -> float:
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def analyze_pilot(
    pilot_dir: Path,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 42,
    report_title: str = "Paired Cue Pilot Analysis",
    check_confirmation_hypotheses: bool = False,
) -> dict[str, Any]:
    """Compute primary contrast, per-arm penalties, secondary diagnostics, and bootstrap CIs."""
    pilot_dir = Path(pilot_dir)
    preds = _load_predictions(pilot_dir)
    if not preds:
        raise FileNotFoundError(f"No predictions.csv files found under {pilot_dir}")

    arms = sorted({k[0] for k in preds})
    regimes = sorted({k[1] for k in preds})
    seeds = sorted({k[2] for k in preds})

    first_fit = next(iter(preds.values()))
    patient_ids = sorted(first_fit["aligned"].keys())

    def compute_for_patients(pids: list[str], logit_field: str) -> dict[str, Any]:
        per_arm_regime: dict[str, dict[str, dict[str, float]]] = {}
        for arm in arms:
            per_arm_regime[arm] = {}
            for regime in regimes:
                seed_vals = {}
                for seed in seeds:
                    if (arm, regime, seed) in preds:
                        seed_vals[str(seed)] = _reversal_penalty(preds[(arm, regime, seed)], pids, logit_field)
                if seed_vals:
                    per_arm_regime[arm][regime] = {
                        "mean": sum(seed_vals.values()) / len(seed_vals),
                        "by_seed": seed_vals,
                    }

        contrast_by_seed: dict[str, float] = {}
        for seed in seeds:
            needed = [
                ("early", "correlated", seed),
                ("early", "randomized", seed),
                ("late", "correlated", seed),
                ("late", "randomized", seed),
            ]
            if all(k in preds for k in needed):
                r_ec = _reversal_penalty(preds[("early", "correlated", seed)], pids, logit_field)
                r_er = _reversal_penalty(preds[("early", "randomized", seed)], pids, logit_field)
                r_lc = _reversal_penalty(preds[("late", "correlated", seed)], pids, logit_field)
                r_lr = _reversal_penalty(preds[("late", "randomized", seed)], pids, logit_field)
                contrast_by_seed[str(seed)] = (r_ec - r_er) - (r_lc - r_lr)

        primary = (
            sum(contrast_by_seed.values()) / len(contrast_by_seed)
            if contrast_by_seed
            else None
        )
        return {"reversal_penalty": per_arm_regime, "primary_contrast": primary, "contrast_by_seed": contrast_by_seed}

    results: dict[str, Any] = {
        "n_patients": len(patient_ids),
        "arms": arms,
        "regimes": regimes,
        "seeds": seeds,
        "bootstrap_resamples": bootstrap_resamples,
    }

    for mode, logit_field in (("calibrated", "calibrated_logit"), ("uncalibrated", "raw_logit")):
        point = compute_for_patients(patient_ids, logit_field)
        rng = random.Random(bootstrap_seed)
        boot_contrasts: list[float] = []
        if point["primary_contrast"] is not None:
            n_p = len(patient_ids)
            for _ in range(bootstrap_resamples):
                sample_pids = [patient_ids[rng.randrange(n_p)] for _ in range(n_p)]
                val = compute_for_patients(sample_pids, logit_field)["primary_contrast"]
                if val is not None:
                    boot_contrasts.append(val)
            boot_contrasts.sort()
            point["primary_contrast_ci95"] = [
                _percentile(boot_contrasts, 0.025),
                _percentile(boot_contrasts, 0.975),
            ]
        else:
            point["primary_contrast_ci95"] = None
        results[mode] = point

    # Secondary diagnostics (unmarked AUROC, Brier, ECE, signed logit shift)
    secondary: dict[str, Any] = {}
    for (arm, regime, seed), fit_preds in sorted(preds.items()):
        unmarked = fit_preds["unmarked"]
        labels = [unmarked[p]["label"] for p in patient_ids]
        cal_logits = [unmarked[p]["calibrated_logit"] for p in patient_ids]
        unm_m = binary_metrics(labels, cal_logits, temperature=1.0)
        secondary[f"{arm}_{regime}_seed{seed}"] = {
            "unmarked_auroc": unm_m["auroc"],
            "unmarked_nll_cal": unm_m["nll"],
            "unmarked_brier_cal": unm_m["brier"],
            "unmarked_ece_cal": unm_m["ece"],
            "signed_logit_shift_cal": _signed_logit_shift(fit_preds, patient_ids, "calibrated_logit"),
            "signed_logit_shift_raw": _signed_logit_shift(fit_preds, patient_ids, "raw_logit"),
        }
    results["secondary_diagnostics"] = secondary

    if check_confirmation_hypotheses:
        cal_est = results["calibrated"]["primary_contrast"]
        cal_ci = results["calibrated"]["primary_contrast_ci95"]
        raw_est = results["uncalibrated"]["primary_contrast"]
        h1_direction = (cal_est is not None) and (cal_est < 0.0)
        h1_ci_excludes_zero = (cal_ci is not None) and (cal_ci[1] < 0.0)
        h2_calibration_shift = (
            (cal_est is not None) and (raw_est is not None) and (cal_est < raw_est)
        )
        h2_sign_flip = (
            (cal_est is not None) and (raw_est is not None) and (raw_est > 0.0) and (cal_est < 0.0)
        )

        def _mean_unmarked_auroc(arm_name: str) -> float | None:
            vals = [
                secondary[f"{arm_name}_correlated_seed{s}"]["unmarked_auroc"]
                for s in seeds
                if f"{arm_name}_correlated_seed{s}" in secondary
                and secondary[f"{arm_name}_correlated_seed{s}"]["unmarked_auroc"] is not None
            ]
            return (sum(vals) / len(vals)) if vals else None

        late_auc = _mean_unmarked_auroc("late")
        early_auc = _mean_unmarked_auroc("early")
        h3_tradeoff = (late_auc is not None) and (early_auc is not None) and (late_auc > early_auc)
        results["confirmation_verdict"] = {
            "H1_late_exceeds_early_calibrated": h1_direction,
            "H1_ci95_strictly_negative": h1_ci_excludes_zero,
            "H2_calibration_reduces_early_minus_late": h2_calibration_shift,
            "H2_full_sign_flip": h2_sign_flip,
            "H3_late_exceeds_early_unmarked_auroc": h3_tradeoff,
            "late_unmarked_auroc_corr": late_auc,
            "early_unmarked_auroc_corr": early_auc,
        }

    (pilot_dir / "analysis_summary.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )

    # Generate concise markdown report
    lines = [
        f"# {report_title}",
        "",
        f"- **Patients evaluated:** {len(patient_ids)}",
        f"- **Seeds:** {seeds}",
        f"- **Bootstrap resamples:** {bootstrap_resamples}",
        "",
        "## Primary Contrast: `[R(early, corr) - R(early, rand)] - [R(late, corr) - R(late, rand)]`",
        "",
        "| Scale | Point Estimate | 95% Patient-Bootstrap CI | By Seed |",
        "| --- | ---: | --- | --- |",
    ]
    for mode in ("calibrated", "uncalibrated"):
        est = results[mode]["primary_contrast"]
        ci = results[mode]["primary_contrast_ci95"]
        by_seed = ", ".join(f"s{k}: {v:+.4f}" for k, v in results[mode]["contrast_by_seed"].items())
        est_str = f"{est:+.4f}" if est is not None else "n/a"
        ci_str = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "n/a"
        lines.append(f"| {mode.title()} | {est_str} | {ci_str} | {by_seed} |")

    lines.extend([
        "",
        "## Reversal Penalty `R(p, t)` (Calibrated NLL)",
        "",
        "| Arm | Correlated | Randomized | Diff (Corr - Rand) |",
        "| --- | ---: | ---: | ---: |",
    ])
    cal_rp = results["calibrated"]["reversal_penalty"]
    for arm in arms:
        c_val = cal_rp.get(arm, {}).get("correlated", {}).get("mean")
        r_val = cal_rp.get(arm, {}).get("randomized", {}).get("mean")
        diff = (c_val - r_val) if (c_val is not None and r_val is not None) else None
        c_s = f"{c_val:+.4f}" if c_val is not None else "n/a"
        r_s = f"{r_val:+.4f}" if r_val is not None else "n/a"
        d_s = f"{diff:+.4f}" if diff is not None else "n/a"
        lines.append(f"| {arm} | {c_s} | {r_s} | {d_s} |")

    if "confirmation_verdict" in results:
        v = results["confirmation_verdict"]
        lines.extend([
            "",
            "## Locked Confirmation Hypothesis Verdict",
            "",
            f"- **H1 (Calibrated late > early, Δ < 0):** {v['H1_late_exceeds_early_calibrated']} (95% CI strictly < 0: {v['H1_ci95_strictly_negative']})",
            f"- **H2 (Calibration shifts contrast downward / sign flip):** shift={v['H2_calibration_reduces_early_minus_late']}, full_sign_flip={v['H2_full_sign_flip']}",
            f"- **H3 (Unmarked AUROC late > early):** {v['H3_late_exceeds_early_unmarked_auroc']} (late={v['late_unmarked_auroc_corr']:.3f}, early={v['early_unmarked_auroc_corr']:.3f})" if (v["late_unmarked_auroc_corr"] is not None and v["early_unmarked_auroc_corr"] is not None) else f"- **H3 (Unmarked AUROC late > early):** {v['H3_late_exceeds_early_unmarked_auroc']}",
        ])

    report = "\n".join(lines) + "\n"
    (pilot_dir / "analysis_report.md").write_text(report, encoding="utf-8")
    print(report)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze paired cue pilot results.")
    parser.add_argument("--pilot-dir", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    analyze_pilot(args.pilot_dir, args.bootstrap_resamples, args.bootstrap_seed)


if __name__ == "__main__":
    main()
