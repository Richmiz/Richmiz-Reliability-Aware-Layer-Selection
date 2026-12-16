"""Patient-paired evaluation of locked policies on unmarked cohorts."""

from collections import Counter
from itertools import combinations
from statistics import mean

import numpy as np

from .calibration import binary_metrics, fit_temperature


# The order also resolves exact ties. References never enter the matched search.
LORA = ("early", "middle", "late", "uniform")
ARMS = (*LORA, "frozen", "full")
RULES = ("mean_auroc", "mean_accuracy", "mean_raw_nll", "mean_cal_nll",
         "worst_raw_nll", "worst_cal_nll")
PRIMARY = "worst_cal_nll"
FIXED = ("late", "uniform", "frozen", "full")


def measures(rows, temperature):
    labels = [r["label"] for r in rows]
    logits = [r["logit"] for r in rows]
    if set(labels) != {0, 1} or not np.isfinite(logits).all():
        raise ValueError("Expected finite lesion scores with both classes")
    scores = binary_metrics(labels, logits, temperature=temperature)
    scores["accuracy"] = mean((z >= 0) == y for z, y in zip(logits, labels))
    scores["prevalence"] = mean(labels)
    return scores


def score_candidate(calibration, selection):
    """Fit one temperature on pooled source calibration lesions only."""
    if len(selection) < 2 or set(selection) != set(calibration):
        raise ValueError("Need matching calibration and selection environments")
    pool = [row for rows in calibration.values() for row in rows]
    temperature = fit_temperature([r["label"] for r in pool], [r["logit"] for r in pool])
    by_site = {}
    for site, rows in selection.items():
        by_site[site] = {"raw": measures(rows, 1.0), "cal": measures(rows, temperature)}
    scores = {}
    for metric in ("accuracy", "auroc"):
        scores["mean_" + metric] = mean(site["raw"][metric] for site in by_site.values())
    for mode in ("cal", "raw"):
        losses = [site[mode]["nll"] for site in by_site.values()]
        scores[f"mean_{mode}_nll"] = mean(losses)
        scores[f"worst_{mode}_nll"] = max(losses)
    return {"temperature": temperature, "validation": by_site, "scores": scores}


def select(bank):
    """Select within each paired training seed. A missing fit invalidates the bank."""
    if set(bank) != set(ARMS):
        raise ValueError("Incomplete candidate bank")
    counts = {bank[a]["params"]["trainable_total"] for a in LORA}
    if len(counts) != 1:
        raise ValueError("LoRA parameter budgets differ")
    choices = {}
    for rule in RULES:
        best = max if rule in ("mean_accuracy", "mean_auroc") else min
        choices[rule] = best(LORA, key=lambda a: bank[a]["scores"][rule])
    choices.update({arm: arm for arm in FIXED})
    return choices


def agreement(choices):
    return {f"{a} vs {b}": mean(c[a] == c[b] for c in choices.values())
            for a, b in combinations(RULES, 2)}


def calibration_line(labels, logits):
    """Joint intercept/slope from unpenalized logistic recalibration, diagnostic only."""
    if np.ptp(logits) == 0 or max(logits[labels == 0]) <= min(logits[labels == 1]) or (
            max(logits[labels == 1]) <= min(logits[labels == 0])):
        return None, None  # constant or separated scores
    x = np.column_stack([np.ones(len(labels)), logits])
    beta = np.zeros(2)
    for _ in range(80):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -40, 40)))
        try:
            step = np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]), x.T @ (labels - p))
        except np.linalg.LinAlgError:
            return None, None
        beta += step
        if np.max(np.abs(step)) < 1e-8:
            return tuple(map(float, beta))
    return None, None


def bootstrap_metrics(labels, logits, weights):
    """Each row of weights is a patient resample expanded to all of their lesions."""
    losses = np.logaddexp(0.0, (1 - 2 * labels) * logits)
    nll = weights @ losses / weights.sum(axis=1)
    # Ties get half credit. Aggregate multiplicities within each score first.
    _, group = np.unique(logits, return_inverse=True)
    order = np.argsort(group)
    starts = np.r_[0, np.flatnonzero(np.diff(group[order])) + 1]
    positive = np.add.reduceat((weights * labels)[:, order], starts, axis=1)
    negative = np.add.reduceat((weights * (1 - labels))[:, order], starts, axis=1)
    pairs = positive.sum(axis=1) * negative.sum(axis=1)
    wins = (positive * (np.cumsum(negative, axis=1) - 0.5 * negative)).sum(axis=1)
    auc = np.divide(wins, pairs, out=np.full(len(wins), np.nan), where=pairs > 0)
    return np.column_stack([nll, auc])


def summarize_external(predictions, choices, analysis, margins):
    """One cohort at a time. Resample patients jointly across policies and seeds."""
    def key(row):
        return row["patient_id"], row["lesion_id"], row["label"]

    first = next(iter(next(iter(predictions.values())).values()))
    keys = [key(r) for r in first]
    if len(set(keys)) != len(keys) or predictions.keys() != choices.keys():
        raise ValueError("Repeated lesions or missing seeds")
    labels = np.array([k[2] for k in keys])
    _, groups = np.unique([k[0] for k in keys], return_inverse=True)
    patients = len(set(groups))
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    draws = rng.multinomial(patients, np.full(patients, 1 / patients),
                            size=analysis["bootstrap_resamples"])
    weights = draws[:, groups].astype(float)
    metrics = {}
    resamples = {}
    for seed, fits in predictions.items():
        metrics[seed] = {}
        resamples[seed] = {}
        for arm, rows in fits.items():
            if [key(r) for r in rows] != keys:
                raise ValueError("Unpaired external predictions")
            temp = rows[0]["temperature"]
            point = measures(rows, temp)
            logits = np.array([r["logit"] for r in rows]) / temp
            point["intercept"], point["slope"] = calibration_line(labels, logits)
            point["raw_nll"] = measures(rows, 1.0)["nll"]
            metrics[seed][arm] = point
            resamples[seed][arm] = bootstrap_metrics(labels, logits, weights)

    means, boot = {}, {}
    for policy in (*RULES, *FIXED):
        selected = [metrics[s][c[policy]] for s, c in choices.items()]
        means[policy] = {k: mean(m[k] for m in selected) if all(m[k] is not None for m in selected)
                         else None for k in selected[0]}
        boot[policy] = np.mean([resamples[s][c[policy]] for s, c in choices.items()], axis=0)

    contrasts = {}
    for other in means:
        if other == PRIMARY:
            continue
        paired = boot[PRIMARY] - boot[other]
        contrast = {}
        for i, metric in enumerate(("nll", "auroc")):
            valid = paired[:, i][np.isfinite(paired[:, i])]
            contrast[metric] = {
                "difference": means[PRIMARY][metric] - means[other][metric],
                "patient_ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
                "valid_resamples": len(valid),
                "by_seed": {s: metrics[s][c[PRIMARY]][metric] - metrics[s][c[other]][metric]
                            for s, c in choices.items()},
            }
        contrasts[other] = contrast
    main = contrasts["mean_auroc"]
    auc_ci = main["auroc"]["patient_ci95"]
    meets = (auc_ci is not None and main["nll"]["patient_ci95"][1] < -margins["min_nll_gain"]
             and auc_ci[0] >= -margins["max_auroc_drop"])
    return {"patients": patients, "lesions": len(keys), "labels": dict(Counter(map(int, labels))),
            "per_seed": metrics, "selected_means": means, "primary_minus_comparator": contrasts,
            "meets_prespecified_margins_vs_mean_auroc": meets}
