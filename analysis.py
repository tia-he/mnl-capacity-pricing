"""Multinomial-logit (MNL) pricing with time-slot capacity constraints.

Calibrates segment MNL models from willingness-to-pay survey data, then solves
unconstrained, capacity-constrained and peak/off-peak pricing problems.

Run: python analysis.py
"""
from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
SLOTS = ["6am_9am", "9am_noon", "Noon_2pm", "2pm_5pm", "5pm_9pm", "9pm_close"]
LABELS = ["6-9 am", "9 am-noon", "Noon-2 pm", "2-5 pm", "5-9 pm", "9-11 pm"]
HOURS = np.array([3, 3, 2, 3, 4, 2])
MEMBERS = np.array([2920, 7080])


def choice_probabilities(mean, scale, prices):
    # The outside (no-purchase) option has normalized utility zero.
    return softmax(np.r_[0., (mean - prices) / scale])[1:]


def evaluate_menu(prices, means, scales, peak=None):
    student = np.full(6, prices[0])
    general = np.full(6, prices[1]) if peak is None else np.where(peak, prices[2], prices[1])
    menus = np.array([student, general])
    shares = np.array([choice_probabilities(means[g], scales[g], menus[g]) for g in range(2)])
    weekly = MEMBERS[:, None] * shares
    hourly = weekly / (7 * HOURS)
    daily_revenue = np.sum(weekly * menus) / 7
    return float(daily_revenue), weekly, hourly


def optimize_prices(means, scales, capacity=False, peak=None):
    # Price order: student, general; or student, off-peak, peak.
    dimension = 2 if peak is None else 3
    constraints = [{"type": "ineq", "fun": lambda p: np.diff(p)}]
    if capacity:
        constraints.append({"type": "ineq", "fun": lambda p:
                            20 - evaluate_menu(p, means, scales, peak)[2].sum(axis=0)})
    starts = [[80, 90], [110, 120], [140, 150]] if dimension == 2 else [
        [80, 90, 100], [100, 115, 130], [130, 140, 160]]
    solutions = []
    for start in starts:
        result = minimize(lambda p: -evaluate_menu(p, means, scales, peak)[0] / 10000,
                          start, method="SLSQP", bounds=[(0, 500)] * dimension,
                          constraints=constraints,
                          options={"ftol": 1e-12, "maxiter": 500})
        feasible = all(np.min(c["fun"](result.x)) >= -1e-7 for c in constraints)
        if result.success and feasible:
            solutions.append(result)
    if not solutions:
        raise RuntimeError("No converged, feasible solution.")
    return min(solutions, key=lambda r: r.fun).x


def feasible_cent_prices(prices, means, scales, peak=None):
    # Rounding each price independently can violate a binding capacity constraint.
    candidates = []
    for offsets in product(range(4), repeat=len(prices)):
        p = (np.floor(100 * prices) + offsets) / 100
        revenue, _, hourly = evaluate_menu(p, means, scales, peak)
        if np.all(np.diff(p) >= 0) and hourly.sum(axis=0).max() <= 20 + 1e-10:
            candidates.append((revenue, p))
    if not candidates:
        raise RuntimeError("Expand the rounding search.")
    return max(candidates, key=lambda pair: pair[0])[1]


def save_figure(fig, name):
    fig.tight_layout()
    for extension in ("pdf", "png"):
        fig.savefig(BASE / "figures" / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    for folder in ("results", "figures"):
        (BASE / folder).mkdir(exist_ok=True)
    data = pd.read_csv(BASE / "data" / "health_club_wtp_survey.csv")
    assert len(data) == 1000 and data.Client.is_unique and not data.isna().any().any()
    assert data.Type.value_counts().to_dict() == {2: 469, 1: 292, 3: 239}
    samples = [data.loc[data.Type == 1, SLOTS], data.loc[data.Type != 1, SLOTS]]

    # Q1-Q2: WTP moments and the case appendix's MNL calibration.
    means = np.array([sample.mean().to_numpy() for sample in samples])
    variances = np.array([sample.var(ddof=0).to_numpy() for sample in samples])
    scales = np.sqrt(6 * variances.mean(axis=1)) / np.pi
    parameters = pd.DataFrame({"slot": SLOTS, "student_mean": means[0],
                               "student_sd": np.sqrt(variances[0]),
                               "general_mean": means[1], "general_sd": np.sqrt(variances[1]),
                               "student_intercept": means[0] / scales[0],
                               "general_intercept": means[1] / scales[1]})
    parameters.to_csv(BASE / "results/model_parameters.csv", index=False)
    # Illustrate why identical mean WTP cannot reproduce heterogeneous choices.
    utility = samples[0].to_numpy() - 65
    choices = np.argmax(np.column_stack([utility, np.zeros(len(utility))]), axis=1)
    counts = np.bincount(choices, minlength=7)
    pd.DataFrame({"choice": SLOTS + ["No purchase"], "count_at_65": counts,
                  "share_at_65": counts / len(utility)}).to_csv(
                      BASE / "results/student_choices_at_65.csv", index=False)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(8, 4.5), sharex=True, sharey=True)
    for i, ax in enumerate(axes.flat):
        ax.hist(samples[0].iloc[:, i], bins=np.arange(0, 161, 10), color="#5283a6",
                edgecolor="white")
        ax.axvline(means[0, i], color="#b95d32", linestyle="--", linewidth=1.3)
        ax.set(title=LABELS[i], xlabel="WTP ($)", ylabel="Students", xlim=(0, 160))
    save_figure(fig, "student_histograms")

    # Q3-Q4: segment-specific flat rates without and with capacity.
    q3 = optimize_prices(means, scales)
    q4 = optimize_prices(means, scales, capacity=True)
    # Q5: compare every nonempty, proper peak set (62 possibilities).
    alternatives = []
    for mask in product([False, True], repeat=6):
        peak = np.array(mask)
        if peak.all() or not peak.any():
            continue
        prices = optimize_prices(means, scales, capacity=True, peak=peak)
        revenue, _, hourly = evaluate_menu(prices, means, scales, peak)
        alternatives.append({"peak": ";".join(np.array(SLOTS)[peak]),
                             "student_price": prices[0], "offpeak_price": prices[1],
                             "peak_price": prices[2], "daily_revenue": revenue,
                             "max_hourly": hourly.sum(axis=0).max()})
    alternatives = pd.DataFrame(alternatives).sort_values("daily_revenue", ascending=False)
    alternatives.to_csv(BASE / "results/peak_set_comparison.csv", index=False)
    best = alternatives.iloc[0]
    peak = np.isin(SLOTS, best.peak.split(";"))
    q5 = best[["student_price", "offpeak_price", "peak_price"]].to_numpy(dtype=float)

    summary, details = [], {}
    for name, prices, mask in [("Q3", q3, None), ("Q4b", q4, None), ("Q5", q5, peak)]:
        revenue, weekly, hourly = evaluate_menu(prices, means, scales, mask)
        details[name] = {"prices": prices.tolist(), "daily_revenue": revenue,
                         "weekly_sessions": weekly.sum(axis=1).tolist(),
                         "hourly_by_segment": hourly.tolist()}
        if name != "Q3":
            rounded = feasible_cent_prices(prices, means, scales, mask)
            rounded_revenue, _, rounded_hourly = evaluate_menu(rounded, means, scales, mask)
            details[name].update(cents_prices=rounded.tolist(), cents_daily_revenue=rounded_revenue,
                                 cents_max_hourly=float(rounded_hourly.sum(axis=0).max()))
        pd.DataFrame({"slot": SLOTS, "hours": HOURS,
                      "student_weekly": weekly[0], "general_weekly": weekly[1],
                      "student_hourly": hourly[0], "general_hourly": hourly[1],
                      "total_hourly": hourly.sum(axis=0),
                      "capacity_percent": 100 * hourly.sum(axis=0) / 20}).to_csv(
                          BASE / f"results/{name}_utilization.csv", index=False)
        summary.append({"scenario": name, "student_price": prices[0],
                        "general_offpeak_price": prices[1], "general_peak_price": prices[-1],
                        "daily_gross_revenue": revenue, "gym_daily_50pct": revenue / 2,
                        "daily_sessions": weekly.sum() / 7,
                        "max_hourly": hourly.sum(axis=0).max()})
    summary = pd.DataFrame(summary)
    summary.to_csv(BASE / "results/scenario_summary.csv", index=False)
    output = {"means": means.tolist(), "variances_ddof0": variances.tolist(),
              "scales": scales.tolist(), "price_coefficients": (-1 / scales).tolist(),
              "student_choices_at_65": counts.tolist(), "q5_peak": np.array(SLOTS)[peak].tolist(),
              "scenarios": details}
    (BASE / "results/results.json").write_text(json.dumps(output, indent=2))

    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    x = np.arange(6)
    for k, (name, color) in enumerate(zip(details, ["#aebbc5", "#5283a6", "#b95d32"])):
        ax.bar(x + (k - 1) * 0.25, np.array(details[name]["hourly_by_segment"]).sum(axis=0),
               width=0.25, label=name, color=color)
    ax.axhline(20, color="#333333", linestyle="--", linewidth=1, label="Capacity")
    ax.set(xticks=x, xticklabels=LABELS, ylabel="Expected sessions per hour")
    ax.legend(frameon=False, ncol=4)
    save_figure(fig, "hourly_utilization")
    print(parameters.round(4).to_string(index=False))
    print("MNL scales:", scales)
    print(summary.round(4).to_string(index=False))
    print("Q5 peak slots:", output["q5_peak"])


if __name__ == "__main__":
    main()
