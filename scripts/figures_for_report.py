"""Figures for paper"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "results" / "final_evaluation" / "test_results.json"
HISTORY = ROOT / "logs" / "adversarial_history.csv"
BASE_HISTORY = ROOT / "logs" / "baseline_history.csv"
OUT = ROOT / "results" / "final_evaluation" / "figures"


def get_result(records: list[dict], model: str, attack: str, budget: int) -> float:
    matches = [
        r
        for r in records
        if r["model"] == model
        and r["attack"] == attack
        and r["epsilon_numerator"] == budget
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one record for {model} {attack} {budget}/255"
        )
    if matches[0]["n"] != 10000:
        raise ValueError("Paper plots require the complete 10,000-image test set")
    return float(matches[0]["empirical_robust_accuracy_percent"])


def main() -> None:
    payload = json.loads(RECORDS.read_text(encoding="utf-8"))
    if payload["count"] != 10000:
        raise ValueError("Expected a full 10,000-image test record")
    records = payload["records"]
    with HISTORY.open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    with BASE_HISTORY.open(newline="", encoding="utf-8") as f:
        baseline_history = list(csv.DictReader(f))
    if len(history) != 30 or len(baseline_history) != 30:
        raise ValueError("Missing 30-epoch training records")
    if [int(row["epoch"]) for row in history] != list(range(1, 31)):
        raise ValueError("Defended training epoch sequence does not match")
    if [int(row["epoch"]) for row in baseline_history] != list(range(1, 31)):
        raise ValueError("Baseline training epoch sequence does not match")
    OUT.mkdir(parents=True, exist_ok=True)

    # Figure 1 Empirical robust accuracy, as plotted in the manuscript
    eps = [0, 2, 4, 8]
    series = []
    for model, label in (("baseline", "Standard"), ("fgsm_trained", "FGSM-trained")):
        for attack, attack_label in (("fgsm", "FGSM"), ("pgd", "PGD")):
            series.append(
                (
                    f"{label}: {attack_label}",
                    [get_result(records, model, "clean", 0)]
                    + [get_result(records, model, attack, k) for k in eps[1:]],
                )
            )
    # Preserve the same series order, colors, markers and axis limits as the paper
    fig, ax = plt.subplots(figsize=(6.1, 3.65))
    for (name, yy), color, style, mark in zip(
        series,
        ["#25598B", "#25598B", "#BC5538", "#BC5538"],
        ["--", "-", "--", "-"],
        ["s", "o", "s", "o"],
    ):
        ax.plot(eps, yy, label=name, color=color, ls=style, marker=mark, lw=2, ms=5.0)
    ax.set(
        xlabel=r"Perturbation budget $\varepsilon$ (pixel values / 255)",
        ylabel="Empirical robust accuracy (%)",
        ylim=(-4, 100),
        xlim=(-0.35, 8.35),
    )
    ax.set_xticks(eps)
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.98)
    fig.tight_layout()
    fig.savefig(OUT / "robust_accuracy.pdf", bbox_inches="tight")
    fig.savefig(OUT / "robust_accuracy.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 2 Both defended-model validation accuracies per epoch
    epochs = [int(row["epoch"]) for row in history]
    clean_val = [float(row["clean_val_accuracy_pct"]) for row in history]
    pgd_val = [float(row["pgd10_monitor_accuracy_pct"]) for row in history]
    if pgd_val.index(max(pgd_val)) != 25 or round(max(pgd_val), 2) != 36.4:
        raise ValueError("Training history differs from paper checkpoint selection")
    fig, ax = plt.subplots(figsize=(6.1, 3.35))
    ax.plot(
        epochs, clean_val, label="Clean validation (5,000)", lw=1.8, color="#25598B"
    )
    ax.plot(epochs, pgd_val, label="PGD-10 monitor (500)", lw=1.8, color="#BC5538")
    ax.axvline(26, color="#777777", ls=":", lw=1.0)
    ax.scatter([26], [36.4], s=35, facecolors="white", edgecolors="#BC5538", zorder=5)
    ax.annotate(
        "Epoch 26 chosen",
        xy=(26, 36.4),
        xytext=(15, 24),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "lw": 0.7},
    )
    ax.set(xlabel="Training epoch", ylabel="Accuracy (%)", xlim=(1, 30), ylim=(15, 80))
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.grid(alpha=0.20)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.94)
    fig.tight_layout()
    fig.savefig(OUT / "defended_validation_history.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / "defended_validation_history.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 3 Recorded training plus validation time, not attack-evaluation time
    baseline_seconds = float(baseline_history[-1]["cumulative_seconds"])
    defense_seconds = float(history[-1]["cumulative_seconds"])
    stored = payload["prior_training_times_seconds"]
    if (
        abs(baseline_seconds - float(stored["baseline"])) > 0.02
        or abs(defense_seconds - float(stored["fgsm_trained"])) > 0.02
    ):
        raise ValueError("Training durations disagree with frozen evaluation metadata")
    times = [float(stored["baseline"]), float(stored["fgsm_trained"])]
    fig, ax = plt.subplots(figsize=(5.6, 2.55))
    bars = ax.barh(
        ["Standard training", "FGSM adversarial training"],
        times,
        color=["#25598B", "#BC5538"],
        height=0.48,
    )
    ax.set(xlabel="Training and validation duration (seconds)", xlim=(0, 730))
    for bar, val in zip(bars, times):
        ax.text(
            val + 11,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} s",
            va="center",
            fontsize=9,
        )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "training_duration.pdf", bbox_inches="tight")
    fig.savefig(OUT / "training_duration.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Generated three paper figures (PNG and PDF) at {OUT}")


if __name__ == "__main__":
    main()
