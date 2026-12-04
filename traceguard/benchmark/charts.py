from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402

from traceguard.schemas.benchmark import BaselineName, BenchmarkReport, ChaosType  # noqa: E402

LABELS = {
    BaselineName.PURE_VLM: "Pure VLM",
    BaselineName.STATIC_PLAYWRIGHT: "Static Playwright",
    BaselineName.NAIVE_CACHE: "Naive Cache",
    BaselineName.TRACEGUARD_2_0: "TraceGuard 2.0",
}
CHAOS_LABELS = {
    ChaosType.NONE: "Clean",
    ChaosType.LOCATOR_STRUCTURAL: "Locator drift",
    ChaosType.DATA_ORDER: "Order drift",
    ChaosType.STATE_DRIFT: "Fake toast",
    ChaosType.MODAL_TIMING: "Blocking modal",
    ChaosType.ADVERSARIAL_DECOY: "Adversarial decoy",
}
_COLORS = dict(zip(BaselineName, ("#5265A7", "#CB7650", "#9C557F", "#008470"), strict=True))


def _save(fig, output_dir: Path, name: str) -> str:
    path = output_dir / name
    try:
        fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return str(path)


def _format_axis(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.23)
    ax.set_axisbelow(True)


def generate_charts(report: BenchmarkReport, output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_condition = {(row.baseline, row.chaos_type): row for row in report.aggregates_by_chaos}
    kinds = [kind for kind in ChaosType if kind != ChaosType.NONE]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1), sharey=True)
    width = 0.19
    for ax, field, title in zip(
        axes, ("true_success_rate", "silent_failure_rate"),
        ("True task success", "Silent failure"), strict=True,
    ):
        for index, baseline in enumerate(BaselineName):
            values = [100 * getattr(by_condition[baseline, kind.value], field) for kind in kinds]
            ax.bar([x + (index - 1.5) * width for x in range(len(kinds))], values, width,
                   color=_COLORS[baseline], label=LABELS[baseline])
        ax.set_xticks(range(len(kinds)), [CHAOS_LABELS[k] for k in kinds], rotation=20, ha="right")
        ax.set_yticks(range(0, 101, 25), [f"{value}%" for value in range(0, 101, 25)])
        ax.set_ylim(0, 107)
        ax.set_title(title, loc="left", fontweight="bold")
        _format_axis(ax)
    fig.suptitle("ByteMart reliability under semantic chaos", x=0.06, ha="left", fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=4, frameon=False)
    fig.subplots_adjust(bottom=0.26, top=0.81, wspace=0.12)
    reliability = _save(fig, output_dir, "chaos_reliability_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.1))
    for ax, field, title, divisor in zip(
        axes, ("cumulative_latency_ms", "cumulative_llm_tokens"),
        ("Cumulative end-to-end latency (s)", "Cumulative LLM tokens"), (1000, 1),
        strict=True,
    ):
        for baseline in BaselineName:
            points = sorted(
                (p for p in report.amortized_points if p.baseline == baseline and p.was_executed),
                key=lambda p: p.run_number,
            )
            if points:
                ax.plot([p.run_number for p in points], [getattr(p, field) / divisor for p in points],
                        marker="o", markersize=4, linewidth=2, color=_COLORS[baseline],
                        label=LABELS[baseline])
        ax.axvline(5, linestyle="--", linewidth=1.2, color="#5C6470")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("Run")
        _format_axis(ax)
    fig.suptitle("Ten-run amortized execution cost", x=0.06, ha="left", fontweight="bold")
    fig.text(0.06, 0.89, "Run 5: Permanent UI drift + modal injected", color="#4B5563")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
    fig.subplots_adjust(bottom=0.21, top=0.78, wspace=0.23)
    amortized = _save(fig, output_dir, "amortized_latency_tokens.png")
    return {"chaos_reliability": reliability, "amortized_latency_tokens": amortized}
