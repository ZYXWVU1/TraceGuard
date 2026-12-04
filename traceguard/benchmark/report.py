from pathlib import Path
from tempfile import NamedTemporaryFile

from traceguard.schemas.benchmark import BaselineName, BenchmarkReport


def format_summary(report: BenchmarkReport) -> str:
    from .charts import CHAOS_LABELS, LABELS

    executed_count = sum(point.was_executed for point in report.amortized_points)
    skipped_count = len(report.amortized_points) - executed_count
    lines = [
        "# ByteMart benchmark",
        "",
        f"Profile **{report.metadata.get('profile', 'custom')}**, VLM **{report.vlm_backend}**, "
        f"{len(report.chaos_trials)} reliability trials, {executed_count} amortized executions, "
        f"and {skipped_count} skipped runs.",
        "",
        "Backend cart state determines each verdict. Latency includes page setup, navigation, "
        "execution and teardown. Mock token counts are scripted.",
        "",
        "## Reliability across all conditions",
        "",
        "| Baseline | Trials | True success | Silent failure | Safe halt | p50 ms | p95 ms | "
        "Mean tokens | Estimated cost (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.aggregates_by_baseline:
        lines.append(
            f"| {LABELS[row.baseline]} | {row.total_trials} | {row.true_success_rate:.1%} | "
            f"{row.silent_failure_rate:.1%} | {row.safe_halt_rate:.1%} | {row.p50_latency_ms:.0f} | "
            f"{row.p95_latency_ms:.0f} | {row.mean_llm_tokens:,.0f} | "
            f"${row.estimated_cost_usd:.6f} |"
        )
    lines.extend([
        "", "## Reliability by condition", "",
        "| Condition | Baseline | True success | Silent failure | Safe halt | Estimated cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for row in report.aggregates_by_chaos:
        lines.append(
            f"| {CHAOS_LABELS[row.chaos_type]} | {LABELS[row.baseline]} | {row.true_success_rate:.1%} | "
            f"{row.silent_failure_rate:.1%} | {row.safe_halt_rate:.1%} | ${row.estimated_cost_usd:.6f} |"
        )

    lines.extend([
        "", "## Ten-run amortized cost", "",
        "| Baseline | True successes | Skipped runs | Run 5 tokens | Total tokens | Total latency (s) | "
        "Estimated cost (USD) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for baseline in BaselineName:
        points = [point for point in report.amortized_points if point.baseline == baseline]
        if points:
            executed = [point for point in points if point.was_executed]
            last = max(points, key=lambda point: point.run_number)
            run5 = next((point.llm_tokens for point in executed if point.run_number == 5), None)
            run5_tokens = f"{run5:,}" if run5 is not None else "—"
            cost = sum(point.estimated_cost_usd for point in executed
                       if point.estimated_cost_usd is not None)
            lines.append(
                f"| {LABELS[baseline]} | {sum(p.true_success for p in executed)}/{len(executed)} | "
                f"{len(points) - len(executed)} | {run5_tokens} | {last.cumulative_llm_tokens:,} | "
                f"{last.cumulative_latency_ms / 1000:.2f} | ${cost:.6f} |"
            )
    return "\n".join(lines) + "\n"


def write_report_json(report: BenchmarkReport, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_dir, delete=False) as temp:
        pending = Path(temp.name)
    try:
        pending.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        pending.replace(output_dir / "benchmark_report.json")
    finally:
        pending.unlink(missing_ok=True)


def write_report(report: BenchmarkReport, output_dir: Path) -> None:
    from .charts import generate_charts

    report.chart_paths = generate_charts(report, output_dir)
    (output_dir / "BENCHMARK_SUMMARY.md").write_text(format_summary(report), encoding="utf-8")
    write_report_json(report, output_dir)
