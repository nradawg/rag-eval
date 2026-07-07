"""Plain-text table rendering for evaluation reports."""

from __future__ import annotations

from .pipeline import METRIC_NAMES, EvalReport


def _table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep = "  ".join("-" * widths[i] for i in range(len(headers)))
    body = "\n".join("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)) for row in rows)
    return f"{line}\n{sep}\n{body}"


def render(report: EvalReport) -> str:
    parts = [f"=== RAG evaluation (mean over {len(report.rows)} questions) ==="]
    rows = [
        [
            metric,
            f"{report.means[metric]:.3f}",
            f"{report.thresholds.get(metric):.2f}",
            "PASS" if report.passed[metric] else "FAIL",
        ]
        for metric in METRIC_NAMES
    ]
    parts.append(_table(["metric", "mean_score", "threshold", "status"], rows))

    verdict = "PASS" if report.overall_pass else "FAIL"
    failed = [m for m in METRIC_NAMES if not report.passed[m]]
    summary = f"\n[{verdict}] "
    if report.overall_pass:
        summary += "All metrics met their thresholds."
    else:
        summary += f"Below threshold: {', '.join(failed)}."
    parts.append(summary)
    return "\n".join(parts)
