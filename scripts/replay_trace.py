"""CLI runner comparing scheduling policies on data/trace.csv."""

from __future__ import annotations

import json
from pathlib import Path

from app.simulator import DEFAULT_TRACE_PATH, replay_trace


def format_summary(results: dict[str, dict]) -> str:
    lines = [
        "# Trace Replay Policy Comparison",
        "",
        "| Policy | Total Cost ($) | Overhead (%) | Nodes | Requeues | Overall p50 (m) | Overall p95 (m) | Overall p99 (m) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in results.items():
        w = r["overall_wait"]
        lines.append(
            f"| `{name}` | ${r['total_cost']:.2f} | {r['overhead_pct']:.1f}% | "
            f"{r['nodes_launched']} | {r['total_requeues']} | "
            f"{w['p50_min']:.1f} | {w['p95_min']:.1f} | {w['p99_min']:.1f} |"
        )
    lines.append("")
    for name, r in results.items():
        lines.append(f"## Wait-Time Percentiles & Spend by Team (`{name}`)")
        lines.append("")
        lines.append("| Team | Jobs | p50 (m) | p95 (m) | p99 (m) | GPU-Hours | Total Cost ($) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for team, wt in r["wait_by_team"].items():
            ct = r["cost_by_team"][team]
            lines.append(
                f"| {team} | {wt['jobs']} | {wt['p50_min']:.1f} | {wt['p95_min']:.1f} | "
                f"{wt['p99_min']:.1f} | {ct['gpu_hours']:.1f} | ${ct['total_cost']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    results = {
        "on_demand_best_fit": replay_trace(DEFAULT_TRACE_PATH, policy="on_demand_best_fit"),
        "hybrid_spot_fallback": replay_trace(DEFAULT_TRACE_PATH, policy="hybrid_spot_fallback"),
    }
    out_path = Path("replay_results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(format_summary(results))
    print(f"Saved detailed JSON results to {out_path}")


if __name__ == "__main__":
    main()
