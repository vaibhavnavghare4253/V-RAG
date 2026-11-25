"""4-Way Comparative Experiment Runner & LaTeX Table Generator.

Compares:
  - Baseline A (Standard Text-Only RAG)
  - Baseline B (Fixed Multimodal RAG)
  - Baseline C (Existing Adaptive RAG)
  - Proposed   (Adaptive Multimodal RAG with Uncertainty Awareness)

Saves JSON results to experiments/4way_comparison.json.
"""

import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from app.evaluation.runner import run_comparative_evaluation


async def main() -> None:
    systems = ["baseline_a", "baseline_b", "baseline_c", "proposed"]
    results: List[Dict[str, Any]] = []
    for sys_name in systems:
        res = await run_comparative_evaluation(
            baseline_name=sys_name,
            dataset_name="mixed_multimodal_eval",
            sample_size=6,
        )
        results.append(res)

    out_dir = ROOT_DIR / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "4way_comparison.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== 4-Way Comparative Benchmark Results ===")
    header = f"{'System':<14} | {'EM':>6} | {'F1':>6} | {'R@3':>6} | {'MRR':>6} | {'ECE':>6} | {'Brier':>6} | {'Abs-P':>6} | {'Abs-R':>6} | {'ms':>6}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['baseline_name']:<14} | "
            f"{r['exact_match']:>6.3f} | "
            f"{r['mean_token_f1']:>6.3f} | "
            f"{r['page_recall_at_3']:>6.3f} | "
            f"{r['mrr']:>6.3f} | "
            f"{r['ece']:>6.3f} | "
            f"{r['brier_score']:>6.3f} | "
            f"{r['abstention_precision']:>6.3f} | "
            f"{r['abstention_recall']:>6.3f} | "
            f"{r['mean_latency_ms']:>6.1f}"
        )


if __name__ == "__main__":
    asyncio.run(main())

