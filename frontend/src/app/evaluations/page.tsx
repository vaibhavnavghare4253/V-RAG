"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { authService, evaluationService, EvaluationRunItem } from "@/lib/api";
import { BarChart2, Loader2, Play, RefreshCw } from "lucide-react";

const BASELINES: Array<{
  id: "baseline_a" | "baseline_b" | "baseline_c" | "proposed";
  label: string;
}> = [
  { id: "baseline_a", label: "Baseline A: Text-Only" },
  { id: "baseline_b", label: "Baseline B: Fixed Multimodal" },
  { id: "baseline_c", label: "Baseline C: Adaptive RAG" },
  { id: "proposed", label: "Proposed: Adaptive + Uncertainty" },
];

export default function EvaluationsPage() {
  const router = useRouter();
  const [runs, setRuns] = useState<EvaluationRunItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [runningAll, setRunningAll] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadRuns = async () => {
    try {
      setLoading(true);
      const data = await evaluationService.list();
      setRuns(data);
    } catch {
      setError("Failed to load evaluation runs.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!authService.isAuthenticated()) {
      router.push("/login");
      return;
    }
    loadRuns();
  }, [router]);

  const handleRun4Way = async () => {
    setRunningAll(true);
    setError(null);
    try {
      for (const b of BASELINES) {
        await evaluationService.run({
          baseline_name: b.id,
          dataset_name: "mixed_multimodal_eval",
          sample_size: 6,
        });
      }
      await loadRuns();
    } catch {
      setError("Benchmark execution failed.");
    } finally {
      setRunningAll(false);
    }
  };

  const fmt = (val: unknown) => (typeof val === "number" ? val.toFixed(3) : "-");

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      <div className="flex flex-col gap-4 border-b border-gray-800 pb-6 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="flex items-center space-x-2 text-2xl font-bold text-white">
            <BarChart2 className="h-6 w-6 text-blue-400" />
            <span>Research Evaluation Dashboard</span>
          </h1>
          <p className="mt-1 text-sm text-gray-400">
            Compare Baseline A, Baseline B, Baseline C, and Proposed AdaptiveDocAI across accuracy, calibration, and abstention
          </p>
        </div>
        <div className="flex items-center space-x-3">
          <button
            onClick={loadRuns}
            className="flex items-center space-x-1.5 rounded-lg border border-gray-800 bg-surface px-3 py-2 text-xs text-gray-300 hover:bg-surfaceLight"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>Refresh</span>
          </button>
          <button
            onClick={handleRun4Way}
            disabled={runningAll}
            className="flex items-center space-x-2 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500 disabled:opacity-50"
          >
            {runningAll ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            <span>{runningAll ? "Running 4-Way Suite..." : "Run 4-Way Comparison"}</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="mt-4 rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-400">
          {error}
        </div>
      )}

      <div className="mt-8 overflow-x-auto rounded-xl border border-gray-800 bg-surface/60">
        {loading ? (
          <div className="flex items-center justify-center space-x-2 py-16 text-sm text-gray-400">
            <Loader2 className="h-5 w-5 animate-spin" />
            <span>Loading benchmark runs...</span>
          </div>
        ) : runs.length === 0 ? (
          <div className="py-16 text-center text-sm text-gray-500">
            No evaluation runs recorded yet. Click &ldquo;Run 4-Way Comparison&rdquo; to execute the benchmark suite.
          </div>
        ) : (
          <table className="w-full text-left text-xs">
            <thead className="bg-surfaceLight/50 uppercase text-gray-400">
              <tr>
                <th className="px-4 py-3">System</th>
                <th className="px-4 py-3">Dataset</th>
                <th className="px-4 py-3">EM</th>
                <th className="px-4 py-3">Token F1</th>
                <th className="px-4 py-3">Recall@3</th>
                <th className="px-4 py-3">MRR</th>
                <th className="px-4 py-3">ECE</th>
                <th className="px-4 py-3">Brier</th>
                <th className="px-4 py-3">Abs-P</th>
                <th className="px-4 py-3">Abs-R</th>
                <th className="px-4 py-3">Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800 text-gray-300">
              {runs.map((r) => (
                <tr key={r.id} className="hover:bg-surfaceLight/30">
                  <td className="px-4 py-3 font-semibold text-white">{r.baseline_name}</td>
                  <td className="px-4 py-3 text-gray-400">{r.dataset_name}</td>
                  <td className="px-4 py-3">{fmt(r.metrics?.exact_match)}</td>
                  <td className="px-4 py-3">{fmt(r.metrics?.mean_token_f1)}</td>
                  <td className="px-4 py-3">{fmt(r.metrics?.page_recall_at_3)}</td>
                  <td className="px-4 py-3">{fmt(r.metrics?.mrr)}</td>
                  <td className="px-4 py-3">{fmt(r.metrics?.ece)}</td>
                  <td className="px-4 py-3">{fmt(r.metrics?.brier_score)}</td>
                  <td className="px-4 py-3 text-emerald-400">{fmt(r.metrics?.abstention_precision)}</td>
                  <td className="px-4 py-3 text-emerald-400">{fmt(r.metrics?.abstention_recall)}</td>
                  <td className="px-4 py-3 text-gray-400">
                    {typeof r.metrics?.mean_latency_ms === "number" ? `${r.metrics.mean_latency_ms} ms` : "-"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

