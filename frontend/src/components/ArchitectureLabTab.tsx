"use client";

import React, { useEffect, useState } from "react";
import { Cpu } from "lucide-react";
import { BenchmarksResponse, fetchBenchmarks } from "@/lib/api";

export default function ArchitectureLabTab() {
  const [data, setData] = useState<BenchmarksResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string>("");

  useEffect(() => {
    fetchBenchmarks()
      .then(setData)
      .catch((err) =>
        setErrorMsg(err instanceof Error ? err.message : "Failed to load benchmarks")
      );
  }, []);

  if (errorMsg) {
    return (
      <div className="rounded-xl border border-rose-800 bg-rose-950/50 p-5 text-sm text-rose-200">
        {errorMsg}
      </div>
    );
  }

  if (!data) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-6 text-sm text-slate-400">
        Measuring Classic GPT-2 vs Modern Transformer (RMSNorm + RoPE + SwiGLU)...
      </div>
    );
  }

  const { classic, modern } = data.architectures;
  const hist = data.history;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {[classic, modern].map((arch) => (
          <div
            key={arch.name}
            className="rounded-xl border border-slate-800 bg-slate-900/70 p-5"
          >
            <div className="mb-3 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-base font-semibold text-cyan-300">
                <Cpu className="h-4 w-4" />
                {arch.name}
              </h3>
              <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-emerald-300">
                {arch.latency_ms_32tok} ms / 32 tok
              </span>
            </div>
            <dl className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded border border-slate-800 bg-slate-950 p-2.5">
                <dt className="text-slate-500">Normalization</dt>
                <dd className="mt-0.5 font-medium text-slate-200">{arch.norm}</dd>
              </div>
              <div className="rounded border border-slate-800 bg-slate-950 p-2.5">
                <dt className="text-slate-500">Positional Encoding</dt>
                <dd className="mt-0.5 font-medium text-slate-200">{arch.position}</dd>
              </div>
              <div className="rounded border border-slate-800 bg-slate-950 p-2.5">
                <dt className="text-slate-500">MLP / FFN</dt>
                <dd className="mt-0.5 font-medium text-slate-200">{arch.ffn}</dd>
              </div>
              <div className="rounded border border-slate-800 bg-slate-950 p-2.5">
                <dt className="text-slate-500">Fast Config Params</dt>
                <dd className="mt-0.5 font-mono text-cyan-300">
                  {arch.params.toLocaleString()}
                </dd>
              </div>
            </dl>
          </div>
        ))}
      </div>

      {data.trained_metrics && data.trained_metrics.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Saved Training Runs (`checkpoints/*_metrics.json`)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4">Arch</th>
                  <th className="py-2 pr-4">Params</th>
                  <th className="py-2 pr-4">Best Epoch</th>
                  <th className="py-2 pr-4">Best Val Loss</th>
                  <th className="py-2 pr-4">Tokens Seen</th>
                  <th className="py-2">Elapsed</th>
                </tr>
              </thead>
              <tbody>
                {data.trained_metrics.map((m) => (
                  <tr key={m.arch} className="border-b border-slate-900 font-mono">
                    <td className="py-2 pr-4 text-cyan-300">{m.arch}</td>
                    <td className="py-2 pr-4 text-slate-300">{m.params.toLocaleString()}</td>
                    <td className="py-2 pr-4 text-slate-300">{m.best_epoch}</td>
                    <td className="py-2 pr-4 text-emerald-400">{m.best_val_loss.toFixed(4)}</td>
                    <td className="py-2 pr-4 text-slate-300">{m.tokens_seen.toLocaleString()}</td>
                    <td className="py-2 text-slate-300">{m.elapsed_seconds.toFixed(1)}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {data.evaluation?.perplexity && data.evaluation.perplexity.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Measured Validation Perplexity (`reports/results.json`)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">Params</th>
                  <th className="py-2 pr-4">Context</th>
                  <th className="py-2 pr-4">Val Loss</th>
                  <th className="py-2">Perplexity</th>
                </tr>
              </thead>
              <tbody>
                {data.evaluation.perplexity.map((row) => (
                  <tr key={row.model} className="border-b border-slate-900 font-mono">
                    <td className="py-2 pr-4 text-cyan-300">{row.model}</td>
                    <td className="py-2 pr-4 text-slate-300">
                      {row.parameters.toLocaleString()}
                    </td>
                    <td className="py-2 pr-4 text-slate-300">{row.context_length}</td>
                    <td className="py-2 pr-4 text-slate-200">{row.val_loss.toFixed(4)}</td>
                    <td className="py-2 text-emerald-400">{row.perplexity.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {hist && hist.steps.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h3 className="mb-2 text-sm font-semibold text-slate-200">
            Logged Training History (`checkpoints/history.json`)
          </h3>
          <div className="grid grid-cols-1 gap-2 font-mono text-xs sm:grid-cols-3">
            <div className="rounded border border-slate-800 bg-slate-950 p-3">
              <span className="text-slate-500">Steps logged: </span>
              <span className="text-slate-100">{hist.steps.length}</span>
            </div>
            <div className="rounded border border-slate-800 bg-slate-950 p-3">
              <span className="text-slate-500">Latest train loss: </span>
              <span className="text-cyan-300">
                {hist.train_losses[hist.train_losses.length - 1]?.toFixed(3)}
              </span>
            </div>
            <div className="rounded border border-slate-800 bg-slate-950 p-3">
              <span className="text-slate-500">Latest val loss: </span>
              <span className="text-emerald-300">
                {hist.val_losses[hist.val_losses.length - 1]?.toFixed(3)}
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
