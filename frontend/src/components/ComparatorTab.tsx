"use client";

import React, { useEffect, useState } from "react";
import { GitCompare } from "lucide-react";
import { CheckpointInfo, CompareResponse, fetchCompare } from "@/lib/api";

interface ComparatorTabProps {
  checkpoints: CheckpointInfo[];
}

export default function ComparatorTab({ checkpoints }: ComparatorTabProps) {
  const validCkpts = checkpoints.filter((c) => !c.error);
  const [ckptA, setCkptA] = useState<string>(validCkpts[0]?.name || "");
  const [ckptB, setCkptB] = useState<string>(
    validCkpts[1]?.name || validCkpts[0]?.name || ""
  );
  const [prompt, setPrompt] = useState<string>("I am hungry ");
  const [temperature, setTemperature] = useState<number>(0.7);
  const [topK, setTopK] = useState<number>(40);
  const [maxTokens, setMaxTokens] = useState<number>(40);
  const [loading, setLoading] = useState<boolean>(false);
  const [result, setResult] = useState<CompareResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string>("");

  useEffect(() => {
    if (!ckptA && validCkpts.length > 0) setCkptA(validCkpts[0].name);
    if (!ckptB && validCkpts.length > 0) {
      setCkptB(validCkpts[1]?.name || validCkpts[0].name);
    }
  }, [validCkpts, ckptA, ckptB]);

  const handleCompare = async () => {
    if (!ckptA || !ckptB || !prompt.trim()) return;
    setLoading(true);
    setErrorMsg("");
    try {
      const data = await fetchCompare({
        prompt,
        checkpoint_a: ckptA,
        checkpoint_b: ckptB,
        max_tokens: maxTokens,
        temperature,
        top_k: topK,
        seed: 123,
      });
      setResult(data);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Comparison failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <h2 className="mb-4 flex items-center gap-2 text-base font-semibold text-cyan-300">
          <GitCompare className="h-4 w-4" />
          Side-by-Side Checkpoint &amp; Epoch Comparator
        </h2>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div>
            <label htmlFor="cmp-a" className="mb-1 block text-xs text-slate-400">
              Checkpoint A
            </label>
            <select
              id="cmp-a"
              value={ckptA}
              onChange={(e) => setCkptA(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            >
              {validCkpts.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="cmp-b" className="mb-1 block text-xs text-slate-400">
              Checkpoint B
            </label>
            <select
              id="cmp-b"
              value={ckptB}
              onChange={(e) => setCkptB(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            >
              {validCkpts.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-4">
          <label htmlFor="cmp-prompt" className="mb-1 block text-xs text-slate-400">
            Shared Prompt
          </label>
          <input
            id="cmp-prompt"
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-sm text-slate-100"
          />
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div>
            <div className="mb-1 flex justify-between text-xs text-slate-300">
              <label htmlFor="cmp-temp">Temperature</label>
              <span className="font-mono text-cyan-300">{temperature.toFixed(2)}</span>
            </div>
            <input
              id="cmp-temp"
              type="range"
              min={0}
              max={1.5}
              step={0.05}
              value={temperature}
              onChange={(e) => setTemperature(parseFloat(e.target.value))}
              className="w-full"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between text-xs text-slate-300">
              <label htmlFor="cmp-topk">Top-K</label>
              <span className="font-mono text-cyan-300">{topK}</span>
            </div>
            <input
              id="cmp-topk"
              type="range"
              min={1}
              max={80}
              step={1}
              value={topK}
              onChange={(e) => setTopK(parseInt(e.target.value, 10))}
              className="w-full"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between text-xs text-slate-300">
              <label htmlFor="cmp-maxtok">Max Tokens</label>
              <span className="font-mono text-cyan-300">{maxTokens}</span>
            </div>
            <input
              id="cmp-maxtok"
              type="range"
              min={16}
              max={128}
              step={8}
              value={maxTokens}
              onChange={(e) => setMaxTokens(parseInt(e.target.value, 10))}
              className="w-full"
            />
          </div>
        </div>

        <button
          type="button"
          disabled={loading || !ckptA || !ckptB}
          onClick={handleCompare}
          className="mt-4 rounded-lg bg-cyan-500 px-5 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
        >
          {loading ? "Comparing..." : "Run Comparison"}
        </button>

        {errorMsg && (
          <p className="mt-3 rounded-lg border border-rose-800 bg-rose-950/60 px-3 py-2 text-xs text-rose-200">
            {errorMsg}
          </p>
        )}
      </div>

      {result && (
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          {[
            { label: "Model A", data: result.a },
            { label: "Model B", data: result.b },
          ].map(({ label, data }) => (
            <div
              key={label}
              className="rounded-xl border border-slate-800 bg-slate-900/70 p-5"
            >
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-cyan-300">
                  {label}: {data.checkpoint}
                </h3>
                <span className="font-mono text-xs text-slate-400">
                  {(data.params / 1e6).toFixed(2)}M params | {data.latency_ms} ms
                </span>
              </div>
              <div className="mb-3 grid grid-cols-3 gap-2 text-xs">
                <div className="rounded border border-slate-800 bg-slate-950 p-2">
                  <div className="text-slate-500">Epoch</div>
                  <div className="font-mono text-slate-200">{data.epoch ?? "—"}</div>
                </div>
                <div className="rounded border border-slate-800 bg-slate-950 p-2">
                  <div className="text-slate-500">Ckpt Loss</div>
                  <div className="font-mono text-slate-200">
                    {data.saved_val_loss != null ? data.saved_val_loss.toFixed(3) : "—"}
                  </div>
                </div>
                <div className="rounded border border-slate-800 bg-slate-950 p-2">
                  <div className="text-slate-500">Val Slice PPL</div>
                  <div className="font-mono text-emerald-400">
                    {data.val_slice_ppl != null ? data.val_slice_ppl.toFixed(2) : "—"}
                  </div>
                </div>
              </div>
              <pre className="whitespace-pre-wrap rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs text-slate-100">
                {data.output}
              </pre>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
