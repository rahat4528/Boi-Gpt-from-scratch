"use client";

import React, { useEffect, useState } from "react";
import { Eye, Play, Sparkles } from "lucide-react";
import {
  API_BASE,
  CandidateProb,
  CheckpointInfo,
  InspectResponse,
  StreamDoneEvent,
  StreamTokenEvent,
  TokenChip,
  fetchInspect,
  fetchTokenize,
  readSSEStream,
} from "@/lib/api";

interface PlaygroundTabProps {
  checkpoints: CheckpointInfo[];
}

export default function PlaygroundTab({ checkpoints }: PlaygroundTabProps) {
  const validCkpts = checkpoints.filter((c) => !c.error);
  const [selectedCkpt, setSelectedCkpt] = useState<string>(validCkpts[0]?.name || "");
  const [prompt, setPrompt] = useState<string>("I am hungry ");
  const [temperature, setTemperature] = useState<number>(0.8);
  const [topK, setTopK] = useState<number>(40);
  const [maxTokens, setMaxTokens] = useState<number>(32);

  const [streaming, setStreaming] = useState<boolean>(false);
  const [generatedText, setGeneratedText] = useState<string>("");
  const [streamSummary, setStreamSummary] = useState<string>("");
  const [tokenChips, setTokenChips] = useState<TokenChip[]>([]);
  const [candidates, setCandidates] = useState<CandidateProb[]>([]);
  const [inspection, setInspection] = useState<InspectResponse | null>(null);
  const [layerIdx, setLayerIdx] = useState<number>(0);
  const [headIdx, setHeadIdx] = useState<number>(0);
  const [hoveredCell, setHoveredCell] = useState<string>("");
  const [errorMsg, setErrorMsg] = useState<string>("");

  useEffect(() => {
    if (!selectedCkpt && validCkpts.length > 0) {
      setSelectedCkpt(validCkpts[0].name);
    }
  }, [validCkpts, selectedCkpt]);

  useEffect(() => {
    const timer = setTimeout(() => {
      if (prompt) {
        fetchTokenize(prompt)
          .then((res) => setTokenChips(res.tokens))
          .catch(() => {});
      } else {
        setTokenChips([]);
      }
    }, 150);
    return () => clearTimeout(timer);
  }, [prompt]);

  const handleInspect = async (targetPrompt?: string) => {
    if (!selectedCkpt) return;
    setErrorMsg("");
    try {
      const data = await fetchInspect(
        targetPrompt || prompt,
        selectedCkpt,
        temperature,
        topK
      );
      setInspection(data);
      setCandidates(data.top_candidates);
      if (layerIdx >= data.n_layers) setLayerIdx(0);
      if (headIdx >= data.n_heads) setHeadIdx(0);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Inspection failed");
    }
  };

  useEffect(() => {
    if (!inspection || streaming || !selectedCkpt || !prompt.trim()) return;
    const timer = setTimeout(() => {
      fetchInspect(generatedText || prompt, selectedCkpt, temperature, topK)
        .then((data) => setCandidates(data.top_candidates))
        .catch(() => {});
    }, 150);
    return () => clearTimeout(timer);
    // Recompute top-10 candidate probabilities reactively when sliders change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [temperature, topK]);

  const handleStream = async () => {
    if (!selectedCkpt || !prompt.trim()) return;
    setStreaming(true);
    setErrorMsg("");
    setGeneratedText(prompt);
    setStreamSummary("");

    let latestFull = prompt;
    try {
      const res = await fetch(`${API_BASE}/api/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          checkpoint: selectedCkpt,
          max_tokens: maxTokens,
          temperature,
          top_k: topK,
          seed: 123,
        }),
      });

      await readSSEStream(res, (event, rawData) => {
        if (event === "token") {
          const ev = rawData as StreamTokenEvent;
          latestFull += ev.token_text;
          setGeneratedText(latestFull);
          setCandidates(ev.top_candidates);
          setTokenChips((prev) => [
            ...prev,
            {
              index: prev.length,
              id: ev.token_id,
              text: ev.token_text,
              color: "#38bdf8",
            },
          ]);
        } else if (event === "done") {
          const done = rawData as StreamDoneEvent;
          setStreamSummary(
            `Generated ${done.total_tokens} tokens in ${done.elapsed_ms.toFixed(0)} ms`
          );
        }
      });

      await handleInspect(latestFull);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Streaming failed");
    } finally {
      setStreaming(false);
    }
  };

  const matrix =
    inspection &&
    inspection.attentions[layerIdx] &&
    inspection.attentions[layerIdx][headIdx]
      ? inspection.attentions[layerIdx][headIdx]
      : null;
  const inspectTokens = inspection?.tokens || [];

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left Controls & Output */}
      <div className="space-y-5 lg:col-span-6">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <h2 className="flex items-center gap-2 text-base font-semibold text-cyan-300">
              <Sparkles className="h-4 w-4" />
              Glass-Box Prompt &amp; Sampling
            </h2>
            <div className="flex items-center gap-2">
              <label htmlFor="pg-ckpt" className="text-xs text-slate-400">
                Checkpoint
              </label>
              <select
                id="pg-ckpt"
                value={selectedCkpt}
                onChange={(e) => setSelectedCkpt(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100"
              >
                {validCkpts.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.params ? `${(c.params / 1e6).toFixed(1)}M` : "?"})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <label htmlFor="pg-prompt" className="mb-1.5 block text-xs font-medium text-slate-300">
            Prompt
          </label>
          <textarea
            id="pg-prompt"
            rows={3}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="I am hungry "
            className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 font-mono text-sm text-slate-100 placeholder:text-slate-600"
          />

          <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-3">
            <div>
              <div className="mb-1 flex justify-between text-xs text-slate-300">
                <label htmlFor="pg-temp">Temperature</label>
                <span className="font-mono text-cyan-300">{temperature.toFixed(2)}</span>
              </div>
              <input
                id="pg-temp"
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={temperature}
                aria-valuetext={`${temperature.toFixed(2)}`}
                onChange={(e) => setTemperature(parseFloat(e.target.value))}
                className="w-full"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs text-slate-300">
                <label htmlFor="pg-topk">Top-K</label>
                <span className="font-mono text-cyan-300">{topK}</span>
              </div>
              <input
                id="pg-topk"
                type="range"
                min={1}
                max={80}
                step={1}
                value={topK}
                aria-valuetext={`${topK} tokens`}
                onChange={(e) => setTopK(parseInt(e.target.value, 10))}
                className="w-full"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs text-slate-300">
                <label htmlFor="pg-maxtok">Max Tokens</label>
                <span className="font-mono text-cyan-300">{maxTokens}</span>
              </div>
              <input
                id="pg-maxtok"
                type="range"
                min={8}
                max={128}
                step={4}
                value={maxTokens}
                aria-valuetext={`${maxTokens} new tokens`}
                onChange={(e) => setMaxTokens(parseInt(e.target.value, 10))}
                className="w-full"
              />
            </div>
          </div>

          <div className="mt-4 flex flex-wrap gap-3">
            <button
              type="button"
              disabled={streaming || !selectedCkpt}
              onClick={handleStream}
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              {streaming ? "Streaming..." : "Stream Generation"}
            </button>
            <button
              type="button"
              disabled={streaming || !selectedCkpt}
              onClick={() => handleInspect()}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-sm font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-50"
            >
              <Eye className="h-4 w-4" />
              Inspect Attention
            </button>
          </div>

          {errorMsg && (
            <p className="mt-3 rounded-lg border border-rose-800 bg-rose-950/60 px-3 py-2 text-xs text-rose-200">
              {errorMsg}
            </p>
          )}
        </div>

        {/* Live Output & BPE Token Chips */}
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-200">
              Live Stream Output
            </h3>
            {streamSummary && (
              <span className="font-mono text-xs text-emerald-400">{streamSummary}</span>
            )}
          </div>
          <pre className="min-h-[88px] whitespace-pre-wrap rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-sm text-slate-100">
            {generatedText || "Click 'Stream Generation' to watch live PyTorch token decoding."}
          </pre>

          <div className="mt-4">
            <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
              <span>GPT-2 BPE Token Chips</span>
              <span className="font-mono">{tokenChips.length} tokens</span>
            </div>
            <div className="flex max-h-36 flex-wrap gap-1.5 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950 p-2.5">
              {tokenChips.map((tok, i) => (
                <span
                  key={`${i}-${tok.id}`}
                  title={`Token #${i}: id=${tok.id}`}
                  className="inline-flex items-center gap-1 rounded border border-slate-700/80 bg-slate-900 px-2 py-0.5 font-mono text-xs text-slate-200"
                >
                  <span>{tok.text === "\n" ? "\\n" : tok.text.replace(/ /g, "\u00b7")}</span>
                  <span className="text-[10px] text-cyan-400">#{tok.id}</span>
                </span>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Right Probabilities & Causal Attention Heatmap */}
      <div className="space-y-5 lg:col-span-6">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">
            Live Top-10 Next-Token Probabilities
          </h3>
          {candidates.length === 0 ? (
            <p className="text-xs text-slate-400">
              Run Stream Generation or Inspect Attention to view softmax probabilities.
            </p>
          ) : (
            <div className="space-y-2">
              {candidates.map((cand) => {
                const pct = Math.min(100, cand.prob * 100);
                return (
                  <div key={cand.token_id} className="flex items-center gap-3 text-xs">
                    <span className="w-24 truncate rounded bg-slate-950 px-2 py-0.5 font-mono text-slate-200">
                      {cand.token_text === "\n"
                        ? "\\n"
                        : cand.token_text.replace(/ /g, "\u00b7")}
                    </span>
                    <div className="h-3 flex-1 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <span className="w-14 text-right font-mono text-cyan-300">
                      {pct.toFixed(1)}%
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-sm font-semibold text-slate-200">
              Causal Self-Attention Heatmap (Layer × Head)
            </h3>
            {inspection && (
              <div className="flex items-center gap-2 text-xs">
                <label htmlFor="attn-layer" className="text-slate-400">
                  Layer
                </label>
                <select
                  id="attn-layer"
                  value={layerIdx}
                  onChange={(e) => setLayerIdx(parseInt(e.target.value, 10))}
                  className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-100"
                >
                  {Array.from({ length: inspection.n_layers }, (_, i) => (
                    <option key={i} value={i}>
                      L{i}
                    </option>
                  ))}
                </select>
                <label htmlFor="attn-head" className="text-slate-400">
                  Head
                </label>
                <select
                  id="attn-head"
                  value={headIdx}
                  onChange={(e) => setHeadIdx(parseInt(e.target.value, 10))}
                  className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-100"
                >
                  {Array.from({ length: inspection.n_heads }, (_, i) => (
                    <option key={i} value={i}>
                      H{i}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          {!matrix ? (
            <p className="text-xs text-slate-400">
              Click &quot;Inspect Attention&quot; or &quot;Stream Generation&quot; to inspect lower-triangular causal attention weights.
            </p>
          ) : (
            <div className="space-y-3">
              <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3">
                <div
                  className="grid gap-0.5"
                  style={{
                    gridTemplateColumns: `64px repeat(${inspectTokens.length}, minmax(16px, 1fr))`,
                  }}
                >
                  <div />
                  {inspectTokens.map((t, j) => (
                    <div
                      key={`col-${j}`}
                      className="truncate text-center font-mono text-[10px] text-slate-400"
                      title={t.text}
                    >
                      {t.text.trim() || "·"}
                    </div>
                  ))}
                  {matrix.map((row, i) => (
                    <React.Fragment key={`row-${i}`}>
                      <div
                        className="truncate pr-1 text-right font-mono text-[10px] text-slate-400"
                        title={inspectTokens[i]?.text}
                      >
                        {inspectTokens[i]?.text.trim() || "·"}
                      </div>
                      {row.map((val, j) => {
                        const isMasked = j > i;
                        const alpha = isMasked ? 0 : Math.min(1, Math.max(0.08, val));
                        return (
                          <div
                            key={`cell-${i}-${j}`}
                            onMouseEnter={() =>
                              setHoveredCell(
                                isMasked
                                  ? `Masked future token (${inspectTokens[i]?.text} ↛ ${inspectTokens[j]?.text})`
                                  : `Q[${inspectTokens[i]?.text}] → K[${inspectTokens[j]?.text}]: ${(val * 100).toFixed(1)}%`
                              )
                            }
                            style={{
                              backgroundColor: isMasked
                                ? "rgba(15, 23, 42, 0.35)"
                                : `rgba(34, 211, 238, ${alpha})`,
                            }}
                            className="h-4 rounded-[2px] border border-slate-900/40"
                          />
                        );
                      })}
                    </React.Fragment>
                  ))}
                </div>
              </div>
              <p className="min-h-[18px] font-mono text-xs text-cyan-300">
                {hoveredCell || "Hover over any cell to inspect exact causal attention weight."}
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
