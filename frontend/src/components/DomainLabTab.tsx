"use client";

import React, { useState } from "react";
import { Upload, Zap } from "lucide-react";
import {
  API_BASE,
  CheckpointInfo,
  MicroTrainStep,
  readSSEStream,
} from "@/lib/api";

interface DomainLabTabProps {
  checkpoints: CheckpointInfo[];
  onCheckpointCreated: () => void;
}

export default function DomainLabTab({
  checkpoints,
  onCheckpointCreated,
}: DomainLabTabProps) {
  const validCkpts = checkpoints.filter((c) => !c.error);
  const [file, setFile] = useState<File | null>(null);
  const [text, setText] = useState<string>(
    "Boi-GPT is a pure PyTorch language model built without Hugging Face transformers. " +
      "Every LayerNorm, causal MultiHeadAttention head, and GELU feed-forward network runs directly on local tensors."
  );
  const [baseCkpt, setBaseCkpt] = useState<string>("");
  const [ckptName, setCkptName] = useState<string>("domain_custom.pth");
  const [steps, setSteps] = useState<number>(15);
  const [lr, setLr] = useState<number>(0.0005);
  const [running, setRunning] = useState<boolean>(false);
  const [logs, setLogs] = useState<MicroTrainStep[]>([]);
  const [doneMsg, setDoneMsg] = useState<string>("");
  const [errorMsg, setErrorMsg] = useState<string>("");

  const handleTrain = async () => {
    setRunning(true);
    setErrorMsg("");
    setDoneMsg("");
    setLogs([]);

    const form = new FormData();
    if (file) {
      form.append("file", file);
    } else {
      form.append("text", text);
    }
    form.append("base_checkpoint", baseCkpt);
    form.append("checkpoint_name", ckptName);
    form.append("steps", String(steps));
    form.append("lr", String(lr));

    try {
      const res = await fetch(`${API_BASE}/api/micro-train`, {
        method: "POST",
        body: form,
      });
      await readSSEStream(res, (event, rawData) => {
        if (event === "step") {
          const item = rawData as MicroTrainStep;
          setLogs((prev) => [...prev, item]);
        } else if (event === "done") {
          const d = rawData as { checkpoint: string; final_loss: number };
          setDoneMsg(
            `Saved checkpoints/${d.checkpoint} (final loss: ${d.final_loss.toFixed(4)}). Now selectable in Playground & Comparator.`
          );
          onCheckpointCreated();
        }
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Micro-training failed");
    } finally {
      setRunning(false);
    }
  };

  const maxLoss = Math.max(1, ...logs.map((l) => l.loss));
  const minLoss = Math.min(...logs.map((l) => l.loss), 0);
  const points = logs
    .map((l, idx) => {
      const x = logs.length > 1 ? (idx / (logs.length - 1)) * 300 : 150;
      const normY = (l.loss - minLoss) / Math.max(0.01, maxLoss - minLoss);
      const y = 90 - normY * 75;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-6">
        <h2 className="mb-4 flex items-center gap-2 text-base font-semibold text-cyan-300">
          <Zap className="h-4 w-4" />
          Offline Domain Micro-Training Lab
        </h2>

        <div className="space-y-4">
          <div>
            <label htmlFor="dom-file" className="mb-1.5 flex items-center gap-2 text-xs text-slate-300">
              <Upload className="h-3.5 w-3.5" />
              Upload .txt Notes or Book Excerpt (optional)
            </label>
            <input
              id="dom-file"
              type="file"
              accept=".txt,text/plain"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="block w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-xs text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-slate-800 file:px-3 file:py-1 file:text-cyan-300"
            />
          </div>

          <div>
            <label htmlFor="dom-text" className="mb-1.5 block text-xs text-slate-300">
              Or Paste Offline Domain Text
            </label>
            <textarea
              id="dom-text"
              rows={4}
              value={text}
              onChange={(e) => setText(e.target.value)}
              disabled={Boolean(file)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 font-mono text-xs text-slate-100 disabled:opacity-50"
            />
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label htmlFor="dom-base" className="mb-1 block text-xs text-slate-400">
                Base Checkpoint
              </label>
              <select
                id="dom-base"
                value={baseCkpt}
                onChange={(e) => setBaseCkpt(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
              >
                <option value="">Fresh fast GPTModel (16.1M)</option>
                {validCkpts.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="dom-out" className="mb-1 block text-xs text-slate-400">
                Output Checkpoint Name
              </label>
              <input
                id="dom-out"
                type="text"
                value={ckptName}
                onChange={(e) => setCkptName(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <div className="mb-1 flex justify-between text-xs text-slate-300">
                <label htmlFor="dom-steps">Steps</label>
                <span className="font-mono text-cyan-300">{steps}</span>
              </div>
              <input
                id="dom-steps"
                type="range"
                min={5}
                max={60}
                step={5}
                value={steps}
                onChange={(e) => setSteps(parseInt(e.target.value, 10))}
                className="w-full"
              />
            </div>
            <div>
              <div className="mb-1 flex justify-between text-xs text-slate-300">
                <label htmlFor="dom-lr">Learning Rate</label>
                <span className="font-mono text-cyan-300">{lr.toExponential(1)}</span>
              </div>
              <input
                id="dom-lr"
                type="range"
                min={0.0001}
                max={0.002}
                step={0.0001}
                value={lr}
                onChange={(e) => setLr(parseFloat(e.target.value))}
                className="w-full"
              />
            </div>
          </div>

          <button
            type="button"
            disabled={running}
            onClick={handleTrain}
            className="rounded-lg bg-emerald-500 px-5 py-2 text-sm font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
          >
            {running ? "Training Live..." : "Start Offline Micro-Training"}
          </button>

          {doneMsg && (
            <p className="rounded-lg border border-emerald-800 bg-emerald-950/60 px-3 py-2 text-xs text-emerald-200">
              {doneMsg}
            </p>
          )}
          {errorMsg && (
            <p className="rounded-lg border border-rose-800 bg-rose-950/60 px-3 py-2 text-xs text-rose-200">
              {errorMsg}
            </p>
          )}
        </div>
      </div>

      <div className="space-y-5 rounded-xl border border-slate-800 bg-slate-900/70 p-5 lg:col-span-6">
        <h3 className="text-sm font-semibold text-slate-200">
          Live Optimization Curve &amp; Step Telemetry
        </h3>
        <div className="rounded-lg border border-slate-800 bg-slate-950 p-3">
          {logs.length > 0 ? (
            <svg viewBox="0 0 300 100" className="h-32 w-full">
              <polyline
                fill="none"
                stroke="#34d399"
                strokeWidth="2.5"
                points={points}
              />
            </svg>
          ) : (
            <div className="flex h-32 items-center justify-center text-xs text-slate-500">
              Loss curve will stream live during micro-training.
            </div>
          )}
        </div>

        <div className="max-h-56 space-y-1.5 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-xs">
          {logs.length === 0 ? (
            <span className="text-slate-500">Waiting for training steps...</span>
          ) : (
            logs.map((entry) => (
              <div key={entry.step} className="border-b border-slate-900 pb-1">
                <span className="text-cyan-400">
                  Step {entry.step}/{entry.total_steps}
                </span>{" "}
                <span className="text-emerald-400">loss={entry.loss.toFixed(4)}</span>
                {entry.sample && (
                  <div className="mt-0.5 text-slate-400">Sample: {entry.sample}</div>
                )}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
