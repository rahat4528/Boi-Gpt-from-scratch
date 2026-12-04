"use client";

import React, { useCallback, useEffect, useState } from "react";
import { Activity, Cpu, GitCompare, Sparkles, Zap } from "lucide-react";
import { StatusResponse, fetchStatus } from "@/lib/api";
import ArchitectureLabTab from "./ArchitectureLabTab";
import ComparatorTab from "./ComparatorTab";
import DomainLabTab from "./DomainLabTab";
import PlaygroundTab from "./PlaygroundTab";

type TabId = "playground" | "compare" | "domain" | "arch";

const TABS: Array<{ id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "playground", label: "Glass-Box Playground", icon: Sparkles },
  { id: "compare", label: "Epoch Comparator", icon: GitCompare },
  { id: "domain", label: "Offline Domain Lab", icon: Zap },
  { id: "arch", label: "Architecture Lab", icon: Cpu },
];

export default function StudioShell() {
  const [activeTab, setActiveTab] = useState<TabId>("playground");
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [apiError, setApiError] = useState<string>("");

  const loadStatus = useCallback(() => {
    fetchStatus()
      .then((res) => {
        setStatus(res);
        setApiError("");
      })
      .catch(() => {
        setApiError(
          "Backend API not reachable at http://localhost:8000. Run .\\start_demo.ps1 or uvicorn backend.main:app."
        );
      });
  }, []);

  useEffect(() => {
    loadStatus();
  }, [loadStatus]);

  return (
    <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="mb-6 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-5">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-50">
            Boi-GPT <span className="text-cyan-400">Studio</span>
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Pure-PyTorch GPT-2 Glass-Box Interpretability, Live SSE Streaming &amp; Offline Domain Adaptation
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-slate-200">
            <Activity className="h-3.5 w-3.5 text-emerald-400" />
            {status ? `Device: ${status.device.toUpperCase()}` : "Connecting..."}
          </span>
          {status && (
            <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 text-cyan-300">
              {status.checkpoints.length} checkpoint(s)
            </span>
          )}
        </div>
      </header>

      {apiError && (
        <div className="mb-5 rounded-xl border border-amber-800 bg-amber-950/50 px-4 py-3 text-sm text-amber-200">
          {apiError}
        </div>
      )}

      {/* Single-row accessible Tablist with non-color underline indicator */}
      <div
        role="tablist"
        aria-label="Boi-GPT Studio workspaces"
        className="mb-6 flex flex-nowrap gap-1 overflow-x-auto border-b border-slate-800"
      >
        {TABS.map(({ id, label, icon: Icon }) => {
          const selected = activeTab === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              id={`tab-${id}`}
              aria-selected={selected}
              onClick={() => setActiveTab(id)}
              className={`inline-flex flex-none items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
                selected
                  ? "border-cyan-400 text-cyan-300"
                  : "border-transparent text-slate-400 hover:text-slate-200"
              }`}
            >
              <Icon className="h-4 w-4" />
              {label}
            </button>
          );
        })}
      </div>

      {/* Tab Panels */}
      <div
        role="tabpanel"
        aria-labelledby="tab-playground"
        hidden={activeTab !== "playground"}
      >
        {activeTab === "playground" && (
          <PlaygroundTab checkpoints={status?.checkpoints || []} />
        )}
      </div>

      <div
        role="tabpanel"
        aria-labelledby="tab-compare"
        hidden={activeTab !== "compare"}
      >
        {activeTab === "compare" && (
          <ComparatorTab checkpoints={status?.checkpoints || []} />
        )}
      </div>

      <div
        role="tabpanel"
        aria-labelledby="tab-domain"
        hidden={activeTab !== "domain"}
      >
        {activeTab === "domain" && (
          <DomainLabTab
            checkpoints={status?.checkpoints || []}
            onCheckpointCreated={loadStatus}
          />
        )}
      </div>

      <div
        role="tabpanel"
        aria-labelledby="tab-arch"
        hidden={activeTab !== "arch"}
      >
        {activeTab === "arch" && <ArchitectureLabTab />}
      </div>
    </div>
  );
}
