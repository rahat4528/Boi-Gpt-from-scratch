export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface CheckpointInfo {
  name: string;
  config?: {
    vocab_size: number;
    context_length: number;
    emb_dim: number;
    n_heads: number;
    n_layers: number;
    drop_rate: number;
    qkv_bias: boolean;
  };
  epoch?: number | null;
  step?: number | null;
  val_loss?: number | null;
  params?: number;
  error?: string;
}

export interface StatusResponse {
  device: string;
  cuda_available: boolean;
  pytorch_version: string;
  active_checkpoint?: string | null;
  offline?: boolean;
  checkpoints: CheckpointInfo[];
  corpus_available: boolean;
}

export interface TokenChip {
  index: number;
  id: number;
  text: string;
  color?: string;
}

export interface CandidateProb {
  token_id: number;
  token_text: string;
  prob: number;
}

export interface LayerActivation {
  layer: number;
  norm: number;
  std: number;
}

export interface InspectResponse {
  checkpoint: string;
  tokens: TokenChip[];
  n_layers: number;
  n_heads: number;
  attentions: number[][][][]; // [layer][head][T][T]
  layer_activations: LayerActivation[];
  top_candidates: CandidateProb[];
}

export interface StreamTokenEvent {
  step: number;
  token_id: number;
  token_text: string;
  top_candidates: CandidateProb[];
  latency_ms: number;
}

export interface StreamDoneEvent {
  full_text: string;
  total_tokens: number;
  elapsed_ms: number;
}

export interface CompareModelResult {
  checkpoint: string;
  params: number;
  epoch: number | null;
  saved_val_loss: number | null;
  val_slice_ppl: number | null;
  latency_ms: number;
  output: string;
}

export interface CompareResponse {
  prompt: string;
  a: CompareModelResult;
  b: CompareModelResult;
}

export interface MicroTrainStep {
  step: number;
  total_steps: number;
  loss: number;
  sample: string;
}

export interface ArchitectureSpec {
  name: string;
  norm: string;
  position: string;
  ffn: string;
  params: number;
  latency_ms_32tok: number;
}

export interface TrainedMetrics {
  arch: string;
  config_name?: string;
  params: number;
  best_epoch: number;
  best_val_loss: number;
  final_train_loss: number | null;
  final_val_loss: number | null;
  tokens_seen: number;
  elapsed_seconds: number;
  history?: {
    steps: number[];
    train_losses: number[];
    val_losses: number[];
  };
}

export interface BenchmarksResponse {
  device: string;
  architectures: {
    classic: ArchitectureSpec;
    modern: ArchitectureSpec;
  };
  history: {
    steps: number[];
    train_losses: number[];
    val_losses: number[];
  } | null;
  evaluation: {
    perplexity?: Array<{
      model: string;
      parameters: number;
      context_length: number;
      val_loss: number;
      perplexity: number;
    }>;
  } | null;
  trained_metrics?: TrainedMetrics[];
}

export async function fetchStatus(): Promise<StatusResponse> {
  const res = await fetch(`${API_BASE}/api/status`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Status error: ${res.status}`);
  return res.json();
}

export async function fetchTokenize(text: string): Promise<{ count: number; tokens: TokenChip[] }> {
  const res = await fetch(`${API_BASE}/api/tokenize`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!res.ok) throw new Error(`Tokenize error: ${res.status}`);
  return res.json();
}

export async function fetchInspect(
  prompt: string,
  checkpoint: string,
  temperature = 1.0,
  top_k = 0
): Promise<InspectResponse> {
  const res = await fetch(`${API_BASE}/api/inspect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, checkpoint, temperature, top_k }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Inspect error: ${res.status}`);
  }
  return res.json();
}

export async function fetchCompare(payload: {
  prompt: string;
  checkpoint_a: string;
  checkpoint_b: string;
  max_tokens: number;
  temperature: number;
  top_k: number;
  seed: number;
}): Promise<CompareResponse> {
  const res = await fetch(`${API_BASE}/api/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Compare error: ${res.status}`);
  }
  return res.json();
}

export async function fetchBenchmarks(): Promise<BenchmarksResponse> {
  const res = await fetch(`${API_BASE}/api/benchmarks`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Benchmarks error: ${res.status}`);
  return res.json();
}

export async function readSSEStream(
  response: Response,
  onEvent: (event: string, data: unknown) => void
): Promise<void> {
  if (!response.ok || !response.body) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || `Stream HTTP ${response.status}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() || "";

    for (const chunk of chunks) {
      const lines = chunk.split("\n");
      let eventName = "message";
      let dataStr = "";
      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataStr += line.slice(5).trim();
        }
      }
      if (dataStr) {
        onEvent(eventName, JSON.parse(dataStr));
      }
    }
  }
}
