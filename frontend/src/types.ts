export interface HealthResponse {
  status: string;
  hardware_profile: string;
  gpu_target: string;
  extractor_mode: string;
  search: { provider: string; ok: boolean; status: string; detail: string };
  model_count: number;
  benchmark_count: number;
  strix_hub_count: number;
  curated_thread_count: number;
}

export interface ModelSummary {
  id: number;
  hf_repo_id: string;
  display_name: string;
  architecture: string;
  total_params_b: number | null;
  active_params_b: number | null;
  artifact_count: number;
  benchmark_count: number;
  recommended_os: string;
  dual_boot_recommended: boolean;
  best_windows_tg: number | null;
  best_linux_tg: number | null;
  last_researched_at: string | null;
}

export interface BenchmarkEntry {
  id: number | null;
  hardware_match: string;
  node_count: number;
  memory_mode: string;
  storage_note: string | null;
  os: string;
  engine: string;
  backend: string;
  quantization: string | null;
  spec_decoding_method: string;
  concurrency: number | null;
  prefill_tok_s: number | null;
  decode_tok_s_single: number | null;
  decode_tok_s_total: number | null;
  disk_size_gb: number | null;
  source_url: string | null;
  source_trust_tier: string;
  published_at: string | null;
  evidence_quote: string | null;
  confidence_score: number;
  physics_flag: string;
}

export interface QuantFit {
  quantization: string;
  quantizer: string | null;
  hf_repo_id: string;
  filename: string;
  shard_count: number;
  disk_size_gb: number;
  fit_by_preset: Record<string, string>;
  decode_ceiling_tok_s_low: number | null;
  decode_ceiling_tok_s_high: number | null;
  best_measured_tg: number | null;
  best_measured_pp: number | null;
  best_measured_engine: string | null;
  best_measured_url: string | null;
}

export interface CompanionArtifact {
  hf_repo_id: string;
  filename: string;
  artifact_type: string;
  quantization: string | null;
  disk_size_gb: number;
  url: string;
}

export interface DifferenceExplanation {
  category: string;
  title: string;
  summary: string;
  entries_compared: number;
}

export interface DownloadManifest {
  recommended_setup_label: string;
  target_os: string;
  engine: string;
  backend: string;
  quantization: string;
  spec_decoding_method: string;
  main_files: { hf_repo_id: string; filename: string; disk_size_gb: number; shard_count: number }[];
  mmproj_files: { hf_repo_id: string; filename: string; disk_size_gb: number }[];
  draft_files: { hf_repo_id: string; filename: string; disk_size_gb: number }[];
  total_disk_gb: number;
  uma_note: string;
  launch_command: string;
  launch_command_origin: string;
}

export interface ModelDetailData {
  model: {
    id: number;
    hf_repo_id: string;
    display_name: string;
    architecture: string;
    total_params_b: number | null;
    active_params_b: number | null;
    native_context_len: number | null;
    modality: string;
    license: string | null;
  };
  companion_artifacts: CompanionArtifact[];
  quant_fits: QuantFit[];
  benchmarks: BenchmarkEntry[];
  verdict: {
    best_overall: BenchmarkEntry | null;
    best_prefill: BenchmarkEntry | null;
    best_windows: BenchmarkEntry | null;
    best_linux: BenchmarkEntry | null;
    recommended_os: string;
    dual_boot_recommended: boolean;
    dual_boot_reason: string;
    single_node_ram_entries: BenchmarkEntry[];
    ssd_streaming_entries: BenchmarkEntry[];
    multi_node_entries: BenchmarkEntry[];
    reference_other_hw_entries: BenchmarkEntry[];
  };
  differences: DifferenceExplanation[];
  manifests: DownloadManifest[];
  sources: { url: string; source_type: string; source_trust_tier: string; title: string | null; published_at: string | null }[];
}
