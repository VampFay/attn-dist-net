export type AppState = 'idle' | 'processing' | 'results';
export type ResultView =
  | 'source'
  | 'overlay'
  | 'type_map'
  | 'xai_neoplastic'
  | 'xai_uncertainty'
  | 'instances'
  | 'foreground_score'
  | 'distance'
  | 'hv_map'
  | 'tta_disagreement';

export interface HealthStatus {
  status: 'ready' | 'setup_required' | 'invalid_checkpoint' | 'configuration_error';
  ready: boolean;
  operating_mode: 'research' | 'controlled' | 'invalid';
  release_id?: string | null;
  device: 'CPU' | 'CUDA' | 'MPS';
  checkpoint?: string | null;
  checkpoint_sha256?: string | null;
  postprocessing?: {
    mask_threshold: number;
    peak_threshold: number;
    min_size: number;
    gaussian_sigma: number;
    peak_window_size: number;
  } | null;
  detail?: string | null;
}

export interface NucleusMeasurement {
  instance_id: number;
  area_px: number;
  perimeter_px: number;
  eccentricity: number;
  centroid_y: number;
  centroid_x: number;
  circularity?: number;
  cell_type_id?: number;
  cell_type?: string;
  confidence?: number;
  entropy_norm?: number;
  neoplastic_prob?: number;
  class_probs?: number[];
  xai_flag?: 'clear' | 'uncertain' | 'borderline_neoplastic';
}

export interface XaiBenchmarkReference {
  dataset: string;
  n_patches: number;
  bpq: number;
  mpq: number;
  neoplastic_pq: number;
  dice: number;
  aji_plus: number;
  detection_f1: number;
  disclaimer: string;
}

export interface XaiSummary {
  regulatory_notice: string;
  neoplastic_count: number;
  neoplastic_count_pct: number;
  neoplastic_area_pct: number;
  neoplastic_to_inflammatory_ratio: number;
  pleomorphism_area_cv: number;
  mean_confidence: number;
  neoplastic_mean_confidence: number | null;
  mean_entropy_norm: number;
  flagged_uncertain_count: number;
  flagged_borderline_neoplastic_count: number;
  triage_ids: number[];
  benchmark_reference: XaiBenchmarkReference;
}

export interface AnalysisResult {
  analysis_id: string;
  provenance: {
    analysis_uuid: string;
    analysis_id: string;
    created_at_utc: string;
    software_version: string;
    release_id: string;
    operating_mode: 'research' | 'controlled';
    input_sha256: string;
    input_format: string;
    input_width: number;
    input_height: number;
    checkpoint_name: string;
    checkpoint_sha256: string;
    runtime_device: string;
    settings: Record<string, boolean | number>;
  };
  audit_receipt: {
    sequence: number;
    record_sha256: string;
    previous_record_sha256: string | null;
  } | null;
  settings: {
    use_tta: boolean;
    mask_threshold: number;
    peak_threshold: number;
    min_size: number;
    gaussian_sigma: number;
    peak_window_size: number;
  };
  metrics: {
    nucleus_count: number;
    mean_area_px: number;
    mean_tta_disagreement: number | null;
  };
  qc?: {
    laplacian_variance: number;
    blank_glass_fraction: number;
    tissue_fold_fraction: number;
    blur_warning: boolean;
    low_tissue_warning: boolean;
    tissue_fold_warning: boolean;
    flags: string[];
  };
  images: {
    overlay: string;
    foreground_score: string;
    instances: string;
    distance: string;
    type_map?: string | null;
    hv_map?: string | null;
    type_confidence?: string | null;
    xai_neoplastic?: string | null;
    xai_uncertainty?: string | null;
    tta_disagreement: string | null;
  };
  measurements: NucleusMeasurement[];
  hover?: {
    type_counts?: Record<string, number>;
    mean_type_probs?: number[];
  };
  xai?: XaiSummary;
  downloads: {
    csv: string;
    geojson?: string;
    pdf: string;
    provenance_json: string;
  };
}

export interface AnalysisOptions {
  useTta: boolean;
  maskThreshold: number;
  peakThreshold: number;
  minSize: number;
}

export interface ControlledCredentials {
  bearerToken: string;
  actorId: string;
}

export interface AnalysisRequest {
  caseId: string;
  file: File;
  options: AnalysisOptions;
  credentials?: ControlledCredentials;
}
