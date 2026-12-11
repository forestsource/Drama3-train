export type Lang = "en" | "ja";

export type BayId = "studio" | "train" | "dataset" | "setup";

export interface AppSettings {
  projectDir: string;
  pythonRunner: string; // "uv" or path to python.exe
  ggufPath: string;
  bridgeExePath: string;
  speechExePath: string;
  runsDir: string;
  outputsDir: string;
  defaultDevice: string;
}

export interface AdapterInfo {
  name: string;
  path: string;
  parentRun: string;
  rank: number | null;
  alpha: number | null;
  splitLayer: number | null;
  moduleCount: number | null;
  step: number | null;
  valLoss: number | null;
  modifiedEpochS: number;
}

export interface DatasetItem {
  id: string;
  audio: string;
  fileName: string;
  text: string;
  speaker: string;
  durationS: number;
  sampleRate: number;
  channels: number;
  bitsPerSample: number;
  rmsDbfs: number;
  peakDbfs: number;
  clipped: boolean;
  missingFile: boolean;
  selected: boolean;
}

export interface TrainFormState {
  trainManifest: string;
  valManifest: string;
  cacheDir: string;
  outputDir: string;
  bridgeDevice: string;
  bridgeExpertsOnCpu: boolean;
  minDurationS: number;
  maxDurationS: number;
  maxSeqLen: number;
  backboneSuffixLayers: number;
  targetGroups: string[];
  rank: number;
  alpha: number;
  dropout: number;
  precision: "bf16" | "fp32";
  maxSteps: number;
  gradAccumSteps: number;
  learningRate: number;
  weightDecay: number;
  warmupSteps: number;
  maxGradNorm: number;
  semanticLossWeight: number;
  codebookLossWeight: number;
  logEverySteps: number;
  saveEverySteps: number;
  evalEverySteps: number;
  seed: number;
  resumeFrom: string;
}

export interface TrainMetricPoint {
  step: number;
  maxSteps: number;
  loss: number | null;
  semanticLoss: number | null;
  codebookLoss: number | null;
  gradNorm: number | null;
  lr: number | null;
  valLoss: number | null;
}

export interface TrainLogLine {
  id: number;
  stream: "stdout" | "stderr";
  line: string;
}

export interface InferenceResult {
  output_wav: string;
  duration_s: number;
  sample_rate: number;
  elapsed_s: number;
  device: string;
  seed: number;
  adapter_dir: string | null;
  stderr_tail?: string[];
}

export interface TakeRecord {
  id: string;
  createdAt: string;
  text: string;
  mode: "lora" | "base" | "ab";
  adapterName: string;
  adapterDir: string | null;
  device: string;
  seed: number;
  primary: InferenceResult;
  baseline?: InferenceResult;
}

export interface EnvCheckReport {
  supported_platform?: boolean;
  os?: string;
  python?: string;
  torch?: string;
  cuda_available?: boolean;
  gpu_name?: string;
  gpu_vram_gb?: number;
  cuda_version?: string;
  errors?: string[];
  gguf?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface PrepFormState {
  mode: "pipeline" | "transcribe";
  inputPath: string;
  outputDir: string;
  outputManifest: string;
  targetSr: number;
  splitSilence: boolean;
  trimSilence: boolean;
  silenceDb: number;
  minSilenceMs: number;
  keepSilenceMs: number;
  minDurationS: number;
  maxDurationS: number;
  normalize: boolean;
  targetRmsDbfs: number;
  peakCeilingDbfs: number;
  highpassHz: number;
  transcribe: boolean;
  whisperModel: string;
  language: string;
  whisperDevice: "auto" | "cuda" | "cpu";
  computeType: string;
  beamSize: number;
  vadFilter: boolean;
  initialPrompt: string;
  speaker: string;
  overwrite: boolean;
}

export interface PrepProgress {
  current: number;
  total: number;
  message: string;
}
