import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";
import {
  AdapterInfo,
  AppSettings,
  DatasetItem,
  EnvCheckReport,
  InferenceResult,
  PrepFormState,
  TrainFormState,
} from "./types";

export async function detectProjectRoot(): Promise<string> {
  return invoke<string>("detect_project_root");
}

export async function logFrontendEvent(
  projectDir: string,
  level: "INFO" | "WARN" | "ERROR",
  component: string,
  message: string
): Promise<void> {
  try {
    await invoke<void>("log_frontend_event", {
      projectDir,
      level,
      component,
      message,
    });
  } catch {
    // Never break UI if logging fails
  }
}

export async function checkEnvironment(
  settings: AppSettings
): Promise<EnvCheckReport> {
  return invoke<EnvCheckReport>("check_environment", {
    projectDir: settings.projectDir,
    pythonRunner: settings.pythonRunner || null,
    ggufPath: settings.ggufPath || null,
  });
}

export async function runInference(params: {
  settings: AppSettings;
  adapterDir: string | null;
  text: string;
  outputPath: string;
  device: string;
  voice: string;
  seed: number;
  temperature: number | null;
  topK: number | null;
  topP: number | null;
  maxSeconds: number | null;
  expertsOnCpu: boolean;
}): Promise<InferenceResult> {
  return invoke<InferenceResult>("run_inference", {
    req: {
      projectDir: params.settings.projectDir,
      pythonRunner: params.settings.pythonRunner || null,
      ggufPath: params.settings.ggufPath,
      adapterDir: params.adapterDir,
      speechExe: params.settings.speechExePath || null,
      text: params.text,
      outputPath: params.outputPath,
      device: params.device,
      voice: params.voice,
      seed: params.seed,
      temperature: params.temperature,
      topK: params.topK,
      topP: params.topP,
      maxSeconds: params.maxSeconds,
      expertsOnCpu: params.expertsOnCpu,
    },
  });
}

export async function startTraining(params: {
  settings: AppSettings;
  outputDir: string;
  configYaml: string;
}): Promise<string> {
  return invoke<string>("start_training", {
    req: {
      projectDir: params.settings.projectDir,
      pythonRunner: params.settings.pythonRunner || null,
      outputDir: params.outputDir,
      configYaml: params.configYaml,
    },
  });
}

export async function stopTraining(): Promise<boolean> {
  return invoke<boolean>("stop_training");
}

export async function isTrainingRunning(): Promise<boolean> {
  return invoke<boolean>("is_training_running");
}

export async function startDatasetPrep(
  settings: AppSettings,
  form: PrepFormState
): Promise<void> {
  return invoke<void>("start_dataset_prep", {
    req: {
      projectDir: settings.projectDir,
      pythonRunner: settings.pythonRunner || null,
      mode: form.mode,
      inputPath: form.inputPath,
      outputDir: form.outputDir || null,
      outputManifest: form.outputManifest || null,
      targetSr: form.targetSr,
      splitSilence: form.splitSilence,
      trimSilence: form.trimSilence,
      silenceDb: form.silenceDb,
      minSilenceMs: form.minSilenceMs,
      keepSilenceMs: form.keepSilenceMs,
      minDurationS: form.minDurationS,
      maxDurationS: form.maxDurationS,
      normalize: form.normalize,
      targetRmsDbfs: form.targetRmsDbfs,
      peakCeilingDbfs: form.peakCeilingDbfs,
      highpassHz: form.highpassHz,
      transcribe: form.transcribe,
      whisperModel: form.whisperModel,
      language: form.language,
      whisperDevice: form.whisperDevice,
      computeType: form.computeType,
      beamSize: form.beamSize,
      vadFilter: form.vadFilter,
      initialPrompt: form.initialPrompt || null,
      speaker: form.speaker || "0",
      overwrite: form.overwrite,
    },
  });
}

export async function stopDatasetPrep(): Promise<boolean> {
  return invoke<boolean>("stop_dataset_prep");
}

export async function isPrepRunning(): Promise<boolean> {
  return invoke<boolean>("is_prep_running");
}

export async function mergeAdapter(params: {
  settings: AppSettings;
  adapterDir: string;
  outputGguf: string;
}): Promise<Record<string, unknown>> {
  return invoke<Record<string, unknown>>("merge_adapter", {
    req: {
      projectDir: params.settings.projectDir,
      pythonRunner: params.settings.pythonRunner || null,
      baseGguf: params.settings.ggufPath,
      adapterDir: params.adapterDir,
      outputGguf: params.outputGguf,
    },
  });
}

export async function listAdapters(roots: string[]): Promise<AdapterInfo[]> {
  return invoke<AdapterInfo[]>("list_adapters", { roots });
}

export async function scanWavFolder(folderPath: string): Promise<DatasetItem[]> {
  return invoke<DatasetItem[]>("scan_wav_folder", { folderPath });
}

export async function loadManifest(path: string): Promise<DatasetItem[]> {
  return invoke<DatasetItem[]>("load_manifest", { path });
}

export async function saveManifest(
  path: string,
  items: { audio: string; text: string; speaker: string }[]
): Promise<number> {
  return invoke<number>("save_manifest", { path, items });
}

export async function readAudioBase64(path: string): Promise<string> {
  return invoke<string>("read_audio_base64", { path });
}

export async function readTextFile(path: string): Promise<string> {
  return invoke<string>("read_text_file", { path });
}

export async function writeTextFile(path: string, content: string): Promise<void> {
  return invoke<void>("write_text_file", { path, content });
}

export async function revealInExplorer(path: string): Promise<void> {
  return invoke<void>("reveal_in_explorer", { path });
}

export async function pickFile(
  title: string,
  filters?: { name: string; extensions: string[] }[]
): Promise<string | null> {
  const result = await open({
    title,
    multiple: false,
    directory: false,
    filters,
  });
  return typeof result === "string" ? result : null;
}

export async function pickFolder(title: string): Promise<string | null> {
  const result = await open({
    title,
    multiple: false,
    directory: true,
  });
  return typeof result === "string" ? result : null;
}

export async function pickSaveFile(
  title: string,
  defaultPath?: string,
  filters?: { name: string; extensions: string[] }[]
): Promise<string | null> {
  const result = await save({
    title,
    defaultPath,
    filters,
  });
  return typeof result === "string" ? result : null;
}

function yamlStr(val: string): string {
  const escaped = val.replace(/\\/g, "\\\\").replace(/"/g, '\\"');
  return `"${escaped}"`;
}

export function buildTrainConfigYaml(
  settings: AppSettings,
  form: TrainFormState
): string {
  const groupsYaml = form.targetGroups.map((g) => `    - ${yamlStr(g)}`).join("\n");
  const valLine = form.valManifest.trim()
    ? yamlStr(form.valManifest.trim())
    : "null";
  const resumeLine = form.resumeFrom.trim()
    ? yamlStr(form.resumeFrom.trim())
    : "null";

  return [
    "# Generated by Drama-3 LoRA Studio",
    "model:",
    `  gguf_model_path: ${yamlStr(settings.ggufPath)}`,
    `  bridge_exe_path: ${yamlStr(settings.bridgeExePath)}`,
    `  bridge_device: ${yamlStr(form.bridgeDevice)}`,
    `  bridge_experts_on_cpu: ${form.bridgeExpertsOnCpu ? "true" : "false"}`,
    "",
    "data:",
    `  train_manifest: ${yamlStr(form.trainManifest)}`,
    `  val_manifest: ${valLine}`,
    `  cache_dir: ${yamlStr(form.cacheDir)}`,
    `  min_duration_s: ${form.minDurationS}`,
    `  max_duration_s: ${form.maxDurationS}`,
    `  max_seq_len: ${form.maxSeqLen}`,
    "",
    "lora:",
    `  backbone_suffix_layers: ${form.backboneSuffixLayers}`,
    "  target_groups:",
    groupsYaml,
    `  rank: ${form.rank}`,
    `  alpha: ${form.alpha}`,
    `  dropout: ${form.dropout}`,
    "",
    "train:",
    `  output_dir: ${yamlStr(form.outputDir)}`,
    '  device: "cuda:0"',
    `  precision: ${yamlStr(form.precision)}`,
    `  max_steps: ${form.maxSteps}`,
    `  grad_accum_steps: ${form.gradAccumSteps}`,
    `  learning_rate: ${form.learningRate}`,
    `  weight_decay: ${form.weightDecay}`,
    `  warmup_steps: ${form.warmupSteps}`,
    `  max_grad_norm: ${form.maxGradNorm}`,
    `  semantic_loss_weight: ${form.semanticLossWeight}`,
    `  codebook_loss_weight: ${form.codebookLossWeight}`,
    `  log_every_steps: ${form.logEverySteps}`,
    `  save_every_steps: ${form.saveEverySteps}`,
    `  eval_every_steps: ${form.evalEverySteps}`,
    `  seed: ${form.seed}`,
    `  resume_from: ${resumeLine}`,
    "",
  ].join("\n");
}

export function parseTrainConfigYaml(raw: string): Partial<TrainFormState> {
  const patch: Partial<TrainFormState> = {};
  const unquote = (s: string) => {
    const t = s.trim();
    if (
      (t.startsWith('"') && t.endsWith('"')) ||
      (t.startsWith("'") && t.endsWith("'"))
    ) {
      return t.slice(1, -1).replace(/\\\\/g, "\\").replace(/\\"/g, '"');
    }
    return t;
  };

  const groups: string[] = [];
  let inGroups = false;

  for (const rawLine of raw.split(/\r?\n/)) {
    const line = rawLine.replace(/#.*$/, "").trimEnd();
    if (!line.trim()) continue;

    if (inGroups) {
      const m = line.match(/^\s*-\s+(.+)$/);
      if (m) {
        groups.push(unquote(m[1]));
        continue;
      } else {
        inGroups = false;
      }
    }

    const kv = line.match(/^\s*([a-zA-Z0-9_]+)\s*:\s*(.*)$/);
    if (!kv) continue;
    const key = kv[1];
    const val = kv[2].trim();

    if (key === "target_groups") {
      inGroups = true;
      continue;
    }
    if (val === "" || val === "null" || val === "~") {
      if (key === "val_manifest") patch.valManifest = "";
      if (key === "resume_from") patch.resumeFrom = "";
      continue;
    }

    const strVal = unquote(val);
    const numVal = Number(strVal);
    const boolVal = strVal.toLowerCase() === "true";

    switch (key) {
      case "bridge_device":
        patch.bridgeDevice = strVal;
        break;
      case "bridge_experts_on_cpu":
        patch.bridgeExpertsOnCpu = boolVal;
        break;
      case "train_manifest":
        patch.trainManifest = strVal;
        break;
      case "val_manifest":
        patch.valManifest = strVal;
        break;
      case "cache_dir":
        patch.cacheDir = strVal;
        break;
      case "min_duration_s":
        if (Number.isFinite(numVal)) patch.minDurationS = numVal;
        break;
      case "max_duration_s":
        if (Number.isFinite(numVal)) patch.maxDurationS = numVal;
        break;
      case "max_seq_len":
        if (Number.isFinite(numVal)) patch.maxSeqLen = numVal;
        break;
      case "backbone_suffix_layers":
        if (Number.isFinite(numVal)) patch.backboneSuffixLayers = numVal;
        break;
      case "rank":
        if (Number.isFinite(numVal)) patch.rank = numVal;
        break;
      case "alpha":
        if (Number.isFinite(numVal)) patch.alpha = numVal;
        break;
      case "dropout":
        if (Number.isFinite(numVal)) patch.dropout = numVal;
        break;
      case "output_dir":
        patch.outputDir = strVal;
        break;
      case "precision":
        patch.precision = strVal === "fp32" ? "fp32" : "bf16";
        break;
      case "max_steps":
        if (Number.isFinite(numVal)) patch.maxSteps = numVal;
        break;
      case "grad_accum_steps":
        if (Number.isFinite(numVal)) patch.gradAccumSteps = numVal;
        break;
      case "learning_rate":
        if (Number.isFinite(numVal)) patch.learningRate = numVal;
        break;
      case "weight_decay":
        if (Number.isFinite(numVal)) patch.weightDecay = numVal;
        break;
      case "warmup_steps":
        if (Number.isFinite(numVal)) patch.warmupSteps = numVal;
        break;
      case "max_grad_norm":
        if (Number.isFinite(numVal)) patch.maxGradNorm = numVal;
        break;
      case "semantic_loss_weight":
        if (Number.isFinite(numVal)) patch.semanticLossWeight = numVal;
        break;
      case "codebook_loss_weight":
        if (Number.isFinite(numVal)) patch.codebookLossWeight = numVal;
        break;
      case "log_every_steps":
        if (Number.isFinite(numVal)) patch.logEverySteps = numVal;
        break;
      case "save_every_steps":
        if (Number.isFinite(numVal)) patch.saveEverySteps = numVal;
        break;
      case "eval_every_steps":
        if (Number.isFinite(numVal)) patch.evalEverySteps = numVal;
        break;
      case "seed":
        if (Number.isFinite(numVal)) patch.seed = numVal;
        break;
      case "resume_from":
        patch.resumeFrom = strVal;
        break;
    }
  }
  if (groups.length > 0) {
    patch.targetGroups = groups;
  }
  return patch;
}
