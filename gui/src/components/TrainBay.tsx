import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  Download,
  FileCode2,
  FolderOpen,
  GitMerge,
  Layers,
  Play,
  RefreshCw,
  Square,
  Terminal,
  Trash2,
  Upload,
} from "lucide-react";
import {
  buildTrainConfigYaml,
  mergeAdapter,
  parseTrainConfigYaml,
  pickFile,
  pickFolder,
  pickSaveFile,
  readTextFile,
  revealInExplorer,
  startTraining,
  stopTraining,
  writeTextFile,
} from "../api";
import { Dict } from "../i18n";
import {
  AdapterInfo,
  AppSettings,
  TrainFormState,
  TrainLogLine,
  TrainMetricPoint,
} from "../types";
import { LossChart } from "./LossChart";

interface TrainBayProps {
  t: Dict;
  settings: AppSettings;
  form: TrainFormState;
  onChangeForm: (patch: Partial<TrainFormState>) => void;
  onOpenSetup: () => void;
  running: boolean;
  startedAtMs: number | null;
  metrics: TrainMetricPoint[];
  logs: TrainLogLine[];
  onClearLogs: () => void;
  onResetRun: () => void;
  adapters: AdapterInfo[];
  onRefreshAdapters: () => void;
  onUseAdapterInStudio: (adapterPath: string) => void;
  onNotify: (msg: string, kind?: "success" | "error") => void;
}

const ALL_TARGET_GROUPS = [
  "backbone_attn",
  "backbone_shared_mlp",
  "tower_attn",
  "tower_mlp",
];

export const TrainBay: React.FC<TrainBayProps> = ({
  t,
  settings,
  form,
  onChangeForm,
  onOpenSetup,
  running,
  startedAtMs,
  metrics,
  logs,
  onClearLogs,
  onResetRun,
  adapters,
  onRefreshAdapters,
  onUseAdapterInStudio,
  onNotify,
}) => {
  const [autoScroll, setAutoScroll] = useState(true);
  const [mergingPath, setMergingPath] = useState<string | null>(null);
  const consoleRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (autoScroll && consoleRef.current) {
      consoleRef.current.scrollTop = consoleRef.current.scrollHeight;
    }
  }, [logs, autoScroll]);

  const latestMetric = metrics[metrics.length - 1];
  const progressPct =
    latestMetric && latestMetric.maxSteps > 0
      ? Math.min(100, (latestMetric.step / latestMetric.maxSteps) * 100)
      : 0;

  const etaText = (() => {
    if (!running || !startedAtMs || !latestMetric || latestMetric.step <= 1) {
      return "";
    }
    const elapsedS = Math.max(1, (Date.now() - startedAtMs) / 1000);
    const rate = latestMetric.step / elapsedS;
    const remS = Math.max(0, (latestMetric.maxSteps - latestMetric.step) / Math.max(1e-6, rate));
    const fmt = (s: number) => `${Math.floor(s / 60)}m ${String(Math.floor(s % 60)).padStart(2, "0")}s`;
    return ` · Elapsed ${fmt(elapsedS)} · ETA ~${fmt(remS)}`;
  })();

  const toggleGroup = (group: string) => {
    const exists = form.targetGroups.includes(group);
    const next = exists
      ? form.targetGroups.filter((g) => g !== group)
      : [...form.targetGroups, group];
    if (next.length > 0) {
      onChangeForm({ targetGroups: next });
    }
  };

  const applyPreset = (kind: "fast" | "std" | "deep" | "ad") => {
    if (kind === "fast") {
      onChangeForm({
        maxSteps: 200,
        warmupSteps: 20,
        saveEverySteps: 100,
        evalEverySteps: 100,
        backboneSuffixLayers: 8,
        rank: 16,
        alpha: 32,
        learningRate: 4e-5,
      });
    } else if (kind === "std") {
      onChangeForm({
        maxSteps: 1000,
        warmupSteps: 50,
        saveEverySteps: 250,
        evalEverySteps: 250,
        backboneSuffixLayers: 8,
        rank: 16,
        alpha: 32,
        learningRate: 4e-5,
      });
    } else if (kind === "deep") {
      onChangeForm({
        maxSteps: 2000,
        warmupSteps: 80,
        saveEverySteps: 500,
        evalEverySteps: 500,
        backboneSuffixLayers: 8,
        rank: 16,
        alpha: 32,
        learningRate: 4e-5,
      });
    } else {
      onChangeForm({
        backboneSuffixLayers: 0,
        targetGroups: ["tower_attn", "tower_mlp"],
        bridgeExpertsOnCpu: true,
        rank: 16,
        alpha: 32,
      });
    }
  };

  const handleStart = async () => {
    if (!settings.ggufPath.trim()) {
      onNotify("Set Base Drama-3 GGUF path in Setup first.", "error");
      return;
    }
    if (!settings.bridgeExePath.trim()) {
      onNotify("Set drama3-train-bridge.exe path in Setup first.", "error");
      return;
    }
    if (!form.trainManifest.trim()) {
      onNotify("Select a train.jsonl manifest first.", "error");
      return;
    }
    if (!form.outputDir.trim()) {
      onNotify("Specify an output directory for the run.", "error");
      return;
    }

    onResetRun();
    try {
      const yaml = buildTrainConfigYaml(settings, form);
      await startTraining({
        settings,
        outputDir: form.outputDir,
        configYaml: yaml,
      });
      onNotify("Training job started.", "success");
    } catch (e) {
      onNotify(String(e), "error");
    }
  };

  const handleStop = async () => {
    try {
      const stopped = await stopTraining();
      if (stopped) {
        onNotify("Sent termination signal to training process.", "success");
      }
    } catch (e) {
      onNotify(String(e), "error");
    }
  };

  const handleLoadYaml = async () => {
    const src = await pickFile("Load Training Config YAML", [
      { name: "YAML", extensions: ["yaml", "yml"] },
    ]);
    if (!src) return;
    try {
      const content = await readTextFile(src);
      const patch = parseTrainConfigYaml(content);
      onChangeForm(patch);
      onNotify(`Loaded training config from ${src}`, "success");
    } catch (e) {
      onNotify(String(e), "error");
    }
  };

  const handleSaveYaml = async () => {
    const dest = await pickSaveFile("Save Training Config YAML", "train_config.yaml", [
      { name: "YAML", extensions: ["yaml", "yml"] },
    ]);
    if (!dest) return;
    try {
      const yaml = buildTrainConfigYaml(settings, form);
      await writeTextFile(dest, yaml);
      onNotify(`Saved config to ${dest}`, "success");
    } catch (e) {
      onNotify(String(e), "error");
    }
  };

  const handleMerge = async (adapter: AdapterInfo) => {
    if (!settings.ggufPath.trim()) {
      onNotify("Set Base Drama-3 GGUF path in Setup first.", "error");
      return;
    }
    const defaultName = `${adapter.parentRun || adapter.name}_merged.gguf`;
    const dest = await pickSaveFile("Save Merged GGUF", defaultName, [
      { name: "GGUF Model", extensions: ["gguf"] },
    ]);
    if (!dest) return;
    setMergingPath(adapter.path);
    try {
      await mergeAdapter({
        settings,
        adapterDir: adapter.path,
        outputGguf: dest,
      });
      onNotify(`Merged GGUF saved to ${dest}`, "success");
    } catch (e) {
      onNotify(String(e), "error");
    } finally {
      setMergingPath(null);
    }
  };

  const classifyLine = (l: TrainLogLine) => {
    if (l.stream === "stderr") return "stderr";
    if (l.line.includes("[step ")) return "step";
    if (l.line.includes("[val ")) return "val";
    if (l.line.startsWith("[")) return "phase";
    return "";
  };

  return (
    <div>
      <div className="bay-header">
        <div>
          <h1>{t.trainTitle}</h1>
          <p>{t.trainSub}</p>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button className="btn btn-sm" onClick={() => applyPreset("fast")}>
            {t.presetFast}
          </button>
          <button className="btn btn-sm" onClick={() => applyPreset("std")}>
            {t.presetStd}
          </button>
          <button className="btn btn-sm" onClick={() => applyPreset("deep")}>
            {t.presetDeep}
          </button>
          <button className="btn btn-sm" onClick={() => applyPreset("ad")}>
            {t.presetAdOnly}
          </button>
          <button className="btn btn-sm" onClick={() => void handleLoadYaml()}>
            <Upload size={12} />
            {t.loadYaml}
          </button>
          <button className="btn btn-sm" onClick={() => void handleSaveYaml()}>
            <Download size={12} />
            {t.saveYaml}
          </button>
        </div>
      </div>

      {!settings.ggufPath.trim() && (
        <div className="setup-banner">
          <span>{t.setupBannerMsg}</span>
          <button className="btn btn-sm btn-primary" onClick={onOpenSetup}>
            {t.openSetup}
          </button>
        </div>
      )}

      <div className="train-layout">
        {/* Left: Configuration Column */}
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 11 }}>
          <div className="panel-title">
            <FileCode2 size={13} />
            {t.runConfig}
          </div>

          <div className="section-label">{t.secData}</div>

          <div className="field">
            <label>{t.trainManifest}</label>
            <div className="input-row">
              <input
                type="text"
                className="mono"
                value={form.trainManifest}
                onChange={(e) => onChangeForm({ trainManifest: e.target.value })}
                placeholder="./data/train.jsonl"
              />
              <button
                className="btn btn-icon"
                onClick={async () => {
                  const p = await pickFile("Select train.jsonl", [
                    { name: "JSONL", extensions: ["jsonl"] },
                  ]);
                  if (p) onChangeForm({ trainManifest: p });
                }}
              >
                <FolderOpen size={13} />
              </button>
            </div>
          </div>

          <div className="field">
            <label>{t.valManifest}</label>
            <div className="input-row">
              <input
                type="text"
                className="mono"
                value={form.valManifest}
                onChange={(e) => onChangeForm({ valManifest: e.target.value })}
                placeholder="(none)"
              />
              <button
                className="btn btn-icon"
                onClick={async () => {
                  const p = await pickFile("Select val.jsonl", [
                    { name: "JSONL", extensions: ["jsonl"] },
                  ]);
                  if (p) onChangeForm({ valManifest: p });
                }}
              >
                <FolderOpen size={13} />
              </button>
            </div>
          </div>

          <div className="field">
            <label>{t.outputRunDir}</label>
            <div className="input-row">
              <input
                type="text"
                className="mono"
                value={form.outputDir}
                onChange={(e) => onChangeForm({ outputDir: e.target.value })}
                placeholder="./loras/my_drama3_lora"
              />
              <button
                className="btn btn-icon"
                onClick={async () => {
                  const p = await pickFolder("Select output directory");
                  if (p) onChangeForm({ outputDir: p });
                }}
              >
                <FolderOpen size={13} />
              </button>
            </div>
          </div>

          <div className="field">
            <label>{t.cacheDir}</label>
            <input
              type="text"
              className="mono"
              value={form.cacheDir}
              onChange={(e) => onChangeForm({ cacheDir: e.target.value })}
            />
          </div>

          <div className="section-label">{t.secOptim}</div>

          <div className="grid-3">
            <div className="field">
              <label>{t.maxSteps}</label>
              <input
                type="number"
                className="mono"
                value={form.maxSteps}
                onChange={(e) =>
                  onChangeForm({ maxSteps: Math.max(1, Number(e.target.value) || 1) })
                }
              />
            </div>
            <div className="field">
              <label>{t.learningRate}</label>
              <input
                type="number"
                step="0.00001"
                className="mono"
                value={form.learningRate}
                onChange={(e) =>
                  onChangeForm({ learningRate: Number(e.target.value) || 4e-5 })
                }
              />
            </div>
            <div className="field">
              <label>{t.warmupSteps}</label>
              <input
                type="number"
                className="mono"
                value={form.warmupSteps}
                onChange={(e) =>
                  onChangeForm({ warmupSteps: Math.max(0, Number(e.target.value) || 0) })
                }
              />
            </div>
          </div>

          <div className="section-label">{t.secLora}</div>

          <div className="grid-3">
            <div className="field">
              <label>{t.rank}</label>
              <input
                type="number"
                className="mono"
                value={form.rank}
                onChange={(e) =>
                  onChangeForm({ rank: Math.max(1, Number(e.target.value) || 16) })
                }
              />
            </div>
            <div className="field">
              <label>{t.alpha}</label>
              <input
                type="number"
                className="mono"
                value={form.alpha}
                onChange={(e) =>
                  onChangeForm({ alpha: Number(e.target.value) || 32 })
                }
              />
            </div>
            <div className="field">
              <label title={t.suffixLayersHint}>{t.suffixLayers}</label>
              <input
                type="number"
                min={0}
                max={40}
                className="mono"
                value={form.backboneSuffixLayers}
                onChange={(e) =>
                  onChangeForm({
                    backboneSuffixLayers: Math.max(
                      0,
                      Math.min(40, Number(e.target.value) || 0)
                    ),
                  })
                }
              />
            </div>
          </div>

          <div className="help-hint" style={{ marginTop: -5 }}>
            {t.suffixLayersHint}
          </div>

          <div className="grid-3">
            <div className="field">
              <label>{t.saveEvery}</label>
              <input
                type="number"
                className="mono"
                value={form.saveEverySteps}
                onChange={(e) =>
                  onChangeForm({ saveEverySteps: Math.max(0, Number(e.target.value) || 0) })
                }
              />
            </div>
            <div className="field">
              <label>{t.evalEvery}</label>
              <input
                type="number"
                className="mono"
                value={form.evalEverySteps}
                onChange={(e) =>
                  onChangeForm({ evalEverySteps: Math.max(0, Number(e.target.value) || 0) })
                }
              />
            </div>
            <div className="field">
              <label>{t.precision}</label>
              <select
                value={form.precision}
                onChange={(e) =>
                  onChangeForm({
                    precision: e.target.value === "fp32" ? "fp32" : "bf16",
                  })
                }
              >
                <option value="bf16">bf16</option>
                <option value="fp32">fp32</option>
              </select>
            </div>
          </div>

          <div className="grid-2">
            <div className="field">
              <label>{t.bridgeDevice}</label>
              <select
                value={form.bridgeDevice}
                onChange={(e) => onChangeForm({ bridgeDevice: e.target.value })}
              >
                <option value="Vulkan0">Vulkan0</option>
                <option value="CUDA0">CUDA0</option>
                <option value="CPU">CPU</option>
              </select>
            </div>
            <div className="field">
              <label title={t.gradAccumHint}>{t.gradAccum}</label>
              <input
                type="number"
                min={1}
                className="mono"
                value={form.gradAccumSteps}
                onChange={(e) =>
                  onChangeForm({
                    gradAccumSteps: Math.max(1, Number(e.target.value) || 1),
                  })
                }
              />
            </div>
          </div>

          <div className="help-hint" style={{ marginTop: -5 }}>
            {t.gradAccumHint}
          </div>

          <div className="field">
            <label>{t.targetGroups}</label>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
              {ALL_TARGET_GROUPS.map((g) => {
                const active = form.targetGroups.includes(g);
                return (
                  <button
                    key={g}
                    type="button"
                    className={`btn btn-sm ${active ? "btn-emerald" : ""}`}
                    onClick={() => toggleGroup(g)}
                  >
                    {g}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="field">
            <label>{t.resumeFrom}</label>
            <div className="input-row">
              <input
                type="text"
                className="mono"
                value={form.resumeFrom}
                onChange={(e) => onChangeForm({ resumeFrom: e.target.value })}
                placeholder="(fresh adapter)"
              />
              <button
                className="btn btn-icon"
                onClick={async () => {
                  const p = await pickFolder("Select adapter folder to resume from");
                  if (p) onChangeForm({ resumeFrom: p });
                }}
              >
                <FolderOpen size={13} />
              </button>
            </div>
          </div>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={form.bridgeExpertsOnCpu}
              onChange={(e) =>
                onChangeForm({ bridgeExpertsOnCpu: e.target.checked })
              }
            />
            {t.bridgeExpertsCpu}
          </label>

          <div style={{ display: "flex", gap: 8, marginTop: 4 }}>
            {!running ? (
              <button
                className="btn btn-primary"
                style={{ flex: 1, padding: "10px 14px" }}
                onClick={() => void handleStart()}
              >
                <Play size={14} />
                {t.startTrain}
              </button>
            ) : (
              <button
                className="btn btn-danger"
                style={{ flex: 1, padding: "10px 14px" }}
                onClick={() => void handleStop()}
              >
                <Square size={14} />
                {t.stopTrain}
              </button>
            )}
          </div>
        </div>

        {/* Right: Live Telemetry, Console, and Adapter Library */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <Activity size={13} />
                {t.liveTelemetry}
              </div>
              <div className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                {latestMetric
                  ? `Step ${latestMetric.step} / ${latestMetric.maxSteps} (${progressPct.toFixed(1)}%)${etaText}`
                  : running
                  ? t.preparingModel
                  : t.idle}
              </div>
            </div>
            <div className="progress-track" style={{ marginBottom: 12 }}>
              <div
                className="progress-fill"
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <LossChart metrics={metrics} waitingLabel={t.waitingTelemetry} />
          </div>

          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <Terminal size={13} />
                {t.consoleOutput} ({logs.length})
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={autoScroll}
                    onChange={(e) => setAutoScroll(e.target.checked)}
                  />
                  {t.autoScroll}
                </label>
                <button className="btn btn-sm" onClick={onClearLogs}>
                  <Trash2 size={12} />
                  {t.clearLog}
                </button>
              </div>
            </div>
            <div className="console-box" ref={consoleRef}>
              {logs.length === 0 ? (
                <div style={{ color: "var(--text-muted)" }}>{t.consoleReady}</div>
              ) : (
                logs.map((l) => (
                  <div key={l.id} className={`log-line ${classifyLine(l)}`}>
                    {l.line}
                  </div>
                ))
              )}
            </div>
          </div>

          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <Layers size={13} />
                {t.adapterLibrary} ({adapters.length})
              </div>
              <button className="btn btn-sm" onClick={onRefreshAdapters}>
                <RefreshCw size={12} />
                {t.refreshAdapters}
              </button>
            </div>
            {adapters.length === 0 ? (
              <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                {t.noAdapters}
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 8, maxHeight: 230, overflowY: "auto" }}>
                {adapters.map((a) => (
                  <div
                    key={a.path}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 10,
                      padding: "9px 11px",
                      background: "var(--bg-input)",
                      border: "1px solid var(--border-subtle)",
                      borderRadius: 6,
                    }}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontWeight: 600, fontSize: 12.5 }}>
                        {a.parentRun ? `${a.parentRun} / ${a.name}` : a.name}
                      </div>
                      <div style={{ display: "flex", gap: 6, marginTop: 4, flexWrap: "wrap" }}>
                        {a.rank != null && <span className="tag amber">r={a.rank}</span>}
                        {a.splitLayer != null && <span className="tag">split={a.splitLayer}</span>}
                        {a.moduleCount != null && <span className="tag">{a.moduleCount} mods</span>}
                        {a.step != null && <span className="tag good">step {a.step}</span>}
                        {a.valLoss != null && (
                          <span className="tag good">val {a.valLoss.toFixed(4)}</span>
                        )}
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
                      <button
                        className="btn btn-sm btn-emerald"
                        onClick={() => onUseAdapterInStudio(a.path)}
                      >
                        <ArrowUpRight size={12} />
                        {t.useInStudio}
                      </button>
                      <button
                        className="btn btn-sm"
                        disabled={mergingPath !== null}
                        onClick={() => void handleMerge(a)}
                      >
                        <GitMerge size={12} />
                        {mergingPath === a.path ? t.merging : t.mergeGguf}
                      </button>
                      <button
                        className="btn btn-icon btn-sm"
                        title={a.path}
                        onClick={() => void revealInExplorer(a.path)}
                      >
                        <FolderOpen size={12} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
