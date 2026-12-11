import React, { useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileAudio,
  FileSpreadsheet,
  FolderOpen,
  FolderSearch,
  Mic,
  Pause,
  Play,
  Scissors,
  Send,
  Search,
  Square,
  Wand2,
} from "lucide-react";
import {
  loadManifest,
  pickFile,
  pickFolder,
  pickSaveFile,
  readAudioBase64,
  saveManifest,
  scanWavFolder,
  startDatasetPrep,
  stopDatasetPrep,
} from "../api";
import { Dict } from "../i18n";
import {
  AppSettings,
  DatasetItem,
  PrepFormState,
  PrepProgress,
  TrainLogLine,
} from "../types";

interface DatasetBayProps {
  t: Dict;
  settings: AppSettings;
  items: DatasetItem[];
  onChangeItems: (items: DatasetItem[]) => void;
  prepForm: PrepFormState;
  onChangePrepForm: (patch: Partial<PrepFormState>) => void;
  prepRunning: boolean;
  prepProgress: PrepProgress | null;
  prepLogs: TrainLogLine[];
  onResetPrep: () => void;
  onSendToTrain: (trainPath: string, valPath: string) => void;
  onNotify: (msg: string, kind?: "success" | "error") => void;
}

function deterministicShuffle<T>(arr: T[], seed: number): T[] {
  const copy = [...arr];
  let s = (seed >>> 0) || 1;
  const nextRand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(nextRand() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function formatDurationTotal(totalS: number): string {
  const m = Math.floor(totalS / 60);
  const s = Math.floor(totalS % 60);
  return `${m}m ${String(s).padStart(2, "0")}s`;
}

export const DatasetBay: React.FC<DatasetBayProps> = ({
  t,
  settings,
  items,
  onChangeItems,
  prepForm,
  onChangePrepForm,
  prepRunning,
  prepProgress,
  prepLogs,
  onResetPrep,
  onSendToTrain,
  onNotify,
}) => {
  const [showPrepPanel, setShowPrepPanel] = useState(items.length === 0);
  const [search, setSearch] = useState("");
  const [minDur, setMinDur] = useState(0.5);
  const [maxDur, setMaxDur] = useState(20.0);
  const [onlyMissing, setOnlyMissing] = useState(false);
  const [valCount, setValCount] = useState(4);
  const [splitSeed, setSplitSeed] = useState(42);
  const [scanning, setScanning] = useState(false);
  const [playingId, setPlayingId] = useState<string | null>(null);
  const [lastExported, setLastExported] = useState<{
    train: string;
    val: string;
  } | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const blobUrlRef = useRef<string | null>(null);

  const handleScanFolder = async () => {
    const dir = await pickFolder("Select folder containing WAV files");
    if (!dir) return;
    setScanning(true);
    try {
      const scanned = await scanWavFolder(dir);
      onChangeItems(scanned);
      onChangePrepForm({ inputPath: dir });
      if (scanned.length > 0) setShowPrepPanel(false);
      onNotify(`Scanned ${scanned.length} WAV clips from folder.`, "success");
    } catch (e) {
      onNotify(String(e), "error");
    } finally {
      setScanning(false);
    }
  };

  const handleLoadManifest = async () => {
    const file = await pickFile("Open JSONL manifest", [
      { name: "JSONL Manifest", extensions: ["jsonl"] },
    ]);
    if (!file) return;
    setScanning(true);
    try {
      const loaded = await loadManifest(file);
      onChangeItems(loaded);
      onChangePrepForm({ inputPath: file });
      if (loaded.length > 0) setShowPrepPanel(false);
      onNotify(`Loaded ${loaded.length} entries from manifest.`, "success");
    } catch (e) {
      onNotify(String(e), "error");
    } finally {
      setScanning(false);
    }
  };

  const handleStartPrep = async () => {
    if (!prepForm.inputPath.trim()) {
      onNotify("Select an input audio file, folder, or JSONL manifest first.", "error");
      return;
    }
    if (prepForm.mode === "pipeline" && !prepForm.outputDir.trim()) {
      onNotify("Specify an output directory for preprocessed WAVs.", "error");
      return;
    }
    onResetPrep();
    try {
      await startDatasetPrep(settings, prepForm);
      onNotify(
        prepForm.mode === "pipeline"
          ? "Started TTS audio preprocessing & transcription pipeline."
          : "Started faster-whisper transcription.",
        "success"
      );
    } catch (e) {
      onNotify(String(e), "error");
    }
  };

  const handleStopPrep = async () => {
    try {
      await stopDatasetPrep();
      onNotify("Stopped preprocessing job.", "success");
    } catch (e) {
      onNotify(String(e), "error");
    }
  };

  const togglePlayClip = async (item: DatasetItem) => {
    const el = audioRef.current;
    if (!el) return;
    if (playingId === item.id) {
      el.pause();
      setPlayingId(null);
      return;
    }
    try {
      const b64 = await readAudioBase64(item.audio);
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      const url = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
      if (blobUrlRef.current) URL.revokeObjectURL(blobUrlRef.current);
      blobUrlRef.current = url;
      el.src = url;
      setPlayingId(item.id);
      await el.play();
    } catch (e) {
      setPlayingId(null);
      onNotify(String(e), "error");
    }
  };

  const updateItem = (id: string, patch: Partial<DatasetItem>) => {
    onChangeItems(items.map((it) => (it.id === id ? { ...it, ...patch } : it)));
  };

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return items.filter((it) => {
      if (it.durationS > 0 && (it.durationS < minDur || it.durationS > maxDur)) {
        return false;
      }
      if (onlyMissing && it.text.trim().length > 0) return false;
      if (
        q &&
        !it.fileName.toLowerCase().includes(q) &&
        !it.text.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [items, search, minDur, maxDur, onlyMissing]);

  const activeValid = useMemo(
    () =>
      filtered.filter(
        (it) => it.selected && !it.missingFile && it.text.trim().length > 0
      ),
    [filtered]
  );

  const stats = useMemo(() => {
    const totalDur = activeValid.reduce((acc, it) => acc + it.durationS, 0);
    const missingText = items.filter((it) => !it.text.trim()).length;
    const clipped = items.filter((it) => it.clipped).length;
    const normSet = new Set<string>();
    let duplicateTextCount = 0;
    for (const it of activeValid) {
      const norm = it.text.trim().replace(/\s+/g, " ").toLowerCase();
      if (normSet.has(norm)) duplicateTextCount++;
      normSet.add(norm);
    }
    return { totalDur, missingText, clipped, duplicateTextCount };
  }, [items, activeValid]);

  const handleExport = async (sendAfter: boolean) => {
    if (activeValid.length === 0) {
      onNotify("No valid selected clips with transcripts to export.", "error");
      return;
    }
    const trainDest = await pickSaveFile(
      "Save train.jsonl manifest",
      "train.jsonl",
      [{ name: "JSONL Manifest", extensions: ["jsonl"] }]
    );
    if (!trainDest) return;

    try {
      const shuffled = deterministicShuffle(activeValid, splitSeed);
      const effectiveVal =
        valCount > 0 && shuffled.length > valCount ? valCount : 0;
      const valItems = shuffled.slice(0, effectiveVal);
      const trainItems = shuffled.slice(effectiveVal);

      await saveManifest(
        trainDest,
        trainItems.map((it) => ({
          audio: it.audio,
          text: it.text.trim(),
          speaker: it.speaker.trim() || "0",
        }))
      );

      let valDest = "";
      if (valItems.length > 0) {
        valDest = trainDest.replace(/\.jsonl$/i, "") + "_val.jsonl";
        if (trainDest.toLowerCase().endsWith("train.jsonl")) {
          valDest = trainDest.slice(0, -11) + "val.jsonl";
        }
        await saveManifest(
          valDest,
          valItems.map((it) => ({
            audio: it.audio,
            text: it.text.trim(),
            speaker: it.speaker.trim() || "0",
          }))
        );
      }

      setLastExported({ train: trainDest, val: valDest });
      onNotify(
        valDest
          ? `Exported ${trainItems.length} train + ${valItems.length} val clips.`
          : `Exported ${trainItems.length} train clips.`,
        "success"
      );
      if (sendAfter) {
        onSendToTrain(trainDest, valDest);
      }
    } catch (e) {
      onNotify(String(e), "error");
    }
  };

  return (
    <div>
      <audio
        ref={audioRef}
        onEnded={() => setPlayingId(null)}
        onPause={() => setPlayingId(null)}
      />

      <div className="bay-header">
        <div>
          <h1>{t.datasetTitle}</h1>
          <p>{t.datasetSub}</p>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button
            className={`btn ${showPrepPanel ? "btn-primary" : ""}`}
            onClick={() => setShowPrepPanel((v) => !v)}
          >
            <Wand2 size={14} />
            {t.prepToggle}
          </button>
          <button
            className="btn"
            disabled={scanning}
            onClick={() => void handleScanFolder()}
          >
            <FolderSearch size={14} />
            {t.scanFolder}
          </button>
          <button
            className="btn"
            disabled={scanning}
            onClick={() => void handleLoadManifest()}
          >
            <FileSpreadsheet size={14} />
            {t.loadManifest}
          </button>
          <button
            className="btn btn-emerald"
            disabled={activeValid.length === 0}
            onClick={() => void handleExport(false)}
          >
            <Download size={14} />
            {t.exportManifest}
          </button>
          <button
            className="btn"
            disabled={activeValid.length === 0 && !lastExported}
            onClick={() => {
              if (lastExported) {
                onSendToTrain(lastExported.train, lastExported.val);
              } else {
                void handleExport(true);
              }
            }}
          >
            <Send size={13} />
            {t.sendToTrain}
          </button>
        </div>
      </div>

      {/* Preprocessing & faster-whisper Studio Panel */}
      {showPrepPanel && (
        <div className="panel" style={{ marginBottom: 14 }}>
          <div className="panel-header">
            <div className="panel-title">
              <Scissors size={13} />
              {t.prepTitle}
            </div>
            <div className="lang-toggle">
              <button
                className={prepForm.mode === "pipeline" ? "active" : ""}
                onClick={() => onChangePrepForm({ mode: "pipeline" })}
              >
                {t.prepModePipeline}
              </button>
              <button
                className={prepForm.mode === "transcribe" ? "active" : ""}
                onClick={() => onChangePrepForm({ mode: "transcribe" })}
              >
                {t.prepModeTranscribe}
              </button>
            </div>
          </div>

          <div className="grid-2" style={{ marginBottom: 12 }}>
            <div className="field">
              <label>{t.prepInputLabel}</label>
              <div className="input-row">
                <input
                  type="text"
                  className="mono"
                  value={prepForm.inputPath}
                  onChange={(e) => onChangePrepForm({ inputPath: e.target.value })}
                  placeholder="./raw_audio"
                />
                <button
                  className="btn btn-sm"
                  title="Pick audio folder"
                  onClick={async () => {
                    const p = await pickFolder("Select input audio folder");
                    if (p) onChangePrepForm({ inputPath: p });
                  }}
                >
                  <FolderOpen size={13} />
                </button>
                <button
                  className="btn btn-sm"
                  title="Pick single audio file or JSONL"
                  onClick={async () => {
                    const p = await pickFile("Select audio file or JSONL", [
                      {
                        name: "Audio / Manifest",
                        extensions: [
                          "wav",
                          "flac",
                          "ogg",
                          "aiff",
                          "mp3",
                          "opus",
                          "m4a",
                          "mp4",
                          "webm",
                          "jsonl",
                        ],
                      },
                    ]);
                    if (p) onChangePrepForm({ inputPath: p });
                  }}
                >
                  <FileAudio size={13} />
                </button>
              </div>
            </div>

            {prepForm.mode === "pipeline" ? (
              <div className="field">
                <label>{t.prepOutputDirLabel}</label>
                <div className="input-row">
                  <input
                    type="text"
                    className="mono"
                    value={prepForm.outputDir}
                    onChange={(e) => onChangePrepForm({ outputDir: e.target.value })}
                    placeholder="./data/my_speaker"
                  />
                  <button
                    className="btn btn-sm"
                    onClick={async () => {
                      const p = await pickFolder("Select output dataset directory");
                      if (p) onChangePrepForm({ outputDir: p });
                    }}
                  >
                    <FolderOpen size={13} />
                  </button>
                </div>
              </div>
            ) : (
              <div className="field">
                <label>{t.prepOutputManifestLabel}</label>
                <div className="input-row">
                  <input
                    type="text"
                    className="mono"
                    value={prepForm.outputManifest}
                    onChange={(e) =>
                      onChangePrepForm({ outputManifest: e.target.value })
                    }
                    placeholder="(auto)"
                  />
                  <button
                    className="btn btn-sm"
                    onClick={async () => {
                      const p = await pickSaveFile(
                        "Save transcribed manifest",
                        "manifest.jsonl",
                        [{ name: "JSONL", extensions: ["jsonl"] }]
                      );
                      if (p) onChangePrepForm({ outputManifest: p });
                    }}
                  >
                    <FolderOpen size={13} />
                  </button>
                </div>
              </div>
            )}
          </div>

          {prepForm.mode === "pipeline" && (
            <div
              style={{
                padding: 11,
                borderRadius: 6,
                background: "var(--bg-input)",
                border: "1px solid var(--border-subtle)",
                marginBottom: 12,
              }}
            >
              <div style={{ display: "flex", flexWrap: "wrap", gap: 14, marginBottom: 10 }}>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={prepForm.splitSilence}
                    onChange={(e) =>
                      onChangePrepForm({ splitSilence: e.target.checked })
                    }
                  />
                  {t.prepSplitSilence}
                </label>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={prepForm.trimSilence}
                    onChange={(e) =>
                      onChangePrepForm({ trimSilence: e.target.checked })
                    }
                  />
                  {t.prepTrimSilence}
                </label>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={prepForm.normalize}
                    onChange={(e) =>
                      onChangePrepForm({ normalize: e.target.checked })
                    }
                  />
                  {t.prepNormalize}
                </label>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={prepForm.transcribe}
                    onChange={(e) =>
                      onChangePrepForm({ transcribe: e.target.checked })
                    }
                  />
                  {t.prepAutoTranscribe}
                </label>
              </div>

              <div className="grid-4">
                <div className="field">
                  <label title={t.prepSilenceHint}>{t.prepSilenceDb}</label>
                  <input
                    type="number"
                    step="1"
                    className="mono"
                    value={prepForm.silenceDb}
                    onChange={(e) =>
                      onChangePrepForm({ silenceDb: Number(e.target.value) || -40 })
                    }
                  />
                </div>
                <div className="field">
                  <label>{t.prepMinSilence}</label>
                  <input
                    type="number"
                    step="50"
                    className="mono"
                    value={prepForm.minSilenceMs}
                    onChange={(e) =>
                      onChangePrepForm({
                        minSilenceMs: Math.max(50, Number(e.target.value) || 400),
                      })
                    }
                  />
                </div>
                <div className="field">
                  <label>{t.prepClipRange}</label>
                  <div className="input-row">
                    <input
                      type="number"
                      step="0.5"
                      className="mono"
                      value={prepForm.minDurationS}
                      onChange={(e) =>
                        onChangePrepForm({
                          minDurationS: Math.max(0.2, Number(e.target.value) || 1.0),
                        })
                      }
                    />
                    <input
                      type="number"
                      step="1"
                      className="mono"
                      value={prepForm.maxDurationS}
                      onChange={(e) =>
                        onChangePrepForm({
                          maxDurationS: Math.max(2, Number(e.target.value) || 15.0),
                        })
                      }
                    />
                  </div>
                </div>
                <div className="field">
                  <label>{t.prepSampleRate}</label>
                  <select
                    value={prepForm.targetSr}
                    onChange={(e) =>
                      onChangePrepForm({ targetSr: Number(e.target.value) })
                    }
                  >
                    <option value={44100}>44100 Hz (Drama-3)</option>
                    <option value={24000}>24000 Hz</option>
                    <option value={0}>{t.prepKeepOriginal}</option>
                  </select>
                </div>
              </div>
              <div className="help-hint" style={{ marginTop: 8 }}>
                {t.prepSilenceHint}
              </div>
            </div>
          )}

          {(prepForm.mode === "transcribe" || prepForm.transcribe) && (
            <div
              style={{
                padding: 11,
                borderRadius: 6,
                background: "var(--bg-input)",
                border: "1px solid var(--border-subtle)",
                marginBottom: 12,
              }}
            >
              <div className="grid-4" style={{ marginBottom: 8 }}>
                <div className="field">
                  <label>
                    <Mic size={11} style={{ verticalAlign: "-1px", marginRight: 4 }} />
                    {t.prepWhisperModel}
                  </label>
                  <select
                    value={prepForm.whisperModel}
                    onChange={(e) =>
                      onChangePrepForm({ whisperModel: e.target.value })
                    }
                  >
                    <option value="large-v3-turbo">large-v3-turbo (Recommended)</option>
                    <option value="large-v3">large-v3 (Highest accuracy)</option>
                    <option value="medium">medium</option>
                    <option value="small">small (Fast)</option>
                    <option value="base">base</option>
                  </select>
                </div>
                <div className="field">
                  <label>{t.prepLanguage}</label>
                  <select
                    value={prepForm.language}
                    onChange={(e) => onChangePrepForm({ language: e.target.value })}
                  >
                    <option value="ja">Japanese (ja)</option>
                    <option value="en">English (en)</option>
                    <option value="zh">Chinese (zh)</option>
                    <option value="auto">Auto-detect</option>
                  </select>
                </div>
                <div className="field">
                  <label>{t.prepDevice}</label>
                  <select
                    value={prepForm.whisperDevice}
                    onChange={(e) =>
                      onChangePrepForm({
                        whisperDevice: e.target.value as "auto" | "cuda" | "cpu",
                      })
                    }
                  >
                    <option value="auto">auto (CUDA if available)</option>
                    <option value="cuda">cuda</option>
                    <option value="cpu">cpu</option>
                  </select>
                </div>
                <div className="field">
                  <label>{t.prepSpeaker}</label>
                  <input
                    type="text"
                    className="mono"
                    value={prepForm.speaker}
                    onChange={(e) => onChangePrepForm({ speaker: e.target.value })}
                  />
                </div>
              </div>

              <div style={{ display: "flex", gap: 14, alignItems: "center", flexWrap: "wrap" }}>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={prepForm.vadFilter}
                    onChange={(e) =>
                      onChangePrepForm({ vadFilter: e.target.checked })
                    }
                  />
                  {t.prepVadFilter}
                </label>
                {prepForm.mode === "transcribe" && (
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={prepForm.overwrite}
                      onChange={(e) =>
                        onChangePrepForm({ overwrite: e.target.checked })
                      }
                    />
                    {t.prepOverwrite}
                  </label>
                )}
                <input
                  type="text"
                  style={{ flex: 1, minWidth: 200 }}
                  value={prepForm.initialPrompt}
                  onChange={(e) =>
                    onChangePrepForm({ initialPrompt: e.target.value })
                  }
                  placeholder={t.prepPromptPlaceholder}
                />
              </div>
            </div>
          )}

          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            {!prepRunning ? (
              <button
                className="btn btn-primary"
                onClick={() => void handleStartPrep()}
              >
                <Wand2 size={14} />
                {prepForm.mode === "pipeline"
                  ? t.prepRunPipeline
                  : t.prepRunTranscribe}
              </button>
            ) : (
              <button
                className="btn btn-danger"
                onClick={() => void handleStopPrep()}
              >
                <Square size={14} />
                {t.prepStop}
              </button>
            )}

            {prepProgress && prepProgress.total > 0 && (
              <div style={{ flex: 1 }}>
                <div
                  className="mono"
                  style={{
                    fontSize: 11,
                    color: "var(--text-secondary)",
                    marginBottom: 4,
                    display: "flex",
                    justifyContent: "space-between",
                  }}
                >
                  <span>{prepProgress.message}</span>
                  <span>
                    {prepProgress.current} / {prepProgress.total}
                  </span>
                </div>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{
                      width: `${Math.min(
                        100,
                        (prepProgress.current / prepProgress.total) * 100
                      )}%`,
                    }}
                  />
                </div>
              </div>
            )}
          </div>

          {prepLogs.length > 0 && (
            <div
              className="console-box"
              style={{ height: 110, marginTop: 10, fontSize: 11 }}
            >
              {prepLogs.slice(-80).map((l) => (
                <div
                  key={l.id}
                  className={`log-line ${l.stream === "stderr" ? "stderr" : ""}`}
                >
                  {l.line}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* KPI Strip */}
      <div className="kpi-strip">
        <div className="kpi-card">
          <div className="kpi-label">{t.clips}</div>
          <div className="kpi-val mono">{items.length}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">{t.filtered}</div>
          <div className="kpi-val mono" style={{ color: "#34d399" }}>
            {activeValid.length}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">{t.totalDuration}</div>
          <div className="kpi-val mono">{formatDurationTotal(stats.totalDur)}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">{t.missingText}</div>
          <div
            className="kpi-val mono"
            style={{
              color: stats.missingText > 0 ? "var(--accent-amber)" : "var(--text-primary)",
            }}
          >
            {stats.missingText}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">{t.clippedClips}</div>
          <div
            className="kpi-val mono"
            style={{
              color: stats.clipped > 0 ? "var(--accent-rose)" : "var(--text-primary)",
            }}
          >
            {stats.clipped}
          </div>
        </div>
      </div>

      {/* Filter & Split Control Bar */}
      <div
        className="panel"
        style={{
          marginBottom: 14,
          display: "flex",
          flexWrap: "wrap",
          alignItems: "flex-end",
          gap: 12,
          justifyContent: "space-between",
        }}
      >
        <div style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "flex-end" }}>
          <div className="field" style={{ width: 220 }}>
            <label>
              <Search size={11} style={{ verticalAlign: "-1px", marginRight: 4 }} />
              {t.filterLabel}
            </label>
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder={t.searchPlaceholder}
            />
          </div>
          <div className="field" style={{ width: 88 }}>
            <label>{t.minSec}</label>
            <input
              type="number"
              step="0.5"
              className="mono"
              value={minDur}
              onChange={(e) => setMinDur(Number(e.target.value) || 0)}
            />
          </div>
          <div className="field" style={{ width: 88 }}>
            <label>{t.maxSec}</label>
            <input
              type="number"
              step="1"
              className="mono"
              value={maxDur}
              onChange={(e) => setMaxDur(Number(e.target.value) || 20)}
            />
          </div>
          <label className="checkbox-row" style={{ paddingBottom: 7 }}>
            <input
              type="checkbox"
              checked={onlyMissing}
              onChange={(e) => setOnlyMissing(e.target.checked)}
            />
            {t.onlyMissing}
          </label>
          {items.length > 0 && (
            <div style={{ display: "flex", gap: 6, paddingBottom: 2 }}>
              <button
                className="btn btn-sm"
                onClick={() =>
                  onChangeItems(
                    items.map((it) =>
                      it.clipped || it.missingFile ? { ...it, selected: false } : it
                    )
                  )
                }
              >
                {t.excludeBad}
              </button>
              <button
                className="btn btn-sm"
                onClick={() =>
                  onChangeItems(
                    items.map((it) =>
                      it.selected
                        ? { ...it, speaker: prepForm.speaker.trim() || "0" }
                        : it
                    )
                  )
                }
                title="Apply Speaker ID from preprocessing panel to all selected clips"
              >
                {t.applySpeaker} ({prepForm.speaker || "0"})
              </button>
            </div>
          )}
        </div>

        <div style={{ display: "flex", gap: 10, alignItems: "flex-end" }}>
          <div className="field" style={{ width: 92 }}>
            <label>{t.valCount}</label>
            <input
              type="number"
              min={0}
              className="mono"
              value={valCount}
              onChange={(e) =>
                setValCount(Math.max(0, Number(e.target.value) || 0))
              }
            />
          </div>
          <div className="field" style={{ width: 92 }}>
            <label>{t.splitSeed}</label>
            <input
              type="number"
              className="mono"
              value={splitSeed}
              onChange={(e) => setSplitSeed(Number(e.target.value) || 42)}
            />
          </div>
        </div>
      </div>

      {/* Leakage Check Banner */}
      {items.length > 0 && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            padding: "8px 12px",
            borderRadius: 6,
            marginBottom: 12,
            fontSize: 12,
            background:
              stats.duplicateTextCount > 0
                ? "var(--accent-amber-dim)"
                : "var(--accent-emerald-dim)",
            border: `1px solid ${
              stats.duplicateTextCount > 0
                ? "rgba(245,158,11,0.35)"
                : "rgba(16,185,129,0.3)"
            }`,
            color: stats.duplicateTextCount > 0 ? "#fcd34d" : "#6ee7b7",
          }}
        >
          {stats.duplicateTextCount > 0 ? (
            <AlertTriangle size={14} />
          ) : (
            <CheckCircle2 size={14} />
          )}
          <span>
            {stats.duplicateTextCount > 0
              ? `${t.leakageWarn} (${stats.duplicateTextCount} duplicate rows)`
              : t.leakageOk}
          </span>
        </div>
      )}

      {/* Table */}
      <div className="ds-table-wrap">
        {items.length === 0 ? (
          <div
            style={{
              padding: "48px 20px",
              textAlign: "center",
              color: "var(--text-muted)",
            }}
          >
            {t.noDataset}
          </div>
        ) : (
          <div className="ds-table-scroll">
            <table className="ds-table">
              <thead>
                <tr>
                  <th style={{ width: 34 }}>
                    <input
                      type="checkbox"
                      checked={
                        filtered.length > 0 &&
                        filtered.every((it) => it.selected)
                      }
                      onChange={(e) => {
                        const val = e.target.checked;
                        const ids = new Set(filtered.map((f) => f.id));
                        onChangeItems(
                          items.map((it) =>
                            ids.has(it.id) ? { ...it, selected: val } : it
                          )
                        );
                      }}
                    />
                  </th>
                  <th style={{ width: 52 }}>{t.colPlay}</th>
                  <th style={{ width: 170 }}>{t.colClip}</th>
                  <th>{t.colTranscript}</th>
                  <th style={{ width: 70 }}>{t.colSpk}</th>
                  <th style={{ width: 80 }}>{t.colDur}</th>
                  <th style={{ width: 120 }}>{t.colAudio}</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((it) => (
                  <tr key={it.id} className={playingId === it.id ? "playing" : ""}>
                    <td>
                      <input
                        type="checkbox"
                        checked={it.selected}
                        onChange={(e) =>
                          updateItem(it.id, { selected: e.target.checked })
                        }
                      />
                    </td>
                    <td>
                      <button
                        className={`btn btn-icon btn-sm ${
                          playingId === it.id ? "btn-primary" : ""
                        }`}
                        disabled={it.missingFile}
                        onClick={() => void togglePlayClip(it)}
                      >
                        {playingId === it.id ? (
                          <Pause size={12} />
                        ) : (
                          <Play size={12} />
                        )}
                      </button>
                    </td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      <div
                        style={{
                          maxWidth: 165,
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                        title={it.audio}
                      >
                        {it.fileName}
                      </div>
                    </td>
                    <td>
                      <input
                        type="text"
                        className="ds-text-input"
                        value={it.text}
                        placeholder={t.transcriptPlaceholder}
                        onChange={(e) =>
                          updateItem(it.id, { text: e.target.value })
                        }
                      />
                    </td>
                    <td>
                      <input
                        type="text"
                        className="ds-text-input mono"
                        value={it.speaker}
                        onChange={(e) =>
                          updateItem(it.id, { speaker: e.target.value })
                        }
                      />
                    </td>
                    <td className="mono" style={{ fontSize: 11.5 }}>
                      {it.missingFile ? (
                        <span className="tag warn">MISSING</span>
                      ) : (
                        `${it.durationS.toFixed(2)}s`
                      )}
                    </td>
                    <td>
                      <div style={{ display: "flex", gap: 4 }}>
                        {it.sampleRate > 0 && (
                          <span className="tag">
                            {(it.sampleRate / 1000).toFixed(1)}k
                          </span>
                        )}
                        {it.clipped && <span className="tag warn">CLIP</span>}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
