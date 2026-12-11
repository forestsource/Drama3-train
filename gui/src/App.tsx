import { useCallback, useEffect, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import {
  Activity,
  AudioWaveform,
  Database,
  Settings,
  X,
} from "lucide-react";
import {
  detectProjectRoot,
  isPrepRunning,
  isTrainingRunning,
  listAdapters,
  loadManifest,
  logFrontendEvent,
} from "./api";
import { DatasetBay } from "./components/DatasetBay";
import { InferenceBay } from "./components/InferenceBay";
import { SetupBay } from "./components/SetupBay";
import { TrainBay } from "./components/TrainBay";
import { dict } from "./i18n";
import {
  AdapterInfo,
  AppSettings,
  BayId,
  DatasetItem,
  EnvCheckReport,
  Lang,
  PrepFormState,
  PrepProgress,
  TakeRecord,
  TrainFormState,
  TrainLogLine,
  TrainMetricPoint,
} from "./types";

const SETTINGS_KEY = "drama3_lora_studio_settings_v1";
const TRAIN_FORM_KEY = "drama3_lora_studio_train_form_v1";
const LANG_KEY = "drama3_lora_studio_lang_v1";

const DEFAULT_SETTINGS: AppSettings = {
  projectDir: "",
  pythonRunner: "uv",
  ggufPath: "",
  bridgeExePath: "./bin/drama3-train-bridge.exe",
  speechExePath: "./bin/speech.exe",
  runsDir: "./loras",
  outputsDir: "./outputs",
  defaultDevice: "Vulkan0",
};

const DEFAULT_TRAIN_FORM: TrainFormState = {
  trainManifest: "./data/train.jsonl",
  valManifest: "",
  cacheDir: "./cache/drama3_lora",
  outputDir: "./loras/my_drama3_lora",
  bridgeDevice: "Vulkan0",
  bridgeExpertsOnCpu: false,
  minDurationS: 0.5,
  maxDurationS: 20.0,
  maxSeqLen: 1024,
  backboneSuffixLayers: 8,
  targetGroups: [
    "backbone_attn",
    "backbone_shared_mlp",
    "tower_attn",
    "tower_mlp",
  ],
  rank: 16,
  alpha: 32.0,
  dropout: 0.05,
  precision: "bf16",
  maxSteps: 1000,
  gradAccumSteps: 1,
  learningRate: 4e-5,
  weightDecay: 0.01,
  warmupSteps: 50,
  maxGradNorm: 1.0,
  semanticLossWeight: 1.0,
  codebookLossWeight: 1.0,
  logEverySteps: 10,
  saveEverySteps: 250,
  evalEverySteps: 250,
  seed: 42,
  resumeFrom: "",
};

const DEFAULT_PREP_FORM: PrepFormState = {
  mode: "pipeline",
  inputPath: "",
  outputDir: "./data/processed_dataset",
  outputManifest: "",
  targetSr: 44100,
  splitSilence: true,
  trimSilence: true,
  silenceDb: -40.0,
  minSilenceMs: 400,
  keepSilenceMs: 120,
  minDurationS: 1.0,
  maxDurationS: 15.0,
  normalize: true,
  targetRmsDbfs: -20.0,
  peakCeilingDbfs: -1.0,
  highpassHz: 60.0,
  transcribe: true,
  whisperModel: "large-v3-turbo",
  language: "ja",
  whisperDevice: "auto",
  computeType: "auto",
  beamSize: 5,
  vadFilter: true,
  initialPrompt: "",
  speaker: "0",
  overwrite: false,
};

function stripOuterQuotes(val: string): string {
  const t = val.trim();
  if (
    t.length >= 2 &&
    ((t.startsWith('"') && t.endsWith('"')) ||
      (t.startsWith("'") && t.endsWith("'")))
  ) {
    return t.slice(1, -1).trim();
  }
  return val;
}

function loadJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return { ...fallback, ...JSON.parse(raw) };
  } catch {
    return fallback;
  }
}

export default function App() {
  const [lang, setLang] = useState<Lang>(() => {
    const saved = localStorage.getItem(LANG_KEY);
    return saved === "ja" ? "ja" : "en";
  });
  const [activeBay, setActiveBay] = useState<BayId>("studio");
  const [settings, setSettings] = useState<AppSettings>(() => {
    const loaded = loadJson(SETTINGS_KEY, DEFAULT_SETTINGS);
    if (loaded.runsDir === "./runs") loaded.runsDir = "./loras";
    return loaded;
  });
  const [trainForm, setTrainForm] = useState<TrainFormState>(() => {
    const loaded = loadJson(TRAIN_FORM_KEY, DEFAULT_TRAIN_FORM);
    if (loaded.outputDir === "./runs/my_drama3_lora") {
      loaded.outputDir = "./loras/my_drama3_lora";
    }
    return loaded;
  });
  const [adapters, setAdapters] = useState<AdapterInfo[]>([]);
  const [selectedAdapter, setSelectedAdapter] = useState<string>("");
  const [takes, setTakes] = useState<TakeRecord[]>([]);
  const [datasetItems, setDatasetItems] = useState<DatasetItem[]>([]);
  const [envReport, setEnvReport] = useState<EnvCheckReport | null>(null);

  // Live training state (persists across bay switches)
  const [trainingRunning, setTrainingRunning] = useState<boolean>(false);
  const [trainStartedAtMs, setTrainStartedAtMs] = useState<number | null>(null);
  const [trainMetrics, setTrainMetrics] = useState<TrainMetricPoint[]>([]);
  const [trainLogs, setTrainLogs] = useState<TrainLogLine[]>([]);
  const [prepForm, setPrepForm] = useState<PrepFormState>(DEFAULT_PREP_FORM);
  const [prepRunning, setPrepRunning] = useState<boolean>(false);
  const [prepProgress, setPrepProgress] = useState<PrepProgress | null>(null);
  const [prepLogs, setPrepLogs] = useState<TrainLogLine[]>([]);
  const logCounterRef = useRef<number>(1);

  const [toast, setToast] = useState<{
    msg: string;
    kind: "success" | "error";
  } | null>(null);

  const t = dict[lang];

  const notify = useCallback(
    (msg: string, kind: "success" | "error" = "success") => {
      setToast({ msg, kind });
      if (kind === "error") {
        void logFrontendEvent(settings.projectDir, "ERROR", "gui", msg);
      }
    },
    [settings.projectDir]
  );

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 5000);
    return () => window.clearTimeout(timer);
  }, [toast]);

  const updateSettings = useCallback((patch: Partial<AppSettings>) => {
    const cleaned: Partial<AppSettings> = { ...patch };
    for (const k of [
      "projectDir",
      "pythonRunner",
      "ggufPath",
      "bridgeExePath",
      "speechExePath",
      "runsDir",
      "outputsDir",
    ] as const) {
      if (typeof cleaned[k] === "string") {
        cleaned[k] = stripOuterQuotes(cleaned[k]);
      }
    }
    setSettings((prev) => {
      const next = { ...prev, ...cleaned };
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
      return next;
    });
  }, []);

  const updateTrainForm = useCallback((patch: Partial<TrainFormState>) => {
    const cleaned: Partial<TrainFormState> = { ...patch };
    for (const k of [
      "trainManifest",
      "valManifest",
      "cacheDir",
      "outputDir",
      "resumeFrom",
    ] as const) {
      if (typeof cleaned[k] === "string") {
        cleaned[k] = stripOuterQuotes(cleaned[k]);
      }
    }
    setTrainForm((prev) => {
      const next = { ...prev, ...cleaned };
      localStorage.setItem(TRAIN_FORM_KEY, JSON.stringify(next));
      return next;
    });
  }, []);

  const switchLang = (next: Lang) => {
    setLang(next);
    localStorage.setItem(LANG_KEY, next);
  };

  const refreshAdapters = useCallback(async () => {
    const roots: string[] = [];
    const resolveRel = (p: string) => {
      const trimmed = p.trim();
      if (!trimmed) return "";
      if (/^[a-zA-Z]:[\\/]/.test(trimmed) || trimmed.startsWith("/")) {
        return trimmed;
      }
      if (settings.projectDir.trim()) {
        return `${settings.projectDir.replace(/[\\/]+$/, "")}/${trimmed.replace(/^\.\//, "")}`;
      }
      return trimmed;
    };
    const r1 = resolveRel(settings.runsDir);
    const r2 = resolveRel(trainForm.outputDir);
    if (r1) roots.push(r1);
    if (r2 && r2 !== r1) roots.push(r2);
    if (roots.length === 0) return;

    try {
      const found = await listAdapters(roots);
      setAdapters(found);
    } catch {
      // Ignore scan errors when directories do not exist yet
    }
  }, [settings.projectDir, settings.runsDir, trainForm.outputDir]);

  // Auto-detect project root on first launch
  useEffect(() => {
    if (!settings.projectDir.trim()) {
      void detectProjectRoot().then((root) => {
        if (root) {
          updateSettings({ projectDir: root });
        }
      });
    }
    void isTrainingRunning().then(setTrainingRunning);
    void isPrepRunning().then(setPrepRunning);
  }, []);

  useEffect(() => {
    void refreshAdapters();
  }, [refreshAdapters]);

  // Subscribe to Tauri streaming training events
  useEffect(() => {
    let unLog: (() => void) | undefined;
    let unMetric: (() => void) | undefined;
    let unDone: (() => void) | undefined;
    let unPrepLog: (() => void) | undefined;
    let unPrepProg: (() => void) | undefined;
    let unPrepDone: (() => void) | undefined;

    void listen<{ stream: "stdout" | "stderr"; line: string }>(
      "train-log",
      (ev) => {
        setTrainingRunning(true);
        const id = logCounterRef.current++;
        setTrainLogs((prev) => {
          const next = [...prev, { id, ...ev.payload }];
          return next.length > 1500 ? next.slice(-1500) : next;
        });
      }
    ).then((fn) => {
      unLog = fn;
    });

    void listen<TrainMetricPoint>("train-metric", (ev) => {
      setTrainMetrics((prev) => [...prev, ev.payload]);
    }).then((fn) => {
      unMetric = fn;
    });

    void listen<{
      success: boolean;
      exitCode: number;
      outputDir: string;
      stopped: boolean;
    }>("train-finished", (ev) => {
      setTrainingRunning(false);
      void refreshAdapters();
      if (ev.payload.stopped) {
        notify("Training stopped by user.", "success");
      } else if (ev.payload.success) {
        notify("Training completed successfully!", "success");
      } else {
        notify(
          `Training exited with code ${ev.payload.exitCode}. Check console log.`,
          "error"
        );
      }
    }).then((fn) => {
      unDone = fn;
    });

    void listen<{ stream: "stdout" | "stderr"; line: string }>(
      "prep-log",
      (ev) => {
        setPrepRunning(true);
        const id = logCounterRef.current++;
        setPrepLogs((prev) => {
          const next = [...prev, { id, ...ev.payload }];
          return next.length > 800 ? next.slice(-800) : next;
        });
      }
    ).then((fn) => {
      unPrepLog = fn;
    });

    void listen<PrepProgress>("prep-progress", (ev) => {
      setPrepProgress(ev.payload);
    }).then((fn) => {
      unPrepProg = fn;
    });

    void listen<{
      success: boolean;
      exitCode: number;
      stopped: boolean;
      manifestPath: string | null;
    }>("prep-finished", (ev) => {
      setPrepRunning(false);
      if (ev.payload.stopped) {
        notify("Dataset preprocessing stopped.", "success");
      } else if (ev.payload.success) {
        if (ev.payload.manifestPath) {
          void loadManifest(ev.payload.manifestPath)
            .then((loaded) => {
              setDatasetItems(loaded);
              notify(
                `Preprocessing done! Loaded ${loaded.length} clips into table.`,
                "success"
              );
            })
            .catch(() => {
              notify("Preprocessing completed!", "success");
            });
        } else {
          notify("Preprocessing completed!", "success");
        }
      } else {
        notify(
          `Preprocessing failed (exit ${ev.payload.exitCode}). Check log output.`,
          "error"
        );
      }
    }).then((fn) => {
      unPrepDone = fn;
    });

    return () => {
      unLog?.();
      unMetric?.();
      unDone?.();
      unPrepLog?.();
      unPrepProg?.();
      unPrepDone?.();
    };
  }, [notify, refreshAdapters]);

  const ggufBasename = settings.ggufPath.trim()
    ? settings.ggufPath.split(/[\\/]/).pop()
    : "";

  return (
    <div className="app-shell">
      {/* Top Studio Hardware Strip */}
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <span />
            <span />
            <span />
            <span />
          </span>
          <span>{t.appTitle}</span>
        </div>

        <div className="topbar-meta">
          {ggufBasename ? (
            <span className="status-pill ok mono">
              <span className="led emerald" />
              {ggufBasename}
            </span>
          ) : (
            <span
              className="status-pill"
              style={{ cursor: "pointer" }}
              onClick={() => setActiveBay("setup")}
            >
              <span className="led rose" />
              {t.statusNoGguf}
            </span>
          )}

          {prepRunning && (
            <span
              className="status-pill live"
              style={{ cursor: "pointer" }}
              onClick={() => setActiveBay("dataset")}
            >
              <span className="led amber" />
              {t.statusPrepping}
            </span>
          )}

          <span
            className={`status-pill ${trainingRunning ? "live" : ""}`}
            style={{ cursor: "pointer" }}
            onClick={() => setActiveBay("train")}
          >
            <span className={`led ${trainingRunning ? "amber" : "emerald"}`} />
            {trainingRunning ? t.statusTraining : t.statusReady}
          </span>

          <div className="lang-toggle" role="group" aria-label="Language">
            <button
              className={lang === "en" ? "active" : ""}
              onClick={() => switchLang("en")}
            >
              EN
            </button>
            <button
              className={lang === "ja" ? "active" : ""}
              onClick={() => switchLang("ja")}
            >
              JA
            </button>
          </div>
        </div>
      </header>

      {/* Left Navigation Rail */}
      <aside className="sidebar">
        <nav className="nav-list">
          <button
            className={`nav-btn ${activeBay === "studio" ? "active" : ""}`}
            onClick={() => setActiveBay("studio")}
          >
            <AudioWaveform size={16} />
            <span>{t.navStudio}</span>
          </button>
          <button
            className={`nav-btn ${activeBay === "train" ? "active" : ""}`}
            onClick={() => setActiveBay("train")}
          >
            <Activity size={16} />
            <span>{t.navTrain}</span>
          </button>
          <button
            className={`nav-btn ${activeBay === "dataset" ? "active" : ""}`}
            onClick={() => setActiveBay("dataset")}
          >
            <Database size={16} />
            <span>{t.navDataset}</span>
          </button>
          <button
            className={`nav-btn ${activeBay === "setup" ? "active" : ""}`}
            onClick={() => setActiveBay("setup")}
          >
            <Settings size={16} />
            <span>{t.navSetup}</span>
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="foot-label">{t.workspaceLabel}</div>
          <div className="foot-val mono" title={settings.projectDir || t.notConfigured}>
            {settings.projectDir
              ? settings.projectDir.split(/[\\/]/).pop()
              : t.notConfigured}
          </div>
          {envReport?.gpu_name && (
            <>
              <div className="foot-label" style={{ marginTop: 8 }}>
                GPU
              </div>
              <div className="foot-val mono" title={envReport.gpu_name}>
                {envReport.gpu_name}
              </div>
            </>
          )}
        </div>
      </aside>

      {/* Active Bay */}
      <main className="workspace">
        {activeBay === "studio" && (
          <InferenceBay
            t={t}
            settings={settings}
            adapters={adapters}
            selectedAdapter={selectedAdapter}
            onSelectAdapter={setSelectedAdapter}
            onRefreshAdapters={() => void refreshAdapters()}
            onOpenSetup={() => setActiveBay("setup")}
            takes={takes}
            onAddTake={(tk) => setTakes((prev) => [tk, ...prev])}
            onDeleteTake={(id) =>
              setTakes((prev) => prev.filter((tk) => tk.id !== id))
            }
            onNotify={notify}
          />
        )}

        {activeBay === "train" && (
          <TrainBay
            t={t}
            settings={settings}
            form={trainForm}
            onChangeForm={updateTrainForm}
            onOpenSetup={() => setActiveBay("setup")}
            running={trainingRunning}
            startedAtMs={trainStartedAtMs}
            metrics={trainMetrics}
            logs={trainLogs}
            onClearLogs={() => setTrainLogs([])}
            onResetRun={() => {
              setTrainMetrics([]);
              setTrainLogs([]);
              setTrainStartedAtMs(Date.now());
              setTrainingRunning(true);
            }}
            adapters={adapters}
            onRefreshAdapters={() => void refreshAdapters()}
            onUseAdapterInStudio={(adapterPath) => {
              setSelectedAdapter(adapterPath);
              setActiveBay("studio");
              notify("Loaded adapter in Studio.", "success");
            }}
            onNotify={notify}
          />
        )}

        {activeBay === "dataset" && (
          <DatasetBay
            t={t}
            settings={settings}
            items={datasetItems}
            onChangeItems={setDatasetItems}
            prepForm={prepForm}
            onChangePrepForm={(patch) =>
              setPrepForm((prev) => ({ ...prev, ...patch }))
            }
            prepRunning={prepRunning}
            prepProgress={prepProgress}
            prepLogs={prepLogs}
            onResetPrep={() => {
              setPrepLogs([]);
              setPrepProgress(null);
              setPrepRunning(true);
            }}
            onSendToTrain={(trainPath, valPath) => {
              updateTrainForm({
                trainManifest: trainPath,
                valManifest: valPath,
              });
              setActiveBay("train");
              notify("Manifest paths loaded into Training bay.", "success");
            }}
            onNotify={notify}
          />
        )}

        {activeBay === "setup" && (
          <SetupBay
            t={t}
            settings={settings}
            onUpdateSettings={updateSettings}
            envReport={envReport}
            onEnvReport={setEnvReport}
            onNotify={notify}
          />
        )}
      </main>

      {/* Toast Notification */}
      {toast && (
        <div className={`toast-banner ${toast.kind}`} role="status">
          <span style={{ flex: 1 }}>{toast.msg}</span>
          <button
            className="btn btn-icon btn-sm"
            onClick={() => setToast(null)}
            aria-label="Close"
          >
            <X size={12} />
          </button>
        </div>
      )}
    </div>
  );
}
