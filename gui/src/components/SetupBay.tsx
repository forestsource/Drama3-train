import React, { useState } from "react";
import {
  CheckCircle2,
  Cpu,
  FolderOpen,
  Radar,
  ShieldAlert,
  Wrench,
} from "lucide-react";
import {
  checkEnvironment,
  detectProjectRoot,
  pickFile,
  pickFolder,
} from "../api";
import { Dict } from "../i18n";
import { AppSettings, EnvCheckReport } from "../types";

interface SetupBayProps {
  t: Dict;
  settings: AppSettings;
  onUpdateSettings: (patch: Partial<AppSettings>) => void;
  envReport: EnvCheckReport | null;
  onEnvReport: (report: EnvCheckReport | null) => void;
  onNotify: (msg: string, kind?: "success" | "error") => void;
}

export const SetupBay: React.FC<SetupBayProps> = ({
  t,
  settings,
  onUpdateSettings,
  envReport,
  onEnvReport,
  onNotify,
}) => {
  const [checking, setChecking] = useState(false);

  const handleRunCheck = async () => {
    setChecking(true);
    try {
      const rep = await checkEnvironment(settings);
      onEnvReport(rep);
      if (rep.supported_platform) {
        onNotify("Environment check passed (Windows + NVIDIA CUDA).", "success");
      } else {
        onNotify("Environment check reported unsupported configuration.", "error");
      }
    } catch (e) {
      onNotify(String(e), "error");
    } finally {
      setChecking(false);
    }
  };

  const handleAutoDetect = async () => {
    const root = await detectProjectRoot();
    if (root) {
      onUpdateSettings({ projectDir: root });
      onNotify(`Detected project root: ${root}`, "success");
    } else {
      onNotify("Could not auto-detect Drama3-lora root folder.", "error");
    }
  };

  return (
    <div>
      <div className="bay-header">
        <div>
          <h1>{t.setupTitle}</h1>
          <p>{t.setupSub}</p>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button className="btn" onClick={() => void handleAutoDetect()}>
            <Radar size={14} />
            {t.autoDetect}
          </button>
          <button
            className="btn btn-primary"
            disabled={checking}
            onClick={() => void handleRunCheck()}
          >
            <Cpu size={14} />
            {checking ? t.checking : t.runCheck}
          </button>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 13 }}>
          <div className="panel-title">
            <Wrench size={13} />
            {t.localPathsTitle}
          </div>
          <div className="help-hint" style={{ marginTop: -6 }}>
            {t.binariesHint}
          </div>

          <div className="field">
            <label>{t.projectRoot}</label>
            <div className="input-row">
              <input
                type="text"
                className="mono"
                value={settings.projectDir}
                onChange={(e) => onUpdateSettings({ projectDir: e.target.value })}
                placeholder="./"
              />
              <button
                className="btn"
                onClick={async () => {
                  const p = await pickFolder("Select Drama3-lora project folder");
                  if (p) onUpdateSettings({ projectDir: p });
                }}
              >
                <FolderOpen size={13} />
              </button>
            </div>
          </div>

          <div className="field">
            <label>{t.pythonRunner}</label>
            <div className="input-row">
              <input
                type="text"
                className="mono"
                value={settings.pythonRunner}
                onChange={(e) => onUpdateSettings({ pythonRunner: e.target.value })}
                placeholder="uv"
              />
              <button
                className="btn"
                onClick={async () => {
                  const p = await pickFile("Select python.exe (or leave 'uv')", [
                    { name: "Executable", extensions: ["exe"] },
                  ]);
                  if (p) onUpdateSettings({ pythonRunner: p });
                }}
              >
                <FolderOpen size={13} />
              </button>
            </div>
          </div>

          <div className="field">
            <label>{t.baseGguf}</label>
            <div className="input-row">
              <input
                type="text"
                className="mono"
                value={settings.ggufPath}
                onChange={(e) => onUpdateSettings({ ggufPath: e.target.value })}
                placeholder="./models/drama3.gguf"
              />
              <button
                className="btn"
                onClick={async () => {
                  const p = await pickFile("Select Base Drama-3 GGUF", [
                    { name: "GGUF Model", extensions: ["gguf"] },
                  ]);
                  if (p) onUpdateSettings({ ggufPath: p });
                }}
              >
                <FolderOpen size={13} />
              </button>
            </div>
          </div>

          <div className="field">
            <label>{t.bridgeExe}</label>
            <div className="input-row">
              <input
                type="text"
                className="mono"
                value={settings.bridgeExePath}
                onChange={(e) =>
                  onUpdateSettings({ bridgeExePath: e.target.value })
                }
                placeholder="./bin/drama3-train-bridge.exe"
              />
              <button
                className="btn"
                onClick={async () => {
                  const p = await pickFile("Select drama3-train-bridge.exe", [
                    { name: "Executable", extensions: ["exe"] },
                  ]);
                  if (p) onUpdateSettings({ bridgeExePath: p });
                }}
              >
                <FolderOpen size={13} />
              </button>
            </div>
          </div>

          <div className="field">
            <label>{t.speechExe}</label>
            <div className="input-row">
              <input
                type="text"
                className="mono"
                value={settings.speechExePath}
                onChange={(e) =>
                  onUpdateSettings({ speechExePath: e.target.value })
                }
                placeholder="./bin/speech.exe"
              />
              <button
                className="btn"
                onClick={async () => {
                  const p = await pickFile("Select speech.exe", [
                    { name: "Executable", extensions: ["exe"] },
                  ]);
                  if (p) onUpdateSettings({ speechExePath: p });
                }}
              >
                <FolderOpen size={13} />
              </button>
            </div>
          </div>

          <div className="grid-2">
            <div className="field">
              <label>{t.runsDir}</label>
              <div className="input-row">
                <input
                  type="text"
                  className="mono"
                  value={settings.runsDir}
                  onChange={(e) => onUpdateSettings({ runsDir: e.target.value })}
                  placeholder="./loras"
                />
                <button
                  className="btn btn-icon"
                  onClick={async () => {
                    const p = await pickFolder("Select LoRAs directory");
                    if (p) onUpdateSettings({ runsDir: p });
                  }}
                >
                  <FolderOpen size={13} />
                </button>
              </div>
            </div>
            <div className="field">
              <label>{t.outputsDir}</label>
              <div className="input-row">
                <input
                  type="text"
                  className="mono"
                  value={settings.outputsDir}
                  onChange={(e) =>
                    onUpdateSettings({ outputsDir: e.target.value })
                  }
                  placeholder="./outputs"
                />
                <button
                  className="btn btn-icon"
                  onClick={async () => {
                    const p = await pickFolder("Select inference outputs directory");
                    if (p) onUpdateSettings({ outputsDir: p });
                  }}
                >
                  <FolderOpen size={13} />
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* Right: Environment Diagnostics */}
        <div className="panel" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="panel-title">
            <Cpu size={13} />
            {t.diagTitle}
          </div>

          {!envReport ? (
            <div
              style={{
                padding: "36px 16px",
                textAlign: "center",
                color: "var(--text-muted)",
                fontSize: 12.5,
                background: "var(--bg-input)",
                borderRadius: 6,
                border: "1px dashed var(--border-strong)",
              }}
            >
              {t.diagEmpty}
            </div>
          ) : (
            <>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 10,
                  padding: "10px 12px",
                  borderRadius: 6,
                  background: envReport.supported_platform
                    ? "var(--accent-emerald-dim)"
                    : "var(--accent-rose-dim)",
                  border: `1px solid ${
                    envReport.supported_platform
                      ? "rgba(16,185,129,0.4)"
                      : "rgba(244,63,94,0.4)"
                  }`,
                }}
              >
                {envReport.supported_platform ? (
                  <CheckCircle2 size={18} color="#34d399" />
                ) : (
                  <ShieldAlert size={18} color="#fb7185" />
                )}
                <div>
                  <div style={{ fontWeight: 650, fontSize: 13 }}>
                    {envReport.supported_platform ? t.diagReady : t.diagIssue}
                  </div>
                  {envReport.gpu_name && (
                    <div className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                      {envReport.gpu_name}
                      {envReport.gpu_vram_gb
                        ? ` (${envReport.gpu_vram_gb} GB VRAM)`
                        : ""}
                    </div>
                  )}
                </div>
              </div>

              <pre
                className="mono"
                style={{
                  margin: 0,
                  padding: 12,
                  background: "#090a0d",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: 6,
                  fontSize: 11.5,
                  maxHeight: 390,
                  overflow: "auto",
                  color: "#cbd5e1",
                }}
              >
                {JSON.stringify(envReport, null, 2)}
              </pre>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
