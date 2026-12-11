import React, { useEffect, useState } from "react";
import {
  Dices,
  FolderOpen,
  GitCompare,
  HelpCircle,
  History,
  Play,
  RefreshCw,
  Sliders,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { pickFolder, runInference } from "../api";
import { Dict } from "../i18n";
import { AdapterInfo, AppSettings, TakeRecord } from "../types";
import { WaveformPlayer } from "./WaveformPlayer";

interface InferenceBayProps {
  t: Dict;
  settings: AppSettings;
  adapters: AdapterInfo[];
  selectedAdapter: string;
  onSelectAdapter: (path: string) => void;
  onRefreshAdapters: () => void;
  onOpenSetup: () => void;
  takes: TakeRecord[];
  onAddTake: (take: TakeRecord) => void;
  onDeleteTake: (id: string) => void;
  onNotify: (msg: string, kind?: "success" | "error") => void;
}

const SAMPLE_PROMPTS = [
  {
    category: "JP / ニュース・標準",
    text: "おはようございます。今日はとても良い天気ですね。音声合成のテストを行っています。",
  },
  {
    category: "JP / 会話・感情",
    text: "ねえ、ちょっと待ってよ！それって本当のことなの？信じられないんだけど。",
  },
  {
    category: "JP / 丁寧・ナレーション",
    text: "静かな森の奥で、小さな泉が朝日に照らされてきらきらと輝いていました。",
  },
  {
    category: "JP / 質問・イントネーション",
    text: "明日の打ち合わせって何時からだっけ？資料の準備、もう終わってる？",
  },
  {
    category: "EN / Studio Check",
    text: "Good morning. This is a quick voice synthesis check using our trained Drama-3 LoRA adapter.",
  },
];

export const InferenceBay: React.FC<InferenceBayProps> = ({
  t,
  settings,
  adapters,
  selectedAdapter,
  onSelectAdapter,
  onRefreshAdapters,
  onOpenSetup,
  takes,
  onAddTake,
  onDeleteTake,
  onNotify,
}) => {
  const [prompt, setPrompt] = useState<string>(SAMPLE_PROMPTS[0].text);
  const [device, setDevice] = useState<string>(settings.defaultDevice || "Vulkan0");
  const [voice, setVoice] = useState<string>("none");
  const [seed, setSeed] = useState<number>(42);
  const [temperature, setTemperature] = useState<string>("1.0");
  const [topK, setTopK] = useState<string>("30");
  const [topP, setTopP] = useState<string>("0.9");
  const [maxSeconds, setMaxSeconds] = useState<string>("30");
  const [expertsOnCpu, setExpertsOnCpu] = useState<boolean>(false);
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);
  const [showHelpModal, setShowHelpModal] = useState<boolean>(false);
  const [busy, setBusy] = useState<boolean>(false);

  useEffect(() => {
    if (!showHelpModal) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setShowHelpModal(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showHelpModal]);
  const [activeTakeId, setActiveTakeId] = useState<string | null>(
    takes[0]?.id ?? null
  );

  const activeTake =
    takes.find((tk) => tk.id === activeTakeId) ?? takes[0] ?? null;

  const selectedAdapterMeta = adapters.find((a) => a.path === selectedAdapter);

  const buildOutPath = (suffix: string) => {
    const stamp = new Date()
      .toISOString()
      .replace(/[:.]/g, "-")
      .slice(0, 19);
    const baseDir = settings.outputsDir.trim() || "./outputs";
    const cleanBase = baseDir.replace(/[\\/]+$/, "");
    return `${cleanBase}/${stamp}_${suffix}.wav`;
  };

  const handleSynthesize = async (abMode: boolean) => {
    if (!settings.ggufPath.trim()) {
      onNotify("Set Base Drama-3 GGUF path in Setup first.", "error");
      return;
    }
    if (!prompt.trim()) {
      onNotify("Prompt text cannot be empty.", "error");
      return;
    }
    if (abMode && !selectedAdapter.trim()) {
      onNotify("Select a LoRA adapter to run A/B comparison.", "error");
      return;
    }

    setBusy(true);
    try {
      const parsedTemp = temperature.trim() ? Number(temperature) : null;
      const parsedTopK = topK.trim() ? Number(topK) : null;
      const parsedTopP = topP.trim() ? Number(topP) : null;
      const parsedMaxS = maxSeconds.trim()
        ? Math.min(95, Math.max(1, Number(maxSeconds)))
        : null;

      const adapterDir = selectedAdapter.trim() || null;
      const adapterName = selectedAdapterMeta
        ? `${selectedAdapterMeta.parentRun}/${selectedAdapterMeta.name}`
        : adapterDir
        ? adapterDir.split(/[\\/]/).slice(-2).join("/")
        : "Base GGUF";

      if (abMode && adapterDir) {
        const loraRes = await runInference({
          settings,
          adapterDir,
          text: prompt.trim(),
          outputPath: buildOutPath("lora"),
          device,
          voice: voice.trim() || "none",
          seed,
          temperature: parsedTemp,
          topK: parsedTopK,
          topP: parsedTopP,
          maxSeconds: parsedMaxS,
          expertsOnCpu,
        });
        const baseRes = await runInference({
          settings,
          adapterDir: null,
          text: prompt.trim(),
          outputPath: buildOutPath("base"),
          device,
          voice: voice.trim() || "none",
          seed,
          temperature: parsedTemp,
          topK: parsedTopK,
          topP: parsedTopP,
          maxSeconds: parsedMaxS,
          expertsOnCpu,
        });
        const rec: TakeRecord = {
          id: `take-${Date.now()}`,
          createdAt: new Date().toLocaleTimeString(),
          text: prompt.trim(),
          mode: "ab",
          adapterName,
          adapterDir,
          device,
          seed,
          primary: loraRes,
          baseline: baseRes,
        };
        onAddTake(rec);
        setActiveTakeId(rec.id);
        onNotify(
          `A/B generated: LoRA ${loraRes.duration_s}s / Base ${baseRes.duration_s}s`,
          "success"
        );
      } else {
        const res = await runInference({
          settings,
          adapterDir,
          text: prompt.trim(),
          outputPath: buildOutPath(adapterDir ? "lora" : "base"),
          device,
          voice: voice.trim() || "none",
          seed,
          temperature: parsedTemp,
          topK: parsedTopK,
          topP: parsedTopP,
          maxSeconds: parsedMaxS,
          expertsOnCpu,
        });
        const rec: TakeRecord = {
          id: `take-${Date.now()}`,
          createdAt: new Date().toLocaleTimeString(),
          text: prompt.trim(),
          mode: adapterDir ? "lora" : "base",
          adapterName,
          adapterDir,
          device,
          seed,
          primary: res,
        };
        onAddTake(rec);
        setActiveTakeId(rec.id);
        onNotify(
          `Synthesized ${res.duration_s}s audio in ${res.elapsed_s}s`,
          "success"
        );
      }
    } catch (err) {
      onNotify(String(err), "error");
    } finally {
      setBusy(false);
    }
  };

  const handleBrowseAdapter = async () => {
    const dir = await pickFolder("Select trained LoRA adapter directory");
    if (dir) {
      onSelectAdapter(dir);
    }
  };

  return (
    <div>
      <div className="bay-header">
        <div>
          <h1>{t.studioTitle}</h1>
          <p>{t.studioSub}</p>
        </div>
        <button className="btn btn-sm" onClick={() => setShowHelpModal(true)}>
          <HelpCircle size={14} />
          {t.helpSamples}
        </button>
      </div>

      {showHelpModal && (
        <div
          className="modal-backdrop"
          onClick={() => setShowHelpModal(false)}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <div style={{ fontWeight: 650, fontSize: 14 }}>
                  {t.sampleModalTitle}
                </div>
                <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 2 }}>
                  {t.sampleModalSub}
                </div>
              </div>
              <button
                className="btn btn-icon btn-sm"
                onClick={() => setShowHelpModal(false)}
                aria-label="Close"
              >
                <X size={14} />
              </button>
            </div>

            <div className="modal-body">
              <div className="ds-table-wrap">
                <table className="ds-table">
                  <thead>
                    <tr>
                      <th style={{ width: 175 }}>{t.colCategory}</th>
                      <th>{t.colSampleText}</th>
                      <th style={{ width: 76 }} />
                    </tr>
                  </thead>
                  <tbody>
                    {SAMPLE_PROMPTS.map((sp, i) => (
                      <tr
                        key={i}
                        style={{ cursor: "pointer" }}
                        onClick={() => {
                          setPrompt(sp.text);
                          setShowHelpModal(false);
                        }}
                      >
                        <td>
                          <span className="tag">{sp.category}</span>
                        </td>
                        <td style={{ fontSize: 12.5 }}>{sp.text}</td>
                        <td style={{ textAlign: "right" }}>
                          <button
                            className="btn btn-sm btn-primary"
                            onClick={(e) => {
                              e.stopPropagation();
                              setPrompt(sp.text);
                              setShowHelpModal(false);
                            }}
                          >
                            {t.usePrompt}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div
                style={{
                  padding: "10px 12px",
                  borderRadius: 6,
                  background: "var(--bg-input)",
                  border: "1px solid var(--border-subtle)",
                  fontSize: 12,
                  color: "var(--text-secondary)",
                }}
              >
                <div
                  style={{
                    fontWeight: 650,
                    color: "var(--accent-amber)",
                    marginBottom: 4,
                    fontSize: 11,
                    textTransform: "uppercase",
                    letterSpacing: "0.06em",
                  }}
                >
                  {t.inferTipsTitle}
                </div>
                {t.inferTipsBody}
              </div>
            </div>
          </div>
        </div>
      )}

      {!settings.ggufPath.trim() && (
        <div className="setup-banner">
          <span>{t.setupBannerMsg}</span>
          <button className="btn btn-sm btn-primary" onClick={onOpenSetup}>
            {t.openSetup}
          </button>
        </div>
      )}

      <div className="studio-layout">
        {/* Left Main Console */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="panel">
            <div className="field" style={{ marginBottom: 14 }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                }}
              >
                <label title={t.adapterHint}>{t.adapterLabel}</label>
                {selectedAdapterMeta && (
                  <div style={{ display: "flex", gap: 6 }}>
                    {selectedAdapterMeta.rank != null && (
                      <span className="tag amber">r={selectedAdapterMeta.rank}</span>
                    )}
                    {selectedAdapterMeta.splitLayer != null && (
                      <span className="tag">
                        split={selectedAdapterMeta.splitLayer}
                      </span>
                    )}
                    {selectedAdapterMeta.step != null && (
                      <span className="tag good">
                        step {selectedAdapterMeta.step}
                      </span>
                    )}
                  </div>
                )}
              </div>
              <div className="input-row">
                <select
                  value={selectedAdapter}
                  onChange={(e) => onSelectAdapter(e.target.value)}
                >
                  <option value="">{t.adapterNone}</option>
                  {selectedAdapter &&
                    !adapters.some((a) => a.path === selectedAdapter) && (
                      <option value={selectedAdapter}>{selectedAdapter}</option>
                    )}
                  {adapters.map((a) => (
                    <option key={a.path} value={a.path}>
                      {a.parentRun ? `${a.parentRun} / ${a.name}` : a.name}
                      {a.rank ? ` (r=${a.rank})` : ""}
                      {a.step ? ` [step ${a.step}]` : ""}
                    </option>
                  ))}
                </select>
                <button
                  className="btn"
                  onClick={onRefreshAdapters}
                  title={t.refreshAdapters}
                >
                  <RefreshCw size={13} />
                  {t.refreshAdapters}
                </button>
                <button
                  className="btn"
                  onClick={() => void handleBrowseAdapter()}
                >
                  <FolderOpen size={13} />
                  {t.browseFolder}
                </button>
              </div>
            </div>

            <div className="field" style={{ marginBottom: 12 }}>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                }}
              >
                <label>{t.promptLabel}</label>
                <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  {prompt.length} chars · {t.promptHint}
                </span>
              </div>
              <textarea
                rows={4}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !busy) {
                    e.preventDefault();
                    void handleSynthesize(false);
                  }
                }}
                placeholder={t.promptPlaceholder}
              />
            </div>

            {/* Compact Sampling Strip */}
            <div className="grid-4" style={{ marginBottom: 10 }}>
              <div className="field">
                <label>{t.device}</label>
                <select
                  value={device}
                  onChange={(e) => setDevice(e.target.value)}
                >
                  <option value="Vulkan0">Vulkan0</option>
                  <option value="CUDA0">CUDA0</option>
                  <option value="CPU">CPU</option>
                  <option value="auto">auto</option>
                </select>
              </div>
              <div className="field">
                <label title={t.voiceHint}>{t.voice}</label>
                <input
                  type="text"
                  value={voice}
                  onChange={(e) => setVoice(e.target.value)}
                  title={t.voiceHint}
                />
                <span className="help-hint">{t.voiceHint}</span>
              </div>
              <div className="field">
                <label>{t.seed}</label>
                <div className="input-row">
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(Number(e.target.value) || 0)}
                    className="mono"
                  />
                  <button
                    className="btn btn-icon"
                    title="Randomize seed"
                    onClick={() => setSeed(Math.floor(Math.random() * 99999))}
                  >
                    <Dices size={14} />
                  </button>
                </div>
              </div>
              <div className="field" style={{ justifyContent: "flex-start" }}>
                <label>&nbsp;</label>
                <button
                  className="btn"
                  onClick={() => setShowAdvanced((v) => !v)}
                  style={{ height: 34 }}
                >
                  <Sliders size={13} />
                  {showAdvanced ? t.advancedHide : t.advancedShow}
                </button>
              </div>
            </div>

            {showAdvanced && (
              <div
                style={{
                  padding: 12,
                  marginBottom: 12,
                  borderRadius: 6,
                  background: "var(--bg-input)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div className="grid-4" style={{ marginBottom: 10 }}>
                  <div className="field">
                    <label>{t.temperature}</label>
                    <input
                      type="number"
                      step="0.05"
                      value={temperature}
                      onChange={(e) => setTemperature(e.target.value)}
                      className="mono"
                    />
                  </div>
                  <div className="field">
                    <label>{t.topK}</label>
                    <input
                      type="number"
                      value={topK}
                      onChange={(e) => setTopK(e.target.value)}
                      className="mono"
                    />
                  </div>
                  <div className="field">
                    <label>{t.topP}</label>
                    <input
                      type="number"
                      step="0.05"
                      value={topP}
                      onChange={(e) => setTopP(e.target.value)}
                      className="mono"
                    />
                  </div>
                  <div className="field">
                    <label>{t.maxSeconds} (1–95)</label>
                    <input
                      type="number"
                      min={1}
                      max={95}
                      step="1"
                      value={maxSeconds}
                      onChange={(e) => setMaxSeconds(e.target.value)}
                      className="mono"
                    />
                  </div>
                </div>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={expertsOnCpu}
                    onChange={(e) => setExpertsOnCpu(e.target.checked)}
                  />
                  {t.expertsOnCpu}
                </label>
              </div>
            )}

            <div style={{ display: "flex", gap: 10, marginTop: 4 }}>
              <button
                className="btn btn-primary"
                style={{ flex: 1, padding: "10px 16px" }}
                disabled={busy}
                onClick={() => void handleSynthesize(false)}
              >
                <Play size={14} />
                {busy ? t.synthesizing : t.synthesizeLora}
              </button>
              <button
                className="btn btn-emerald"
                style={{ padding: "10px 16px" }}
                disabled={busy || !selectedAdapter.trim()}
                onClick={() => void handleSynthesize(true)}
              >
                <GitCompare size={14} />
                {t.synthesizeAB}
              </button>
            </div>
          </div>

          {/* Active Audition Decks */}
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <Sparkles size={13} />
                {t.auditionDeck}
              </div>
              {activeTake && (
                <div style={{ display: "flex", gap: 6 }}>
                  <span className="tag">{activeTake.device}</span>
                  <span className="tag">seed={activeTake.seed}</span>
                  <span className="tag amber">{activeTake.adapterName}</span>
                </div>
              )}
            </div>

            {!activeTake ? (
              <div
                style={{
                  padding: "30px 16px",
                  textAlign: "center",
                  color: "var(--text-muted)",
                  fontSize: 12.5,
                }}
              >
                {t.noTakes}
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div
                  style={{
                    fontSize: 12.5,
                    color: "var(--text-secondary)",
                    padding: "8px 10px",
                    background: "var(--bg-input)",
                    borderRadius: 6,
                    border: "1px solid var(--border-subtle)",
                  }}
                >
                  “{activeTake.text}”
                </div>

                <WaveformPlayer
                  wavPath={activeTake.primary.output_wav}
                  label={
                    activeTake.mode === "base" ? t.deckBase : t.deckLora
                  }
                  accent={activeTake.mode === "base" ? "cyan" : "emerald"}
                  metaText={`${activeTake.primary.duration_s.toFixed(2)}s · ${(
                    activeTake.primary.sample_rate / 1000
                  ).toFixed(1)}kHz · ${activeTake.primary.elapsed_s.toFixed(2)}s`}
                  revealLabel={t.revealFile}
                  playLabel={t.play}
                  pauseLabel={t.pause}
                  decodingLabel={t.decodingWav}
                />

                {activeTake.baseline && (
                  <WaveformPlayer
                    wavPath={activeTake.baseline.output_wav}
                    label={t.deckBase}
                    accent="cyan"
                    metaText={`${activeTake.baseline.duration_s.toFixed(2)}s · ${(
                      activeTake.baseline.sample_rate / 1000
                    ).toFixed(1)}kHz · ${activeTake.baseline.elapsed_s.toFixed(2)}s`}
                    revealLabel={t.revealFile}
                    playLabel={t.play}
                    pauseLabel={t.pause}
                    decodingLabel={t.decodingWav}
                  />
                )}
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Session Takes */}
        <div className="panel" style={{ maxHeight: "calc(100vh - 150px)", display: "flex", flexDirection: "column" }}>
          <div className="panel-header">
            <div className="panel-title">
              <History size={13} />
              {t.sessionTakes} ({takes.length})
            </div>
          </div>

          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 8,
              overflowY: "auto",
              paddingRight: 2,
            }}
          >
            {takes.length === 0 ? (
              <div style={{ fontSize: 12, color: "var(--text-muted)", padding: "16px 4px" }}>
                {t.noTakes}
              </div>
            ) : (
              takes.map((tk) => (
                <div
                  key={tk.id}
                  className={`take-item ${activeTake?.id === tk.id ? "active" : ""}`}
                  onClick={() => setActiveTakeId(tk.id)}
                >
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      marginBottom: 4,
                    }}
                  >
                    <span
                      className={`tag ${
                        tk.mode === "ab"
                          ? "amber"
                          : tk.mode === "lora"
                          ? "good"
                          : ""
                      }`}
                    >
                      {tk.mode === "ab"
                        ? "A/B"
                        : tk.mode === "lora"
                        ? "LoRA"
                        : "BASE"}
                    </span>
                    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <span className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                        {tk.createdAt}
                      </span>
                      <button
                        className="btn btn-icon btn-sm"
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteTake(tk.id);
                        }}
                        title="Remove from history"
                      >
                        <Trash2 size={11} />
                      </button>
                    </div>
                  </div>
                  <div
                    style={{
                      fontSize: 12,
                      color: "var(--text-primary)",
                      display: "-webkit-box",
                      WebkitLineClamp: 2,
                      WebkitBoxOrient: "vertical",
                      overflow: "hidden",
                      marginBottom: 5,
                    }}
                  >
                    {tk.text}
                  </div>
                  <div
                    className="mono"
                    style={{ fontSize: 10.5, color: "var(--text-muted)" }}
                  >
                    {tk.adapterName} · {tk.primary.duration_s.toFixed(2)}s
                  </div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
