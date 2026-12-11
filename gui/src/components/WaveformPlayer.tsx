import React, { useEffect, useRef, useState } from "react";
import { FolderOpen, Pause, Play, Volume2 } from "lucide-react";
import { readAudioBase64, revealInExplorer } from "../api";

interface WaveformPlayerProps {
  wavPath: string;
  label: string;
  accent?: "emerald" | "cyan";
  metaText?: string;
  revealLabel?: string;
  playLabel?: string;
  pauseLabel?: string;
  decodingLabel?: string;
}

function base64ToArrayBuffer(b64: string): ArrayBuffer {
  const binary = atob(b64);
  const len = binary.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer;
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "00:00.0";
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${String(m).padStart(2, "0")}:${s < 10 ? "0" : ""}${s.toFixed(1)}`;
}

export const WaveformPlayer: React.FC<WaveformPlayerProps> = ({
  wavPath,
  label,
  accent = "emerald",
  metaText,
  revealLabel = "Explorer",
  playLabel = "Play",
  pauseLabel = "Pause",
  decodingLabel = "Decoding WAV...",
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [blobUrl, setBlobUrl] = useState<string | null>(null);
  const [peaks, setPeaks] = useState<number[]>([]);
  const [duration, setDuration] = useState<number>(0);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let createdUrl: string | null = null;
    setLoading(true);
    setError(null);
    setPlaying(false);
    setCurrentTime(0);

    (async () => {
      try {
        const b64 = await readAudioBase64(wavPath);
        if (cancelled) return;
        const buf = base64ToArrayBuffer(b64);
        const blob = new Blob([buf], { type: "audio/wav" });
        createdUrl = URL.createObjectURL(blob);
        setBlobUrl(createdUrl);

        // Decode waveform peaks for crisp studio bar visualization
        const ctx = new AudioContext();
        try {
          const decoded = await ctx.decodeAudioData(buf.slice(0));
          if (cancelled) return;
          setDuration(decoded.duration);
          const chData = decoded.getChannelData(0);
          const bars = 120;
          const step = Math.max(1, Math.floor(chData.length / bars));
          const computed: number[] = [];
          let maxPeak = 0.001;
          for (let i = 0; i < bars; i++) {
            const start = i * step;
            const end = Math.min(chData.length, start + step);
            let peak = 0;
            for (let j = start; j < end; j++) {
              const v = Math.abs(chData[j]);
              if (v > peak) peak = v;
            }
            computed.push(peak);
            if (peak > maxPeak) maxPeak = peak;
          }
          setPeaks(computed.map((p) => Math.max(0.04, p / maxPeak)));
        } finally {
          await ctx.close();
        }
      } catch (e) {
        if (!cancelled) {
          setError(String(e));
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();

    return () => {
      cancelled = true;
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [wavPath]);

  // Draw waveform canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(100, Math.floor(rect.width));
    const h = Math.max(50, Math.floor(rect.height));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    ctx.clearRect(0, 0, w, h);

    // Center hairline
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    if (peaks.length === 0) return;

    const progress = duration > 0 ? Math.min(1, currentTime / duration) : 0;
    const barSlot = w / peaks.length;
    const barW = Math.max(1.5, barSlot * 0.62);
    const activeColor = accent === "emerald" ? "#10b981" : "#38bdf8";
    const idleColor = accent === "emerald" ? "rgba(16,185,129,0.28)" : "rgba(56,189,248,0.28)";

    for (let i = 0; i < peaks.length; i++) {
      const frac = i / peaks.length;
      const barH = Math.max(3, peaks[i] * (h - 14));
      const x = i * barSlot + (barSlot - barW) / 2;
      const y = (h - barH) / 2;
      ctx.fillStyle = frac <= progress ? activeColor : idleColor;
      ctx.beginPath();
      ctx.roundRect(x, y, barW, barH, 1.5);
      ctx.fill();
    }

    // Playhead cursor
    if (progress > 0) {
      const px = progress * w;
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(px, 2);
      ctx.lineTo(px, h - 2);
      ctx.stroke();
    }
  }, [peaks, currentTime, duration, accent]);

  const togglePlay = () => {
    const el = audioRef.current;
    if (!el) return;
    if (playing) {
      el.pause();
    } else {
      void el.play();
    }
  };

  const handleScrub = (e: React.MouseEvent<HTMLDivElement>) => {
    const el = audioRef.current;
    if (!el || duration <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    el.currentTime = frac * duration;
    setCurrentTime(el.currentTime);
  };

  return (
    <div className={`wave-card accent-${accent}`}>
      <div className="wave-top">
        <span className={`wave-badge ${accent}`}>{label}</span>
        {metaText && (
          <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
            {metaText}
          </span>
        )}
      </div>

      <div className="wave-canvas-wrap" onClick={handleScrub}>
        <canvas
          ref={canvasRef}
          style={{ width: "100%", height: "100%", display: "block" }}
        />
        {loading && (
          <div
            style={{
              position: "absolute",
              inset: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: 11,
              color: "var(--text-muted)",
            }}
          >
            {decodingLabel}
          </div>
        )}
        {error && (
          <div
            style={{
              position: "absolute",
              inset: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: 11,
              color: "var(--accent-rose)",
              padding: "0 8px",
            }}
          >
            {error}
          </div>
        )}
      </div>

      <div className="wave-controls">
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <button
            className="btn btn-sm btn-primary"
            onClick={togglePlay}
            disabled={!blobUrl}
          >
            {playing ? <Pause size={13} /> : <Play size={13} />}
            {playing ? pauseLabel : playLabel}
          </button>
          <span className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
            <Volume2 size={12} style={{ verticalAlign: "-2px", marginRight: 5 }} />
            {formatTime(currentTime)} / {formatTime(duration)}
          </span>
        </div>

        <button
          className="btn btn-sm"
          onClick={() => void revealInExplorer(wavPath)}
          title={wavPath}
        >
          <FolderOpen size={12} />
          {revealLabel}
        </button>
      </div>

      {blobUrl && (
        <audio
          ref={audioRef}
          src={blobUrl}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => {
            setPlaying(false);
            setCurrentTime(0);
          }}
          onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        />
      )}
    </div>
  );
};
