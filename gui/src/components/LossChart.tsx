import React from "react";
import { TrainMetricPoint } from "../types";

interface LossChartProps {
  metrics: TrainMetricPoint[];
  waitingLabel?: string;
}

export const LossChart: React.FC<LossChartProps> = ({
  metrics,
  waitingLabel = "Waiting for training metrics...",
}) => {
  const trainPts = metrics.filter((m) => m.loss !== null);
  const valPts = metrics.filter((m) => m.valLoss !== null);

  if (trainPts.length === 0 && valPts.length === 0) {
    return (
      <div
        style={{
          height: 210,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          background: "#090a0d",
          border: "1px solid var(--border-subtle)",
          borderRadius: 6,
          color: "var(--text-muted)",
          fontSize: 12,
        }}
      >
        {waitingLabel}
      </div>
    );
  }

  const width = 680;
  const height = 210;
  const padL = 46;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const allSteps = metrics.map((m) => m.step);
  const minStep = Math.min(...allSteps, 1);
  const maxStep = Math.max(...allSteps, minStep + 1);

  const allVals: number[] = [];
  for (const m of metrics) {
    if (m.loss !== null) allVals.push(m.loss);
    if (m.semanticLoss !== null) allVals.push(m.semanticLoss);
    if (m.codebookLoss !== null) allVals.push(m.codebookLoss);
    if (m.valLoss !== null) allVals.push(m.valLoss);
  }
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const yMin = Math.max(0, rawMin - (rawMax - rawMin) * 0.08);
  const yMax = Math.max(yMin + 0.1, rawMax + (rawMax - rawMin) * 0.08);

  const sx = (step: number) =>
    padL + ((step - minStep) / Math.max(1, maxStep - minStep)) * innerW;
  const sy = (val: number) =>
    padT + (1 - (val - yMin) / Math.max(1e-6, yMax - yMin)) * innerH;

  const toPolyline = (pts: { x: number; y: number }[]) =>
    pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");

  const totalLine = trainPts
    .filter((m) => m.loss !== null)
    .map((m) => ({ x: sx(m.step), y: sy(m.loss!) }));
  const semLine = trainPts
    .filter((m) => m.semanticLoss !== null)
    .map((m) => ({ x: sx(m.step), y: sy(m.semanticLoss!) }));
  const cbLine = trainPts
    .filter((m) => m.codebookLoss !== null)
    .map((m) => ({ x: sx(m.step), y: sy(m.codebookLoss!) }));

  const latest = trainPts[trainPts.length - 1];
  const latestVal = valPts[valPts.length - 1];

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => yMin + (yMax - yMin) * t);

  return (
    <div>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: 8,
          marginBottom: 8,
          fontSize: 11,
        }}
      >
        {latest?.loss != null && (
          <span className="tag amber">TOTAL {latest.loss.toFixed(4)}</span>
        )}
        {latest?.semanticLoss != null && (
          <span
            className="tag"
            style={{
              borderColor: "rgba(56,189,248,0.4)",
              color: "#7dd3fc",
              background: "rgba(56,189,248,0.1)",
            }}
          >
            SEM {latest.semanticLoss.toFixed(4)}
          </span>
        )}
        {latest?.codebookLoss != null && (
          <span
            className="tag"
            style={{
              borderColor: "rgba(167,139,250,0.4)",
              color: "#c4b5fd",
              background: "rgba(167,139,250,0.1)",
            }}
          >
            CB {latest.codebookLoss.toFixed(4)}
          </span>
        )}
        {latestVal?.valLoss != null && (
          <span className="tag good">VAL {latestVal.valLoss.toFixed(4)}</span>
        )}
        {latest?.lr != null && (
          <span className="tag">LR {latest.lr.toExponential(2)}</span>
        )}
        {latest?.gradNorm != null && (
          <span className="tag">GRAD {latest.gradNorm.toFixed(3)}</span>
        )}
      </div>

      <div
        style={{
          background: "#090a0d",
          border: "1px solid var(--border-subtle)",
          borderRadius: 6,
          padding: 4,
        }}
      >
        <svg
          viewBox={`0 0 ${width} ${height}`}
          style={{ width: "100%", height: 204, display: "block" }}
        >
          {yTicks.map((tv, i) => {
            const y = sy(tv);
            return (
              <g key={i}>
                <line
                  x1={padL}
                  y1={y}
                  x2={width - padR}
                  y2={y}
                  stroke="#1c202a"
                  strokeWidth={1}
                />
                <text
                  x={padL - 6}
                  y={y + 3.5}
                  textAnchor="end"
                  fill="#656e82"
                  fontSize="10"
                  fontFamily="JetBrains Mono, Consolas, monospace"
                >
                  {tv.toFixed(2)}
                </text>
              </g>
            );
          })}

          {cbLine.length > 1 && (
            <polyline
              fill="none"
              stroke="#a78bfa"
              strokeWidth="1.4"
              strokeOpacity="0.7"
              points={toPolyline(cbLine)}
            />
          )}
          {semLine.length > 1 && (
            <polyline
              fill="none"
              stroke="#38bdf8"
              strokeWidth="1.4"
              strokeOpacity="0.8"
              points={toPolyline(semLine)}
            />
          )}
          {totalLine.length > 1 && (
            <polyline
              fill="none"
              stroke="#f59e0b"
              strokeWidth="2.1"
              points={toPolyline(totalLine)}
            />
          )}

          {valPts.map((vp, i) => (
            <circle
              key={i}
              cx={sx(vp.step)}
              cy={sy(vp.valLoss!)}
              r={4}
              fill="#10b981"
              stroke="#090a0d"
              strokeWidth={1.5}
            />
          ))}

          {/* X-axis step labels */}
          <text
            x={padL}
            y={height - 6}
            fill="#656e82"
            fontSize="10"
            fontFamily="JetBrains Mono, Consolas, monospace"
          >
            step {minStep}
          </text>
          <text
            x={width - padR}
            y={height - 6}
            textAnchor="end"
            fill="#656e82"
            fontSize="10"
            fontFamily="JetBrains Mono, Consolas, monospace"
          >
            step {maxStep}
          </text>
        </svg>
      </div>
    </div>
  );
};
