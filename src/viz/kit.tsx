// Shared parts for the lesson visuals: a figure frame, a plot area with scales and axes, labelled
// controls, and a seeded random generator so a figure looks the same on every visit.
import { type ReactNode, useId } from "react";
import { getLocale } from "../lib/i18n.ts";
import { VIZ_ID } from "./id.ts";

/** The Indonesian text for an English label or caption, when the site is in Indonesian. */
export function T(s: string): string {
  if (getLocale() !== "id") return s;
  return VIZ_ID[s.replace(/\s+/g, " ").trim()] ?? s;
}
/** T for children that are plain text; anything with markup or numbers mixed in stays as it is. */
const TN = (n: ReactNode): ReactNode => (typeof n === "string" ? T(n) : Array.isArray(n) && n.every((x) => typeof x === "string") ? T(n.join("")) : n);

/** A small fast random generator (mulberry32). Same seed, same numbers. */
export function rng(seed = 1) {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  /** standard normal, Box-Muller */
  const normal = () => {
    const u = Math.max(next(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next());
  };
  return { next, normal, range: (lo: number, hi: number) => lo + (hi - lo) * next(), int: (n: number) => Math.floor(next() * n) };
}

export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
export const fmt = (v: number, d = 2) => (Number.isFinite(v) ? (Math.abs(v) >= 1e5 ? v.toExponential(1) : v.toFixed(d)) : "∞");
export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
export const linspace = (a: number, b: number, n: number) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));

/** The frame every visual sits in: a title, the drawing, controls, and a caption that says what to look for. */
export function Figure({ title, caption, children, wide = false }: { title: string; caption?: ReactNode; children: ReactNode; wide?: boolean }) {
  const id = useId();
  return (
    <figure className={`viz${wide ? " wide" : ""}`} aria-labelledby={`${id}-t`}>
      <p className="viz-title" id={`${id}-t`}>
        <span className="viz-kind" aria-hidden="true">◆</span> {T(title)}
      </p>
      {children}
      {caption && <figcaption>{TN(caption)}</figcaption>}
    </figure>
  );
}

export interface Scale {
  x: (v: number) => number;
  y: (v: number) => number;
  /** inverse, for turning a pointer position into data */
  ix: (px: number) => number;
  iy: (py: number) => number;
  W: number;
  H: number;
  m: { l: number; r: number; t: number; b: number };
}

/** Linear scales for a data window [x0, x1] × [y0, y1] drawn into a W × H box with margins. */
export function scale(x0: number, x1: number, y0: number, y1: number, W = 480, H = 300, m = { l: 40, r: 14, t: 14, b: 32 }): Scale {
  const sx = (W - m.l - m.r) / (x1 - x0);
  const sy = (H - m.t - m.b) / (y1 - y0);
  return {
    x: (v) => m.l + (v - x0) * sx,
    y: (v) => H - m.b - (v - y0) * sy,
    ix: (px) => x0 + (px - m.l) / sx,
    iy: (py) => y0 + (H - m.b - py) / sy,
    W,
    H,
    m,
  };
}

/** Axes with a few ticks and optional labels. */
export function Axes({ s, xs = [], ys = [], xl, yl, fx = (v: number) => String(v), fy = (v: number) => String(v) }: { s: Scale; xs?: number[]; ys?: number[]; xl?: string; yl?: string; fx?: (v: number) => string; fy?: (v: number) => string }) {
  const { W, H, m } = s;
  return (
    <g className="axes" aria-hidden="true">
      <line x1={m.l} y1={H - m.b} x2={W - m.r} y2={H - m.b} />
      <line x1={m.l} y1={m.t} x2={m.l} y2={H - m.b} />
      {xs.map((v) => (
        <g key={`x${v}`}>
          <line x1={s.x(v)} y1={H - m.b} x2={s.x(v)} y2={H - m.b + 4} />
          <text x={s.x(v)} y={H - m.b + 16} textAnchor="middle">
            {fx(v)}
          </text>
        </g>
      ))}
      {ys.map((v) => (
        <g key={`y${v}`}>
          <line x1={m.l - 4} y1={s.y(v)} x2={m.l} y2={s.y(v)} />
          <text x={m.l - 7} y={s.y(v) + 4} textAnchor="end">
            {fy(v)}
          </text>
        </g>
      ))}
      {xl && (
        <text className="axis-label" x={W - m.r} y={H - 4} textAnchor="end">
          {T(xl)}
        </text>
      )}
      {yl && (
        <text className="axis-label" x={m.l + 4} y={m.t + 10}>
          {T(yl)}
        </text>
      )}
    </g>
  );
}

/** An SVG drawing with a text description for screen readers. */
export function Svg({ s, label, children, onPointer, className }: { s: Pick<Scale, "W" | "H">; label: string; children: ReactNode; onPointer?: (x: number, y: number) => void; className?: string }) {
  return (
    <svg
      className={`viz-svg${className ? ` ${className}` : ""}`}
      viewBox={`0 0 ${s.W} ${s.H}`}
      style={{ maxWidth: s.W * 1.25 }}
      role="img"
      aria-label={T(label)}
      onPointerDown={
        onPointer &&
        ((e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          onPointer(((e.clientX - r.left) / r.width) * s.W, ((e.clientY - r.top) / r.height) * s.H);
        })
      }
    >
      {children}
    </svg>
  );
}

/** Keeps a drawing inside the plot area, so curves and shapes that run off the scale are cut at the axes. */
export function Clip({ s, children }: { s: Scale; children: ReactNode }) {
  const id = useId().replace(/:/g, "");
  return (
    <>
      <defs>
        <clipPath id={`clip${id}`}>
          <rect x={s.m.l} y={s.m.t} width={s.W - s.m.l - s.m.r} height={s.H - s.m.t - s.m.b} />
        </clipPath>
      </defs>
      <g clipPath={`url(#clip${id})`}>{children}</g>
    </>
  );
}

/** A point drawn with a shape per class, so classes never rely on colour alone. */
export function Mark({ x, y, c = 0, r = 4.5, hollow = false, className = "" }: { x: number; y: number; c?: number; r?: number; hollow?: boolean; className?: string }) {
  const cls = `mark c${c}${hollow ? " hollow" : ""} ${className}`;
  if (c === 1) return <rect className={cls} x={x - r} y={y - r} width={2 * r} height={2 * r} />;
  if (c === 2) return <polygon className={cls} points={`${x},${y - r * 1.2} ${x + r * 1.1},${y + r * 0.8} ${x - r * 1.1},${y + r * 0.8}`} />;
  return <circle className={cls} cx={x} cy={y} r={r} />;
}

/** A labelled slider with its value next to it. */
export function Slider({ label, value, min, max, step, onChange, show }: { label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; show?: (v: number) => string }) {
  const id = useId();
  return (
    <div className="viz-slider">
      <label htmlFor={id}>{T(label)}</label>
      <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      <output htmlFor={id}>{show ? show(value) : value}</output>
    </div>
  );
}

/** A row of choices, one pressed at a time. */
export function Choice<V extends string>({ label, value, options, onChange }: { label: string; value: V; options: [V, string][]; onChange: (v: V) => void }) {
  return (
    <div className="viz-choice" role="group" aria-label={T(label)}>
      <span className="viz-choice-label">{T(label)}</span>
      {options.map(([v, text]) => (
        <button key={v} type="button" aria-pressed={value === v} onClick={() => onChange(v)}>
          {T(text)}
        </button>
      ))}
    </div>
  );
}

export function Controls({ children }: { children: ReactNode }) {
  return <div className="viz-controls">{children}</div>;
}

export function Btn({ children, onClick, primary = false, disabled = false }: { children: ReactNode; onClick: () => void; primary?: boolean; disabled?: boolean }) {
  return (
    <button type="button" className={`btn${primary ? " primary" : ""}`} onClick={onClick} disabled={disabled}>
      {TN(children)}
    </button>
  );
}

/** Live numbers under a figure, announced politely when they change. */
export function Readout({ children }: { children: ReactNode }) {
  return (
    <p className="viz-readout" aria-live="polite">
      {children}
    </p>
  );
}

/** A horizontal bar chart of labelled values in [0, max]. */
export function Bars({ items, max = 1, f = (v: number) => fmt(v, 2), label }: { items: { label: string; value: number; hi?: boolean }[]; max?: number; f?: (v: number) => string; label: string }) {
  return (
    <div className="viz-bars" role="img" aria-label={`${T(label)}: ${items.map((i) => `${T(i.label)} ${f(i.value)}`).join(", ")}`}>
      {items.map((i) => (
        <div key={i.label} className={`viz-bar${i.hi ? " hi" : ""}`} aria-hidden="true">
          <span className="viz-bar-label">{T(i.label)}</span>
          <span className="viz-bar-track">
            <span style={{ width: `${clamp(Math.abs(i.value) / max, 0, 1) * 100}%` }} className={i.value < 0 ? "neg" : ""} />
          </span>
          <span className="viz-bar-value">{f(i.value)}</span>
        </div>
      ))}
    </div>
  );
}

/** Polyline path through points. */
export const path = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("");

/** Contour-style heat map: a grid of cells coloured by value in [0, 1]. */
export function Heat({ s, n, f, x0, x1, y0, y1, className = "" }: { s: Scale; n: number; f: (x: number, y: number) => number; x0: number; x1: number; y0: number; y1: number; className?: string }) {
  const cells: ReactNode[] = [];
  const dx = (x1 - x0) / n;
  const dy = (y1 - y0) / n;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const x = x0 + (i + 0.5) * dx;
      const y = y0 + (j + 0.5) * dy;
      const v = clamp(f(x, y), 0, 1);
      cells.push(<rect key={`${i}-${j}`} x={s.x(x0 + i * dx)} y={s.y(y0 + (j + 1) * dy)} width={s.x(x0 + dx) - s.x(x0) + 0.5} height={s.y(y0) - s.y(y0 + dy) + 0.5} style={{ opacity: 0.08 + 0.5 * v }} />);
    }
  return (
    <g className={`heat ${className}`} aria-hidden="true">
      {cells}
    </g>
  );
}
