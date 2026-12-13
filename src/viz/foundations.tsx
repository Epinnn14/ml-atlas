// Visuals for Part 1, Foundations.
import { useMemo, useState } from "react";
import { Axes, Bars, Btn, clamp, Clip, Controls, Figure, fmt, linspace, Mark, path, Readout, rng, scale, Slider, Svg } from "./kit.tsx";

/** what-is-ml: the learning loop as a cycle you can step around. */
export function LearningLoop() {
  const steps = [
    ["Data", "Examples with the answers we want: inputs x and targets y."],
    ["Model", "A function with adjustable parameters that turns x into a prediction."],
    ["Prediction", "What the model says for each example, with the current parameters."],
    ["Loss", "One number that measures how wrong the predictions are."],
    ["Update", "Change the parameters a little in the direction that lowers the loss, then go round again."],
  ];
  const [at, setAt] = useState(0);
  const W = 520;
  const H = 250;
  const cx = W / 2;
  const cy = 125;
  const R = 92;
  const pos = steps.map((_, i) => {
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / steps.length;
    return [cx + R * 1.75 * Math.cos(a), cy + R * Math.sin(a)] as const;
  });
  return (
    <Figure title="The learning loop" caption="Training is this loop run thousands of times. Only the update step changes the model; everything else measures it.">
      <Svg s={{ W, H }} label={`The learning loop: ${steps.map((s) => s[0]).join(", then ")}, and back to data. Current step: ${steps[at][0]}.`}>
        <defs>
          <marker id="loop-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M0,0 L10,5 L0,10 z" className="arrow-head" />
          </marker>
        </defs>
        {pos.map(([x, y], i) => {
          const [x2, y2] = pos[(i + 1) % pos.length];
          const dx = x2 - x;
          const dy = y2 - y;
          const d = Math.hypot(dx, dy);
          return <line key={`l${i}`} className="flow" x1={x + (dx / d) * 48} y1={y + (dy / d) * 22} x2={x2 - (dx / d) * 52} y2={y2 - (dy / d) * 24} markerEnd="url(#loop-arrow)" />;
        })}
        {pos.map(([x, y], i) => (
          <g key={i} className={`node${i === at ? " on" : ""}`} onClick={() => setAt(i)}>
            <rect x={x - 46} y={y - 18} width="92" height="36" rx="18" />
            <text x={x} y={y + 5} textAnchor="middle">
              {steps[i][0]}
            </text>
          </g>
        ))}
      </Svg>
      <Controls>
        <Btn primary onClick={() => setAt((at + 1) % steps.length)}>
          Next step
        </Btn>
      </Controls>
      <Readout>
        <strong>{steps[at][0]}.</strong> {steps[at][1]}
      </Readout>
    </Figure>
  );
}

/** numpy-essentials: broadcasting two shapes into one. */
export function Broadcast() {
  const presets: [string, number[], number[]][] = [
    ["(3, 1) + (1, 4)", [3, 1], [1, 4]],
    ["(3, 4) + (4,)", [3, 4], [4]],
    ["(3, 4) + (3,)", [3, 4], [3]],
    ["(3, 4) + (3, 1)", [3, 4], [3, 1]],
    ["(2, 3) + ()", [2, 3], []],
  ];
  const [k, setK] = useState(0);
  const [, a, b] = presets[k];
  const n = Math.max(a.length, b.length);
  const A = [...Array(n - a.length).fill(1), ...a];
  const B = [...Array(n - b.length).fill(1), ...b];
  const bad = A.findIndex((v, i) => v !== B[i] && v !== 1 && B[i] !== 1);
  const out = A.map((v, i) => Math.max(v, B[i]));
  const grid = (shape: number[], full: number[], label: string, x: number) => {
    const rows = full.length === 2 ? full[0] : 1;
    const cols = full[full.length - 1] ?? 1;
    const rr = shape.length === 2 ? shape[0] : 1;
    const cc = shape[shape.length - 1] ?? 1;
    const cells = [];
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++) {
        const real = i < rr && j < cc;
        cells.push(<rect key={`${i}-${j}`} className={real ? "cell real" : "cell copy"} x={x + j * 22} y={40 + i * 22} width="20" height="20" />);
      }
    return (
      <g>
        <text x={x} y={26} className="small-label">
          {label}
        </text>
        {cells}
      </g>
    );
  };
  return (
    <Figure title="Broadcasting" caption="Shapes are lined up from the right. Each pair of sizes must be equal, or one of them must be 1, which is then stretched (the pale cells are copies, made without using memory).">
      <Controls>
        <label className="viz-select">
          Shapes{" "}
          <select value={k} onChange={(e) => setK(Number(e.target.value))}>
            {presets.map((p, i) => (
              <option key={i} value={i}>
                {p[0]}
              </option>
            ))}
          </select>
        </label>
      </Controls>
      <Svg s={{ W: 520, H: 150 }} label={bad >= 0 ? `Shapes ${A.join("×")} and ${B.join("×")} cannot be broadcast.` : `Result shape ${out.join("×")}.`}>
        {bad >= 0 ? (
          <>
            {grid(A, A, `a: (${a.join(", ")})`, 20)}
            {grid(B, B, `b: (${b.join(", ")})`, 230)}
          </>
        ) : (
          <>
            {grid(A, out, `a: (${a.join(", ")}) → (${out.join(", ")})`, 10)}
            {grid(B, out, `b: (${b.join(", ")}) → (${out.join(", ")})`, 190)}
            {grid(out, out, `a + b: (${out.join(", ")})`, 370)}
          </>
        )}
      </Svg>
      <Readout>
        {bad >= 0 ? (
          <span className="bad-text">
            Error: sizes {A[bad]} and {B[bad]} in axis {bad} differ and neither is 1.
          </span>
        ) : (
          <>Result shape ({out.join(", ")}).</>
        )}
      </Readout>
    </Figure>
  );
}

/** linear-algebra: a 2×2 matrix as a transformation of the plane. */
export function Matrix2D() {
  const [m, setM] = useState({ a: 1, b: 0.5, c: 0, d: 1 });
  const s = scale(-3, 3, -3, 3, 340, 340, { l: 10, r: 10, t: 10, b: 10 });
  const T = (x: number, y: number) => [m.a * x + m.b * y, m.c * x + m.d * y] as const;
  const det = m.a * m.d - m.b * m.c;
  const tr = m.a + m.d;
  const disc = tr * tr - 4 * det;
  const eig = disc >= 0 ? [(tr + Math.sqrt(disc)) / 2, (tr - Math.sqrt(disc)) / 2] : null;
  const eigvec = (l: number) => (Math.abs(m.b) > 1e-9 ? [m.b, l - m.a] : Math.abs(m.c) > 1e-9 ? [l - m.d, m.c] : l === m.a ? [1, 0] : [0, 1]);
  const lines = [];
  for (let k = -3; k <= 3; k++) {
    lines.push(path(linspace(-3, 3, 2).map((t) => T(k, t)).map(([x, y]) => [s.x(x), s.y(y)])));
    lines.push(path(linspace(-3, 3, 2).map((t) => T(t, k)).map(([x, y]) => [s.x(x), s.y(y)])));
  }
  const sq = [T(0, 0), T(1, 0), T(1, 1), T(0, 1)].map(([x, y]) => `${s.x(x)},${s.y(y)}`).join(" ");
  const set = (k: keyof typeof m) => (v: number) => setM({ ...m, [k]: v });
  return (
    <Figure title="A matrix moves every point of the plane" caption="The columns of the matrix are where the basis vectors land. The shaded square shows how areas scale: its area is |det|, and a negative determinant flips the plane over. Dashed lines are eigenvector directions, the lines the matrix only stretches.">
      <div className="viz-split">
        <Svg s={s} label={`Matrix [[${m.a}, ${m.b}], [${m.c}, ${m.d}]], determinant ${fmt(det)}.`}>
          <g className="grid-faint">
            {linspace(-3, 3, 7).map((k) => (
              <g key={k}>
                <line x1={s.x(k)} y1={s.y(-3)} x2={s.x(k)} y2={s.y(3)} />
                <line x1={s.x(-3)} y1={s.y(k)} x2={s.x(3)} y2={s.y(k)} />
              </g>
            ))}
          </g>
          <Clip s={s}>
          <polygon className="area" points={sq} />
          <g className="grid-moved">
            {lines.map((d, i) => (
              <path key={i} d={d} />
            ))}
          </g>
          {eig &&
            eig.map((l, i) => {
              const [vx, vy] = eigvec(l);
              const n = Math.hypot(vx, vy) || 1;
              return <line key={i} className="eig" x1={s.x((-3 * vx) / n)} y1={s.y((-3 * vy) / n)} x2={s.x((3 * vx) / n)} y2={s.y((3 * vy) / n)} />;
            })}
          <line className="vec c0" x1={s.x(0)} y1={s.y(0)} x2={s.x(m.a)} y2={s.y(m.c)} />
          <line className="vec c1" x1={s.x(0)} y1={s.y(0)} x2={s.x(m.b)} y2={s.y(m.d)} />
          </Clip>
        </Svg>
        <div>
          <Slider label="a" value={m.a} min={-2} max={2} step={0.1} onChange={set("a")} />
          <Slider label="b" value={m.b} min={-2} max={2} step={0.1} onChange={set("b")} />
          <Slider label="c" value={m.c} min={-2} max={2} step={0.1} onChange={set("c")} />
          <Slider label="d" value={m.d} min={-2} max={2} step={0.1} onChange={set("d")} />
          <Readout>
            det = {fmt(det)} · eigenvalues {eig ? eig.map((v) => fmt(v)).join(", ") : "complex (a rotation)"}
          </Readout>
          <Controls>
            <Btn onClick={() => setM({ a: 0, b: -1, c: 1, d: 0 })}>Rotate 90°</Btn>
            <Btn onClick={() => setM({ a: 1, b: 1, c: 0, d: 1 })}>Shear</Btn>
            <Btn onClick={() => setM({ a: 1, b: 2, c: 0.5, d: 1 })}>Singular</Btn>
          </Controls>
        </div>
      </div>
    </Figure>
  );
}

/** calculus-gradients: the gradient of a 2D function, at a point you move. */
export function GradientField() {
  const f = (x: number, y: number) => 0.5 * x * x + 1.5 * y * y + 0.6 * Math.sin(2 * x);
  const g = (x: number, y: number) => [x + 1.2 * Math.cos(2 * x), 3 * y] as const;
  const [p, setP] = useState({ x: 1.6, y: 1.1 });
  const s = scale(-3, 3, -2, 2, 480, 320);
  const levels = [0.25, 0.75, 1.5, 2.5, 4, 6];
  // contour points by marching over a grid (a light dotted rendering is enough to read the shape)
  const dots = useMemo(() => {
    const out: [number, number, number][] = [];
    for (let i = 0; i <= 150; i++)
      for (let j = 0; j <= 100; j++) {
        const x = -3 + (6 * i) / 150;
        const y = -2 + (4 * j) / 100;
        const v = f(x, y);
        const k = levels.findIndex((l) => Math.abs(v - l) < 0.035 * (1 + l));
        if (k >= 0) out.push([x, y, k]);
      }
    return out;
  }, []);
  const [gx, gy] = g(p.x, p.y);
  const len = Math.hypot(gx, gy);
  const k = 0.35;
  return (
    <Figure title="The gradient points uphill" caption="Click anywhere to move the point. The arrow is the gradient: it is perpendicular to the contour line through the point, and its length is the steepness. Gradient descent walks the other way.">
      <Svg s={s} label={`Point (${fmt(p.x)}, ${fmt(p.y)}), gradient (${fmt(gx)}, ${fmt(gy)}).`} onPointer={(x, y) => setP({ x: clamp(s.ix(x), -3, 3), y: clamp(s.iy(y), -2, 2) })}>
        <Axes s={s} xs={[-2, 0, 2]} ys={[-2, 0, 2]} xl="w₁" yl="w₂" />
        <g className="contour">
          {dots.map(([x, y, k2], i) => (
            <circle key={i} cx={s.x(x)} cy={s.y(y)} r={0.9} style={{ opacity: 0.35 + k2 * 0.1 }} />
          ))}
        </g>
        <line className="vec c0" x1={s.x(p.x)} y1={s.y(p.y)} x2={s.x(p.x + k * gx)} y2={s.y(p.y + k * gy)} />
        <line className="vec c1 dashed" x1={s.x(p.x)} y1={s.y(p.y)} x2={s.x(p.x - k * gx)} y2={s.y(p.y - k * gy)} />
        <Mark x={s.x(p.x)} y={s.y(p.y)} r={6} />
      </Svg>
      <Controls>
        <Slider label="w₁" value={p.x} min={-3} max={3} step={0.05} onChange={(x) => setP({ ...p, x })} show={(v) => fmt(v)} />
        <Slider label="w₂" value={p.y} min={-2} max={2} step={0.05} onChange={(y) => setP({ ...p, y })} show={(v) => fmt(v)} />
      </Controls>
      <Readout>
        f = {fmt(f(p.x, p.y))} · ∇f = ({fmt(gx)}, {fmt(gy)}) · steepness |∇f| = {fmt(len)}
      </Readout>
    </Figure>
  );
}

/** probability: Bayes' rule as counts of people. */
export function BayesGrid() {
  const [prior, setPrior] = useState(0.01);
  const [sens, setSens] = useState(0.9);
  const [fpr, setFpr] = useState(0.05);
  const N = 1000;
  const sick = Math.round(prior * N);
  const tp = Math.round(sick * sens);
  const fp = Math.round((N - sick) * fpr);
  const post = tp + fp ? tp / (tp + fp) : 0;
  const cells = [];
  for (let i = 0; i < N; i++) {
    const isSick = i < sick;
    const pos = isSick ? i < tp : i - sick < fp;
    const x = 8 + (i % 50) * 10;
    const y = 8 + Math.floor(i / 50) * 10;
    cells.push(<rect key={i} x={x} y={y} width="8" height="8" className={`person${isSick ? " sick" : ""}${pos ? " pos" : ""}`} />);
  }
  return (
    <Figure title="Bayes' rule with 1,000 people" caption="Filled squares tested positive; dark ones are actually ill. When the illness is rare, most positives come from the many healthy people, so P(ill | positive) is far below the test's accuracy.">
      <Svg s={{ W: 516, H: 212 }} label={`${sick} ill, ${tp} true positives, ${fp} false positives; P(ill given positive) = ${fmt(post * 100, 1)}%.`}>
        {cells}
      </Svg>
      <Controls>
        <Slider label="P(ill)" value={prior} min={0.001} max={0.3} step={0.001} onChange={setPrior} show={(v) => `${fmt(v * 100, 1)}%`} />
        <Slider label="P(positive | ill)" value={sens} min={0.5} max={1} step={0.01} onChange={setSens} show={(v) => `${fmt(v * 100, 0)}%`} />
        <Slider label="P(positive | healthy)" value={fpr} min={0} max={0.3} step={0.005} onChange={setFpr} show={(v) => `${fmt(v * 100, 1)}%`} />
      </Controls>
      <Readout>
        {tp} true positives and {fp} false positives, so P(ill | positive) = {tp} / {tp + fp} = <strong>{fmt(post * 100, 1)}%</strong>
      </Readout>
    </Figure>
  );
}

/** statistics-estimation: sample means pile up into a bell curve. */
export function SampleMeans() {
  const [n, setN] = useState(5);
  // a skewed population: exponential with mean 1
  const sampleMeans = (k: number, size: number, sd: number) => {
    const r = rng(sd);
    return Array.from({ length: k }, () => {
      let sum = 0;
      for (let j = 0; j < size; j++) sum += -Math.log(1 - r.next());
      return sum / size;
    });
  };
  const [means, setMeans] = useState<number[]>(() => sampleMeans(200, 5, 6));
  const [seed, setSeed] = useState(7);
  const draw = (k: number) => {
    const add = sampleMeans(k, n, seed);
    setSeed(seed + 1);
    setMeans((m) => [...m, ...add]);
  };
  const bins = 30;
  const lo = 0;
  const hi = 3;
  const counts = Array(bins).fill(0);
  for (const m of means) counts[clamp(Math.floor(((m - lo) / (hi - lo)) * bins), 0, bins - 1)]++;
  const top = Math.max(1, ...counts);
  const s = scale(lo, hi, 0, top, 480, 240);
  const avg = means.reduce((a, b) => a + b, 0) / (means.length || 1);
  const sd = Math.sqrt(means.reduce((a, b) => a + (b - avg) ** 2, 0) / (means.length || 1));
  return (
    <Figure title="The central limit theorem" caption="Each bar counts averages of n draws from a skewed population (mean 1). The averages centre on the true mean, spread like 1/√n, and look more and more like a normal curve as n grows.">
      <Svg s={s} label={`${means.length} sample means of size ${n}; average ${fmt(avg)}, spread ${fmt(sd)}.`}>
        <Axes s={s} xs={[0, 1, 2, 3]} xl="sample mean" />
        {counts.map((c, i) => (
          <rect key={i} className="bar" x={s.x(lo + (i * (hi - lo)) / bins) + 1} y={s.y(c)} width={s.x((hi - lo) / bins) - s.x(0) - 2} height={s.y(0) - s.y(c)} />
        ))}
        <line className="ref" x1={s.x(1)} y1={s.y(0)} x2={s.x(1)} y2={s.y(top)} />
      </Svg>
      <Controls>
        <Slider
          label="n per sample"
          value={n}
          min={1}
          max={50}
          step={1}
          onChange={(v) => {
            setN(v);
            setMeans([]);
          }}
        />
        <Btn primary onClick={() => draw(200)}>
          Draw 200 samples
        </Btn>
        <Btn onClick={() => setMeans([])}>Clear</Btn>
      </Controls>
      <Readout>
        {means.length} means · average {fmt(avg)} · spread {fmt(sd)} (theory: 1/√n = {fmt(1 / Math.sqrt(n))})
      </Readout>
    </Figure>
  );
}

/** gradient-descent: steps on a long narrow valley. */
export function GDValley() {
  const A = 1;
  const B = 8; // curvatures: a long narrow bowl f = (A x² + B y²) / 2
  const f = (x: number, y: number) => (A * x * x + B * y * y) / 2;
  const [lr, setLr] = useState(0.1);
  const [mom, setMom] = useState(0);
  const run = useMemo(() => {
    let x = -2.6;
    let y = 1.2;
    let vx = 0;
    let vy = 0;
    const pts: [number, number][] = [[x, y]];
    for (let i = 0; i < 60; i++) {
      vx = mom * vx - lr * A * x;
      vy = mom * vy - lr * B * y;
      x += vx;
      y += vy;
      if (Math.abs(x) > 50 || Math.abs(y) > 50) break;
      pts.push([x, y]);
    }
    return pts;
  }, [lr, mom]);
  const [shown, setShown] = useState(60);
  const s = scale(-3, 3, -1.6, 1.6, 480, 260);
  const pts = run.slice(0, shown + 1);
  const last = pts[pts.length - 1];
  const diverged = run.length < 61;
  return (
    <Figure title="Gradient descent in a narrow valley" caption="The bowl is eight times steeper across than along. A large learning rate zig-zags across the valley and can blow up (above 2/8 = 0.25); a small one crawls. Momentum keeps the useful direction and damps the zig-zag.">
      <Svg s={s} label={`Learning rate ${lr}, momentum ${mom}; after ${pts.length - 1} steps the loss is ${fmt(f(last[0], last[1]), 3)}.`}>
        <g className="ellipses">
          {[0.1, 0.5, 1.2, 2.2, 3.6, 5.5].map((c) => (
            <ellipse key={c} cx={s.x(0)} cy={s.y(0)} rx={s.x(Math.sqrt((2 * c) / A)) - s.x(0)} ry={s.y(0) - s.y(Math.sqrt((2 * c) / B))} />
          ))}
        </g>
        <path className="trail" d={path(pts.map(([x, y]) => [s.x(clamp(x, -3, 3)), s.y(clamp(y, -1.6, 1.6))]))} />
        {pts.map(([x, y], i) => (
          <circle key={i} className="trail-dot" cx={s.x(clamp(x, -3, 3))} cy={s.y(clamp(y, -1.6, 1.6))} r={i === pts.length - 1 ? 5 : 2.5} />
        ))}
        <Mark x={s.x(0)} y={s.y(0)} c={2} r={6} hollow />
      </Svg>
      <Controls>
        <Slider label="learning rate" value={lr} min={0.01} max={0.27} step={0.01} onChange={setLr} />
        <Slider label="momentum" value={mom} min={0} max={0.95} step={0.05} onChange={setMom} />
        <Slider label="steps shown" value={shown} min={0} max={60} step={1} onChange={setShown} />
      </Controls>
      <Readout>
        {diverged ? <span className="bad-text">Diverged: each step overshoots further. </span> : null}
        step {pts.length - 1} · loss {fmt(f(last[0], last[1]), 4)}
      </Readout>
    </Figure>
  );
}

/** data-preprocessing: what scaling does to two features on different scales. */
export function Scaling() {
  const data = useMemo(() => {
    const r = rng(3);
    return Array.from({ length: 40 }, () => {
      const age = 20 + 45 * r.next();
      return [age, 900 * age + 8000 + 9000 * r.normal()] as const; // age in years, income in dollars
    });
  }, []);
  const [mode, setMode] = useState<"raw" | "minmax" | "standard">("raw");
  const col = (k: 0 | 1) => data.map((d) => d[k]);
  const stats = (v: number[]) => {
    const mean = v.reduce((a, b) => a + b, 0) / v.length;
    const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length);
    return { mean, sd, min: Math.min(...v), max: Math.max(...v) };
  };
  const sa = stats(col(0));
  const sb = stats(col(1));
  const tf = (v: number, st: ReturnType<typeof stats>) => (mode === "raw" ? v : mode === "minmax" ? (v - st.min) / (st.max - st.min) : (v - st.mean) / st.sd);
  const pts = data.map(([a, b]) => [tf(a, sa), tf(b, sb)] as const);
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  // draw on equal scales so the distortion of raw units is visible
  const lo = Math.min(...xs, ...ys);
  const hi = Math.max(...xs, ...ys);
  const pad = (hi - lo) * 0.05 || 1;
  const s = scale(lo - pad, hi + pad, lo - pad, hi + pad, 300, 300, { l: 50, r: 10, t: 10, b: 30 });
  return (
    <Figure title="Two features on one scale" caption="Both axes use the same units, as distance-based models (k-NN, k-means, SVMs) and gradient descent effectively do. In raw units income dwarfs age, so age barely matters; after scaling both features count.">
      <div className="viz-split">
        <Svg s={s} label={`${mode} features: age from ${fmt(Math.min(...xs))} to ${fmt(Math.max(...xs))}, income from ${fmt(Math.min(...ys))} to ${fmt(Math.max(...ys))}.`}>
          <Axes s={s} xl="age" yl="income" />
          {pts.map(([x, y], i) => (
            <Mark key={i} x={s.x(x)} y={s.y(y)} r={3.5} />
          ))}
        </Svg>
        <div>
          <div className="viz-choice" role="group" aria-label="Scaling">
            {(
              [
                ["raw", "Raw units"],
                ["minmax", "Min-max to [0, 1]"],
                ["standard", "Standardise (z-score)"],
              ] as const
            ).map(([v, t]) => (
              <button key={v} type="button" aria-pressed={mode === v} onClick={() => setMode(v)}>
                {t}
              </button>
            ))}
          </div>
          <Readout>
            age: {fmt(Math.min(...xs))} to {fmt(Math.max(...xs))}
            <br />
            income: {fmt(Math.min(...ys))} to {fmt(Math.max(...ys))}
          </Readout>
        </div>
      </div>
    </Figure>
  );
}

/** information-theory: entropy and cross-entropy of a coin. */
export function Entropy() {
  const [p, setP] = useState(0.5);
  const [q, setQ] = useState(0.7);
  const H = (x: number) => (x <= 0 || x >= 1 ? 0 : -(x * Math.log2(x) + (1 - x) * Math.log2(1 - x)));
  const CE = -(p * Math.log2(Math.max(q, 1e-9)) + (1 - p) * Math.log2(Math.max(1 - q, 1e-9)));
  const s = scale(0, 1, 0, 1.05, 480, 240);
  const curve = linspace(0.001, 0.999, 100).map((x) => [s.x(x), s.y(H(x))] as [number, number]);
  return (
    <Figure title="Entropy and cross-entropy" caption="Entropy is the average surprise of the true coin p; it peaks at 1 bit for a fair coin. Cross-entropy is the average surprise when you predict q instead. It is never below the entropy, and the gap (the KL divergence) is zero only when q = p.">
      <Svg s={s} label={`True p = ${fmt(p)}, entropy ${fmt(H(p), 3)} bits; predicted q = ${fmt(q)}, cross-entropy ${fmt(CE, 3)} bits.`}>
        <Axes s={s} xs={[0, 0.5, 1]} ys={[0, 0.5, 1]} xl="p (chance of heads)" yl="bits" />
        <path className="curve" d={path(curve)} />
        <line className="ref" x1={s.x(p)} y1={s.y(0)} x2={s.x(p)} y2={s.y(H(p))} />
        <Mark x={s.x(p)} y={s.y(H(p))} r={6} />
      </Svg>
      <Controls>
        <Slider label="true p" value={p} min={0.01} max={0.99} step={0.01} onChange={setP} />
        <Slider label="predicted q" value={q} min={0.01} max={0.99} step={0.01} onChange={setQ} />
      </Controls>
      <Bars
        label="Information in bits"
        max={Math.max(2, CE)}
        f={(v) => `${fmt(v, 3)} bits`}
        items={[
          { label: "entropy H(p)", value: H(p) },
          { label: "cross-entropy H(p, q)", value: CE, hi: true },
          { label: "KL(p ‖ q)", value: CE - H(p) },
        ]}
      />
    </Figure>
  );
}
