// Visuals for Part 4, Deep learning.
import { useMemo, useState } from "react";
import { Axes, Bars, Btn, clamp, Controls, Figure, fmt, linspace, Mark, path, Readout, rng, scale, sigmoid, Slider, Svg } from "./kit.tsx";

/** perceptron: the update rule, one mistake at a time. */
export function Perceptron() {
  const data = useMemo(() => {
    const r = rng(19);
    return Array.from({ length: 30 }, (_, i) => {
      const c = i % 2;
      return { x: (c ? 1.2 : -1.2) + 0.8 * r.normal(), y: (c ? 0.8 : -0.8) + 0.8 * r.normal(), t: c ? 1 : -1 };
    });
  }, []);
  const [w, setW] = useState({ a: -0.5, b: 1, c: 0.3, steps: 0, last: -1 });
  const wrong = data.map((d, i) => ({ i, m: d.t * (w.a * d.x + w.b * d.y + w.c) <= 0 })).filter((x) => x.m);
  const step = () => {
    if (!wrong.length) return;
    const i = wrong[0].i;
    const d = data[i];
    setW({ a: w.a + d.t * d.x, b: w.b + d.t * d.y, c: w.c + d.t, steps: w.steps + 1, last: i });
  };
  const s = scale(-3.5, 3.5, -3, 3, 480, 300);
  const line = Math.abs(w.b) > 1e-6 ? [-3.5, 3.5].map((x) => [s.x(x), s.y(-(w.a * x + w.c) / w.b)]) : [[s.x(-w.c / w.a), s.y(-3)], [s.x(-w.c / w.a), s.y(3)]];
  return (
    <Figure title="The perceptron learns from its mistakes" caption="Take a misclassified point (ringed) and add it to the weights, times its label. The line turns towards getting that point right. If the classes can be split by a line, this always finishes; if not, it never settles.">
      <Svg s={s} label={`After ${w.steps} updates, ${wrong.length} points are misclassified.`}>
        <defs>
          <clipPath id="pc-clip">
            <rect x={s.m.l} y={s.m.t} width={s.W - s.m.l - s.m.r} height={s.H - s.m.t - s.m.b} />
          </clipPath>
        </defs>
        <line className="split" clipPath="url(#pc-clip)" x1={line[0][0]} y1={line[0][1]} x2={line[1][0]} y2={line[1][1]} />
        {data.map((d, i) => (
          <Mark key={i} x={s.x(d.x)} y={s.y(d.y)} c={d.t > 0 ? 1 : 0} />
        ))}
        {wrong.slice(0, 1).map(({ i }) => (
          <circle key="next" className="ring" cx={s.x(data[i].x)} cy={s.y(data[i].y)} r={9} />
        ))}
      </Svg>
      <Controls>
        <Btn primary onClick={step} disabled={!wrong.length}>
          Fix one mistake
        </Btn>
        <Btn onClick={() => setW({ a: -0.5, b: 1, c: 0.3, steps: 0, last: -1 })}>Start again</Btn>
      </Controls>
      <Readout>
        updates {w.steps} · mistakes left {wrong.length} · w = ({fmt(w.a)}, {fmt(w.b)}), b = {fmt(w.c)}
      </Readout>
    </Figure>
  );
}

/** neural-networks: a tiny network learns XOR, which no single line can. */
export function XorNet() {
  const H = 4;
  const data = [
    [0, 0, 0],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
  ];
  const init = (seed: number) => {
    const r = rng(seed);
    return { W1: Array.from({ length: H }, () => [r.normal(), r.normal()]), b1: Array.from({ length: H }, () => 0.1 * r.normal()), W2: Array.from({ length: H }, () => r.normal()), b2: 0, epochs: 0 };
  };
  const [net, setNet] = useState(() => init(3));
  const [seed, setSeed] = useState(3);
  const fwd = (n: typeof net, x: number, y: number) => {
    const h = n.W1.map((w, j) => Math.tanh(w[0] * x + w[1] * y + n.b1[j]));
    return { h, p: sigmoid(h.reduce((s, v, j) => s + v * n.W2[j], n.b2)) };
  };
  const loss = data.reduce((s, [x, y, t]) => {
    const p = clamp(fwd(net, x, y).p, 1e-7, 1 - 1e-7);
    return s - (t * Math.log(p) + (1 - t) * Math.log(1 - p));
  }, 0) / 4;
  const train = (k: number) => {
    const n = { W1: net.W1.map((r) => [...r]), b1: [...net.b1], W2: [...net.W2], b2: net.b2, epochs: net.epochs + k };
    const lr = 0.5;
    for (let e = 0; e < k; e++)
      for (const [x, y, t] of data) {
        const { h, p } = fwd(n, x, y);
        const d = p - t; // dL/dz for sigmoid + cross-entropy
        for (let j = 0; j < H; j++) {
          const dh = d * n.W2[j] * (1 - h[j] * h[j]);
          n.W2[j] -= lr * d * h[j];
          n.W1[j][0] -= lr * dh * x;
          n.W1[j][1] -= lr * dh * y;
          n.b1[j] -= lr * dh;
        }
        n.b2 -= lr * d;
      }
    setNet(n);
  };
  const s = scale(-0.3, 1.3, -0.3, 1.3, 300, 300, { l: 30, r: 10, t: 10, b: 30 });
  const cells = [];
  const N = 26;
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      const x = -0.3 + ((i + 0.5) * 1.6) / N;
      const y = -0.3 + ((j + 0.5) * 1.6) / N;
      const p = fwd(net, x, y).p;
      cells.push(<rect key={`${i}-${j}`} className={p >= 0.5 ? "region c1" : "region c0"} style={{ opacity: 0.06 + 0.45 * Math.abs(p - 0.5) * 2 }} x={s.x(-0.3 + (i * 1.6) / N)} y={s.y(-0.3 + ((j + 1) * 1.6) / N)} width={s.x(1.6 / N) - s.x(0) + 0.5} height={s.y(0) - s.y(1.6 / N) + 0.5} />);
    }
  return (
    <Figure title="A hidden layer bends the boundary" caption="XOR: the output is 1 when exactly one input is 1. No straight line separates the squares from the circles. A network with one hidden layer of four tanh units learns a curved boundary by backpropagation; press train and watch it form.">
      <div className="viz-split">
        <Svg s={s} label={`After ${net.epochs} epochs the loss is ${fmt(loss, 3)}.`}>
          <g aria-hidden="true">{cells}</g>
          <Axes s={s} xs={[0, 1]} ys={[0, 1]} xl="x₁" yl="x₂" />
          {data.map(([x, y, t], i) => (
            <Mark key={i} x={s.x(x)} y={s.y(y)} c={t} r={8} />
          ))}
        </Svg>
        <div>
          <Controls>
            <Btn primary onClick={() => train(50)}>
              Train 50 epochs
            </Btn>
            <Btn
              onClick={() => {
                setSeed(seed + 1);
                setNet(init(seed + 1));
              }}
            >
              New random weights
            </Btn>
          </Controls>
          <Bars label="Predictions" items={data.map(([x, y, t]) => ({ label: `${x} xor ${y} = ${t}`, value: fwd(net, x, y).p, hi: (fwd(net, x, y).p >= 0.5 ? 1 : 0) === t }))} f={(v) => fmt(v, 2)} />
          <Readout>
            epoch {net.epochs} · loss {fmt(loss, 3)}
          </Readout>
        </div>
      </div>
    </Figure>
  );
}

/** autograd: forward values and backward gradients on a small graph. */
export function CompGraph() {
  const [x, setX] = useState(2);
  const [y, setY] = useState(-1);
  const [z, setZ] = useState(3);
  // f = (x * y + z) * z, computed node by node
  const a = x * y;
  const b = a + z;
  const f = b * z;
  const df = 1;
  const db = z * df;
  const dz = b * df + db; // z is used twice: the gradients add up
  const da = db;
  const dx = y * da;
  const dy = x * da;
  const nodes: [string, number, number, number, number][] = [
    ["x", 40, 50, x, dx],
    ["y", 40, 150, y, dy],
    ["z", 40, 250, z, dz],
    ["a = x·y", 210, 100, a, da],
    ["b = a + z", 360, 160, b, db],
    ["f = b·z", 500, 200, f, df],
  ];
  const edges = [
    [0, 3],
    [1, 3],
    [3, 4],
    [2, 4],
    [4, 5],
    [2, 5],
  ];
  return (
    <Figure title="Backpropagation on a graph" caption="Forward (top number): each node computes its value from its inputs. Backward (bottom number, in blue): each node receives ∂f/∂node from the nodes it feeds, multiplied by its local derivative. z feeds two nodes, so its two gradient contributions are added.">
      <Svg s={{ W: 580, H: 300 }} label={`f = ${fmt(f)}; gradients: df/dx = ${fmt(dx)}, df/dy = ${fmt(dy)}, df/dz = ${fmt(dz)}.`}>
        {edges.map(([i, j], k) => (
          <line key={k} className="flow" x1={nodes[i][1] + 40} y1={nodes[i][2]} x2={nodes[j][1] - 40} y2={nodes[j][2]} />
        ))}
        {nodes.map(([name, cx, cy, v, g]) => (
          <g key={name} className="node">
            <rect x={cx - 48} y={cy - 30} width="96" height="60" rx="10" />
            <text x={cx} y={cy - 10} textAnchor="middle" className="small-label">
              {name}
            </text>
            <text x={cx} y={cy + 8} textAnchor="middle">
              {fmt(v)}
            </text>
            <text x={cx} y={cy + 24} textAnchor="middle" className="grad">
              ∂ {fmt(g)}
            </text>
          </g>
        ))}
      </Svg>
      <Controls>
        <Slider label="x" value={x} min={-3} max={3} step={0.5} onChange={setX} />
        <Slider label="y" value={y} min={-3} max={3} step={0.5} onChange={setY} />
        <Slider label="z" value={z} min={-3} max={3} step={0.5} onChange={setZ} />
      </Controls>
      <Readout>
        f = (x·y + z)·z = {fmt(f)} · ∂f/∂x = {fmt(dx)} · ∂f/∂y = {fmt(dy)} · ∂f/∂z = {fmt(dz)}
      </Readout>
    </Figure>
  );
}

/** optimizers: SGD, momentum and Adam on the same valley. */
export function Optimizers() {
  // a rotated narrow valley with a gentle slope along it
  const f = (x: number, y: number) => {
    const u = 0.8 * x + 0.6 * y;
    const v = -0.6 * x + 0.8 * y;
    return 0.05 * u * u + 2 * v * v;
  };
  const grad = (x: number, y: number) => {
    const u = 0.8 * x + 0.6 * y;
    const v = -0.6 * x + 0.8 * y;
    const gu = 0.1 * u;
    const gv = 4 * v;
    return [0.8 * gu - 0.6 * gv, 0.6 * gu + 0.8 * gv];
  };
  const [steps, setSteps] = useState(10);
  const [lr, setLr] = useState(0.2);
  const runs = useMemo(() => {
    const start = [-3.5, -1.5];
    const out: Record<string, [number, number][]> = {};
    for (const kind of ["SGD", "Momentum", "Adam"]) {
      let [x, y] = start;
      let vx = 0, vy = 0, mx = 0, my = 0, sx = 0, sy = 0;
      const pts: [number, number][] = [[x, y]];
      for (let t = 1; t <= 80; t++) {
        const [gx, gy] = grad(x, y);
        if (kind === "SGD") {
          x -= lr * gx;
          y -= lr * gy;
        } else if (kind === "Momentum") {
          vx = 0.9 * vx + gx;
          vy = 0.9 * vy + gy;
          x -= lr * vx;
          y -= lr * vy;
        } else {
          mx = 0.9 * mx + 0.1 * gx;
          my = 0.9 * my + 0.1 * gy;
          sx = 0.999 * sx + 0.001 * gx * gx;
          sy = 0.999 * sy + 0.001 * gy * gy;
          const a = lr * 0.5 * Math.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t);
          x -= (a * mx) / (Math.sqrt(sx) + 1e-8);
          y -= (a * my) / (Math.sqrt(sy) + 1e-8);
        }
        pts.push([clamp(x, -9, 9), clamp(y, -9, 9)]);
      }
      out[kind] = pts;
    }
    return out;
  }, [lr]);
  const s = scale(-4, 4, -2.5, 2.5, 480, 300);
  return (
    <Figure title="Three optimisers, one valley" caption="The valley is steep across and nearly flat along. Plain gradient descent bounces across it and creeps along it. Momentum builds up speed along the floor. Adam scales each direction by its recent gradient size, so both directions move at a similar pace.">
      <Svg s={s} label={`After ${steps} steps: ${Object.entries(runs).map(([k, p]) => `${k} loss ${fmt(f(...p[steps]), 3)}`).join(", ")}.`}>
        <g className="ellipses">
          {[0.05, 0.2, 0.5, 1, 2, 4].map((c) => (
            <ellipse key={c} cx={s.x(0)} cy={s.y(0)} rx={s.x(Math.sqrt(c / 0.05)) - s.x(0)} ry={s.y(0) - s.y(Math.sqrt(c / 2))} transform={`rotate(${(-Math.atan2(0.6, 0.8) * 180) / Math.PI} ${s.x(0)} ${s.y(0)})`} />
          ))}
        </g>
        {Object.entries(runs).map(([k, pts], i) => (
          <g key={k}>
            <path className={`trail c${i}`} d={path(pts.slice(0, steps + 1).map(([x, y]) => [s.x(clamp(x, -4, 4)), s.y(clamp(y, -2.5, 2.5))]))} />
            <Mark x={s.x(clamp(pts[steps][0], -4, 4))} y={s.y(clamp(pts[steps][1], -2.5, 2.5))} c={i} r={5.5} />
          </g>
        ))}
      </Svg>
      <Controls>
        <Btn primary onClick={() => setSteps(Math.min(80, steps + 5))}>
          5 more steps
        </Btn>
        <Btn onClick={() => setSteps(0)}>Start again</Btn>
        <Slider label="learning rate" value={lr} min={0.05} max={0.45} step={0.05} onChange={setLr} />
      </Controls>
      <Readout>
        step {steps} · {Object.entries(runs).map(([k, p], i) => `${["○", "□", "△"][i]} ${k} ${fmt(f(...p[steps]), 3)}`).join(" · ")}
      </Readout>
    </Figure>
  );
}

/** initialization-normalization: activations through ten layers for different weight scales. */
export function InitDepth() {
  const [gain, setGain] = useState(1);
  const [act, setAct] = useState<"tanh" | "relu">("tanh");
  const stats = useMemo(() => {
    const r = rng(29);
    const width = 64;
    let h = Array.from({ length: 200 }, () => Array.from({ length: width }, () => r.normal()));
    const out: number[] = [];
    for (let layer = 0; layer < 10; layer++) {
      const std = (gain * (act === "relu" ? Math.sqrt(2) : 1)) / Math.sqrt(width);
      const W = Array.from({ length: width }, () => Array.from({ length: width }, () => std * r.normal()));
      h = h.map((row) => W.map((col) => {
        const z = col.reduce((s, w, i) => s + w * row[i], 0);
        return act === "tanh" ? Math.tanh(z) : Math.max(0, z);
      }));
      const flat = h.flat();
      const m = flat.reduce((a, b) => a + b, 0) / flat.length;
      out.push(Math.sqrt(flat.reduce((a, b) => a + (b - m) ** 2, 0) / flat.length));
    }
    return out;
  }, [gain, act]);
  const top = Math.max(1, ...stats);
  const s = scale(0.5, 10.5, 0, top * 1.1, 480, 240);
  return (
    <Figure title="Activations through ten layers" caption="Each bar is the spread of the activations after one layer. Weights drawn too small shrink the signal layer after layer (vanishing); too large and tanh saturates or ReLU explodes. Xavier (gain 1 for tanh) and He (√2 for ReLU, built in here) keep it steady.">
      <Svg s={s} label={`Gain ${gain}, ${act}: spread goes from ${fmt(stats[0], 3)} to ${fmt(stats[9], 3)}.`}>
        <Axes s={s} xs={[1, 5, 10]} xl="layer" yl="spread" fy={(v) => fmt(v, 1)} ys={[0, top / 2, top].map((v) => Number(v.toFixed(2)))} />
        {stats.map((v, i) => (
          <rect key={i} className="bar" x={s.x(i + 0.65)} y={s.y(v)} width={s.x(1) - s.x(0.3)} height={s.y(0) - s.y(v)} />
        ))}
      </Svg>
      <Controls>
        <Slider label="weight scale (gain)" value={gain} min={0.3} max={2} step={0.05} onChange={setGain} />
        <div className="viz-choice" role="group" aria-label="Activation">
          <button type="button" aria-pressed={act === "tanh"} onClick={() => setAct("tanh")}>
            tanh
          </button>
          <button type="button" aria-pressed={act === "relu"} onClick={() => setAct("relu")}>
            ReLU
          </button>
        </div>
      </Controls>
      <Readout>
        layer 1 spread {fmt(stats[0], 3)} · layer 10 spread {fmt(stats[9], 3)}
      </Readout>
    </Figure>
  );
}

/** regularization-dl: dropout switches units off at random during training. */
export function Dropout() {
  const [p, setP] = useState(0.5);
  const [seed, setSeed] = useState(1);
  const layers = [4, 6, 6, 2];
  const r = rng(seed);
  const on = layers.map((n, li) => Array.from({ length: n }, () => li === 0 || li === layers.length - 1 || r.next() >= p));
  const W = 520;
  const H = 240;
  const pos = layers.map((n, li) => Array.from({ length: n }, (_, j) => [70 + li * 125, H / 2 + (j - (n - 1) / 2) * 34] as const));
  const kept = on.slice(1, -1).flat().filter(Boolean).length;
  return (
    <Figure title="Dropout" caption="During training each hidden unit is switched off with probability p for every example, and the survivors are scaled up by 1/(1 − p). No unit can rely on a particular partner, so the network learns redundant features: in effect a large ensemble of thinned networks. At test time every unit is on.">
      <Svg s={{ W, H }} label={`Dropout ${fmt(p * 100, 0)}%: ${kept} of 12 hidden units kept for this example.`}>
        {pos.slice(0, -1).map((col, li) =>
          col.map(([x1, y1], i) =>
            pos[li + 1].map(([x2, y2], j) => <line key={`${li}-${i}-${j}`} className={on[li][i] && on[li + 1][j] ? "flow" : "flow off"} x1={x1} y1={y1} x2={x2} y2={y2} />),
          ),
        )}
        {pos.map((col, li) => col.map(([x, y], i) => <circle key={`${li}-${i}`} className={on[li][i] ? "unit" : "unit off"} cx={x} cy={y} r={11} />))}
      </Svg>
      <Controls>
        <Slider label="dropout p" value={p} min={0} max={0.9} step={0.05} onChange={setP} show={(v) => `${fmt(v * 100, 0)}%`} />
        <Btn primary onClick={() => setSeed(seed + 1)}>
          Next training example
        </Btn>
      </Controls>
      <Readout>
        {kept} of 12 hidden units kept · survivors scaled by {fmt(1 / (1 - p || 1), 2)}
      </Readout>
    </Figure>
  );
}

/** cnn: a 3×3 kernel slides over a small image. */
export function Convolution() {
  const N = 9;
  const [img, setImg] = useState<number[]>(() => {
    const a = Array(N * N).fill(0);
    for (let i = 2; i < 7; i++) {
      a[2 * N + i] = 1;
      a[i * N + 2] = 1;
      a[i * N + 6] = 1;
    }
    return a;
  });
  const kernels: Record<string, number[]> = {
    "vertical edges": [-1, 0, 1, -2, 0, 2, -1, 0, 1],
    "horizontal edges": [-1, -2, -1, 0, 0, 0, 1, 2, 1],
    blur: Array(9).fill(1 / 9),
    sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
  };
  const [kname, setK] = useState("vertical edges");
  const [at, setAt] = useState(0);
  const k = kernels[kname];
  const M = N - 2;
  const out = Array.from({ length: M * M }, (_, o) => {
    const r0 = Math.floor(o / M);
    const c0 = o % M;
    let s = 0;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += img[(r0 + i) * N + c0 + j] * k[i * 3 + j];
    return s;
  });
  const top = Math.max(1, ...out.map(Math.abs));
  const C = 24;
  const ar = Math.floor(at / M);
  const ac = at % M;
  return (
    <Figure title="Convolution" caption="Click pixels to draw. The kernel's nine weights are multiplied with the 3×3 patch under it and summed into one output value, then it slides one step. The same weights everywhere means the same feature is found wherever it appears. Edge kernels light up only where brightness changes.">
      <Svg s={{ W: 520, H: 240 }} label={`Kernel ${kname}; output at row ${ar + 1}, column ${ac + 1} is ${fmt(out[at], 2)}.`}>
        {img.map((v, i) => (
          <rect key={i} className={`pixel${v ? " on" : ""}`} x={10 + (i % N) * C} y={10 + Math.floor(i / N) * C} width={C - 2} height={C - 2} onClick={() => setImg(img.map((x, j) => (j === i ? 1 - x : x)))} />
        ))}
        <rect className="window" x={10 + ac * C - 1} y={10 + ar * C - 1} width={3 * C} height={3 * C} />
        <text x={270} y={22} className="small-label">
          output
        </text>
        {out.map((v, i) => (
          <rect key={`o${i}`} className={v >= 0 ? "pixel out pos" : "pixel out neg"} style={{ opacity: 0.1 + 0.9 * (Math.abs(v) / top) }} x={270 + (i % M) * C} y={30 + Math.floor(i / M) * C} width={C - 2} height={C - 2} />
        ))}
        <rect className="window" x={270 + ac * C - 1} y={30 + ar * C - 1} width={C} height={C} />
      </Svg>
      <Controls>
        <label className="viz-select">
          Kernel{" "}
          <select value={kname} onChange={(e) => setK(e.target.value)}>
            {Object.keys(kernels).map((n) => (
              <option key={n}>{n}</option>
            ))}
          </select>
        </label>
        <Slider label="position" value={at} min={0} max={M * M - 1} step={1} onChange={setAt} show={(v) => `row ${Math.floor(v / M) + 1}, col ${(v % M) + 1}`} />
      </Controls>
      <Readout>
        kernel [{k.map((v) => fmt(v, 2)).join(", ")}] · output here {fmt(out[at], 2)}
      </Readout>
    </Figure>
  );
}

/** rnn-lstm: an unrolled RNN and why gradients fade over many steps. */
export function UnrolledRNN() {
  const [w, setW] = useState(0.8);
  const [lstm, setLstm] = useState(false);
  const T = 12;
  // gradient reaching step t from the last step: product of per-step factors
  const factor = lstm ? 0.97 : w;
  const g = Array.from({ length: T }, (_, t) => Math.abs(factor) ** (T - 1 - t));
  const W = 540;
  return (
    <Figure title="An RNN unrolled through time" caption="The same cell runs once per time step and passes its hidden state on. Backpropagation through time multiplies one factor per step, so the gradient from step 12 reaching step 1 is roughly that factor to the eleventh power: it fades (below 1) or explodes (above 1). An LSTM's cell state passes through a forget gate near 1, so the gradient survives.">
      <Svg s={{ W, H: 200 }} label={`Per-step factor ${fmt(factor)}: the gradient reaching step 1 is ${fmt(g[0], 4)} of the last step's.`}>
        {Array.from({ length: T }, (_, t) => {
          const x = 20 + t * 43;
          return (
            <g key={t}>
              <rect className="node-rect" x={x} y={60} width={32} height={32} rx={6} />
              <text x={x + 16} y={81} textAnchor="middle" className="small-label">
                h{t + 1}
              </text>
              {t < T - 1 && <line className="flow" x1={x + 32} y1={76} x2={x + 43} y2={76} />}
              <line className="flow" x1={x + 16} y1={120} x2={x + 16} y2={92} />
              <text x={x + 16} y={135} textAnchor="middle" className="small-label">
                x{t + 1}
              </text>
              <rect className="grad-bar" x={x + 4} y={190 - 40 * clamp(g[t], 0, 1.5)} width={24} height={40 * clamp(g[t], 0, 1.5)} />
            </g>
          );
        })}
        <text x={20} y={30} className="small-label">
          gradient reaching each step (bars below)
        </text>
      </Svg>
      <Controls>
        <Slider label="per-step factor" value={w} min={0.5} max={1.2} step={0.01} onChange={setW} />
        <div className="viz-choice" role="group" aria-label="Cell">
          <button type="button" aria-pressed={!lstm} onClick={() => setLstm(false)}>
            plain RNN
          </button>
          <button type="button" aria-pressed={lstm} onClick={() => setLstm(true)}>
            LSTM cell state
          </button>
        </div>
      </Controls>
      <Readout>
        gradient at step 1 = {fmt(factor)}^11 = {fmt(g[0], 4)}
      </Readout>
    </Figure>
  );
}

/** word-embeddings: analogies as vector arithmetic. */
export function Embeddings() {
  const words: Record<string, [number, number]> = {
    king: [3, 3.2], queen: [3, 1.2], man: [0.6, 3], woman: [0.6, 1], prince: [2.4, 3.6], princess: [2.4, 1.6],
    Paris: [-2.6, -1], France: [-1, -1.6], Tokyo: [-2.8, -2.8], Japan: [-1.2, -3.4], Rome: [-3.2, 0.4], Italy: [-1.6, -0.2],
  };
  const presets: [string, string, string][] = [
    ["king", "man", "woman"],
    ["Paris", "France", "Japan"],
    ["prince", "man", "woman"],
    ["Tokyo", "Japan", "Italy"],
  ];
  const [k, setK] = useState(0);
  const [a, b, c] = presets[k];
  const v = [words[a][0] - words[b][0] + words[c][0], words[a][1] - words[b][1] + words[c][1]];
  const cos = (p: number[], q: number[]) => (p[0] * q[0] + p[1] * q[1]) / (Math.hypot(...p) * Math.hypot(...q));
  const ranked = Object.entries(words).filter(([w]) => ![a, b, c].includes(w)).map(([w, p]) => ({ w, d: Math.hypot(p[0] - v[0], p[1] - v[1]), c: cos(p, v) })).sort((x, y) => x.d - y.d);
  const s = scale(-4, 4, -4, 4.2, 420, 320);
  return (
    <Figure title="Meaning as direction" caption="In a good embedding, the step from man to woman points the same way as the step from king to queen. So king − man + woman lands near queen. Real embeddings have hundreds of dimensions; this is a hand-drawn two-dimensional sketch of the idea.">
      <Svg s={s} label={`${a} minus ${b} plus ${c} lands nearest to ${ranked[0].w}.`}>
        <line className="vec c1 dashed" x1={s.x(words[b][0])} y1={s.y(words[b][1])} x2={s.x(words[c][0])} y2={s.y(words[c][1])} />
        <line className="vec c1 dashed" x1={s.x(words[a][0])} y1={s.y(words[a][1])} x2={s.x(v[0])} y2={s.y(v[1])} />
        {Object.entries(words).map(([w, [x, y]]) => (
          <g key={w}>
            <circle className={`tok${[a, b, c].includes(w) ? " used" : ""}${w === ranked[0].w ? " hit" : ""}`} cx={s.x(x)} cy={s.y(y)} r={5} />
            <text x={s.x(x) + 8} y={s.y(y) + 4} className="small-label">
              {w}
            </text>
          </g>
        ))}
        <Mark x={s.x(v[0])} y={s.y(v[1])} c={2} r={7} hollow />
      </Svg>
      <Controls>
        <label className="viz-select">
          Analogy{" "}
          <select value={k} onChange={(e) => setK(Number(e.target.value))}>
            {presets.map(([x, y, z], i) => (
              <option key={i} value={i}>
                {x} − {y} + {z}
              </option>
            ))}
          </select>
        </label>
      </Controls>
      <Readout>
        nearest: {ranked.slice(0, 3).map((r) => `${r.w} (cosine ${fmt(r.c)})`).join(", ")}
      </Readout>
    </Figure>
  );
}

/** attention: one token looks at the others. */
export function Attention() {
  const tokens = ["The", "cat", "sat", "on", "the", "mat", "because", "it", "was", "warm"];
  // small hand-made query and key vectors: "it" should attend to "mat" (warm) and "cat"
  const K = [[0.1, 0, 0], [1, 0.2, 0], [0.2, 1, 0], [0, 0.3, 0.2], [0.1, 0, 0], [0.9, 0, 1], [0, 0.4, 0.4], [0.6, 0, 0.6], [0, 0.8, 0.2], [0.3, 0, 1]];
  const Q = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1], [0, 1, 0], [0, 1, 1], [0.6, 0, 1], [0.5, 0, 0.5], [1, 0, 1]];
  const [q, setQ] = useState(7);
  const [scaleT, setScale] = useState(3);
  const scores = K.map((k) => (k[0] * Q[q][0] + k[1] * Q[q][1] + k[2] * Q[q][2]) * scaleT);
  const mx = Math.max(...scores);
  const ex = scores.map((v) => Math.exp(v - mx));
  const sum = ex.reduce((a, b) => a + b, 0);
  const wts = ex.map((v) => v / sum);
  const W = 560;
  const xs = tokens.map((_, i) => 30 + i * 55);
  return (
    <Figure title="Attention: where one word looks" caption="Pick a word. Its query is compared with every word's key (a dot product), the scores go through softmax, and the output is the weighted mix of the words' values. The thicker the line, the larger the weight. Sharper scores (the scale) make attention focus on fewer words.">
      <Svg s={{ W, H: 170 }} label={`Query "${tokens[q]}": highest weights on ${tokens.map((t, i) => [t, wts[i]] as const).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([t, w]) => `${t} ${fmt(w * 100, 0)}%`).join(" and ")}.`}>
        {tokens.map((_, i) => (
          <path key={`a${i}`} className="attn" style={{ strokeWidth: 1 + 14 * wts[i], opacity: 0.15 + 0.85 * wts[i] }} d={`M${xs[q]},120 C${xs[q]},40 ${xs[i]},40 ${xs[i]},120`} fill="none" />
        ))}
        {tokens.map((t, i) => (
          <g key={t + i} onClick={() => setQ(i)} className={`tokbox${i === q ? " on" : ""}`}>
            <rect x={xs[i] - 26} y={122} width={52} height={28} rx={6} />
            <text x={xs[i]} y={141} textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
      </Svg>
      <Controls>
        <label className="viz-select">
          Query word{" "}
          <select value={q} onChange={(e) => setQ(Number(e.target.value))}>
            {tokens.map((t, i) => (
              <option key={i} value={i}>
                {i + 1}. {t}
              </option>
            ))}
          </select>
        </label>
        <Slider label="score scale" value={scaleT} min={0.5} max={8} step={0.5} onChange={setScale} />
      </Controls>
      <Bars label="Attention weights" items={tokens.map((t, i) => ({ label: `${i + 1}. ${t}`, value: wts[i], hi: wts[i] === Math.max(...wts) }))} f={(v) => `${fmt(v * 100, 0)}%`} />
    </Figure>
  );
}

/** transformer: the block, and the causal mask a decoder uses. */
export function TransformerBlock() {
  const [causal, setCausal] = useState(true);
  const n = 6;
  const toks = ["I", "like", "green", "tea", "with", "milk"];
  const parts = ["Token + position embedding", "Multi-head self-attention", "Add & layer norm", "Feed-forward (per token)", "Add & layer norm", "→ next block or output"];
  return (
    <Figure title="One Transformer block, and its mask" caption="A block is attention followed by a small feed-forward network, each wrapped in a residual connection and layer normalisation; models stack dozens of them. In a language model the causal mask stops each token from attending to later ones, so training on a whole sentence at once still only uses the past to predict the next word.">
      <div className="viz-split">
        <ol className="block-diagram" aria-label="Transformer block">
          {parts.map((p, i) => (
            <li key={i} className={i === 1 ? "hi" : ""}>
              {p}
            </li>
          ))}
        </ol>
        <div>
          <Svg s={{ W: 260, H: 260 }} label={causal ? "Causal mask: each token sees itself and earlier tokens." : "No mask: every token sees every token."}>
            {toks.map((t, i) => (
              <text key={`r${i}`} x={52} y={56 + i * 32} textAnchor="end" className="small-label">
                {t}
              </text>
            ))}
            {toks.map((t, j) => (
              <text key={`c${j}`} x={72 + j * 32} y={30} textAnchor="middle" className="small-label">
                {t}
              </text>
            ))}
            {Array.from({ length: n * n }, (_, k) => {
              const i = Math.floor(k / n);
              const j = k % n;
              const allowed = !causal || j <= i;
              return <rect key={k} className={allowed ? "cell val" : "cell masked"} x={58 + j * 32} y={40 + i * 32} width={28} height={28} />;
            })}
          </Svg>
          <Controls>
            <div className="viz-choice" role="group" aria-label="Mask">
              <button type="button" aria-pressed={causal} onClick={() => setCausal(true)}>
                causal (decoder)
              </button>
              <button type="button" aria-pressed={!causal} onClick={() => setCausal(false)}>
                none (encoder)
              </button>
            </div>
          </Controls>
          <p className="muted small">Rows attend to columns. Dark: allowed. Pale: masked (score set to −∞ before softmax).</p>
        </div>
      </div>
    </Figure>
  );
}

/** autoencoders-vae: a two-number latent code decoded into a picture. */
export function Latent() {
  const [z1, setZ1] = useState(0);
  const [z2, setZ2] = useState(0);
  // the "decoder": a face whose smile and eye size follow the two latent numbers
  const smile = z1 * 14;
  const eye = 4 + (z2 + 2) * 1.6;
  const s = scale(-2, 2, -2, 2, 220, 220, { l: 24, r: 10, t: 10, b: 24 });
  return (
    <Figure title="Moving through a latent space" caption="An autoencoder squeezes each input into a few numbers and a decoder rebuilds it. In a VAE nearby codes decode to similar pictures, so sliding through the space morphs smoothly; here the two numbers happen to control the smile and the eyes. Real latent dimensions are learned and rarely this tidy.">
      <div className="viz-split">
        <Svg s={s} label={`Latent code (${fmt(z1)}, ${fmt(z2)}).`} onPointer={(x, y) => {
          setZ1(clamp(s.ix(x), -2, 2));
          setZ2(clamp(s.iy(y), -2, 2));
        }}>
          <Axes s={s} xs={[-2, 0, 2]} ys={[-2, 0, 2]} xl="z₁" yl="z₂" />
          {linspace(-2, 2, 5).flatMap((a) => linspace(-2, 2, 5).map((b) => <circle key={`${a},${b}`} className="tiny" cx={s.x(a)} cy={s.y(b)} r={1.5} />))}
          <Mark x={s.x(z1)} y={s.y(z2)} r={7} />
        </Svg>
        <Svg s={{ W: 200, H: 200 }} label={`Decoded face: smile ${fmt(z1)}, eye size ${fmt(z2)}.`}>
          <circle className="face" cx={100} cy={100} r={70} />
          <circle className="eye" cx={74} cy={84} r={eye} />
          <circle className="eye" cx={126} cy={84} r={eye} />
          <path className="mouth" d={`M70,${130 - smile / 3} Q100,${130 + smile} 130,${130 - smile / 3}`} />
        </Svg>
      </div>
      <Controls>
        <Slider label="z₁" value={z1} min={-2} max={2} step={0.05} onChange={setZ1} show={(v) => fmt(v)} />
        <Slider label="z₂" value={z2} min={-2} max={2} step={0.05} onChange={setZ2} show={(v) => fmt(v)} />
      </Controls>
    </Figure>
  );
}

const normal = (x: number, m: number, s: number) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI));

/** gans: the best discriminator against a generator you control. */
export function GAN1D() {
  const [m, setM] = useState(-1.5);
  const [sd, setSd] = useState(0.5);
  const real = (x: number) => 0.6 * normal(x, 1, 0.6) + 0.4 * normal(x, 2.4, 0.4);
  const gen = (x: number) => normal(x, m, sd);
  const D = (x: number) => real(x) / (real(x) + gen(x) + 1e-12);
  const xs = linspace(-4, 5, 300);
  const dx = xs[1] - xs[0];
  const js = xs.reduce((s, x) => {
    const p = real(x);
    const q = gen(x);
    const mm = (p + q) / 2;
    const kl = (a: number) => (a > 1e-12 ? a * Math.log(a / mm) : 0);
    return s + 0.5 * (kl(p) + kl(q)) * dx;
  }, 0);
  const s = scale(-4, 5, 0, 1.05, 480, 260);
  const top = Math.max(...xs.map((x) => Math.max(real(x), gen(x))));
  return (
    <Figure title="A generator against the best discriminator" caption="Blue: real data. Orange: what the generator makes. The dashed line is the best possible discriminator, D(x) = p_real / (p_real + p_gen): near 1 where only real data lives, 0.5 where the two cannot be told apart. Move the generator to fool it; the Jensen-Shannon divergence it is really minimising drops towards 0.">
      <Svg s={s} label={`Generator mean ${fmt(m)}, spread ${fmt(sd)}; Jensen-Shannon divergence ${fmt(js, 3)}.`}>
        <Axes s={s} xs={[-4, -2, 0, 2, 4]} ys={[0, 0.5, 1]} xl="x" />
        <path className="area c0" d={path(xs.map((x) => [s.x(x), s.y(real(x) / top)])) + `L${s.x(5)},${s.y(0)}L${s.x(-4)},${s.y(0)}Z`} />
        <path className="area c1" d={path(xs.map((x) => [s.x(x), s.y(gen(x) / top)])) + `L${s.x(5)},${s.y(0)}L${s.x(-4)},${s.y(0)}Z`} />
        <path className="curve dashed" d={path(xs.map((x) => [s.x(x), s.y(D(x))]))} />
      </Svg>
      <Controls>
        <Slider label="generator mean" value={m} min={-3} max={3} step={0.05} onChange={setM} />
        <Slider label="generator spread" value={sd} min={0.2} max={2} step={0.05} onChange={setSd} />
      </Controls>
      <Readout>Jensen-Shannon divergence {fmt(js, 3)} (0 means identical, ln 2 = 0.693 means no overlap)</Readout>
    </Figure>
  );
}

/** diffusion: data dissolving into noise, the process the model learns to reverse. */
export function Diffusion() {
  const base = useMemo(() => {
    const r = rng(37);
    return Array.from({ length: 300 }, (_, i) => {
      const t = (i / 300) * 3 * Math.PI + 0.5;
      return { x: (t / 5) * Math.cos(t) + 0.04 * r.normal(), y: (t / 5) * Math.sin(t) + 0.04 * r.normal(), ex: r.normal(), ey: r.normal() };
    });
  }, []);
  const [t, setT] = useState(0);
  const T = 100;
  // linear beta schedule; alpha-bar is the fraction of the signal left at step t
  const abar = useMemo(() => {
    const out = [1];
    for (let k = 1; k <= T; k++) out.push(out[k - 1] * (1 - (1e-4 + ((0.1 - 1e-4) * (k - 1)) / (T - 1))));
    return out;
  }, []);
  const a = abar[t];
  const s = scale(-2.6, 2.6, -2.6, 2.6, 320, 320, { l: 10, r: 10, t: 10, b: 10 });
  return (
    <Figure title="Diffusion: from data to noise" caption="The forward process mixes each point with Gaussian noise: x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε. By the last step nothing of the spiral is left. A diffusion model is trained to predict the noise ε at each step, so it can run the process backwards and turn fresh noise into new data.">
      <div className="viz-split">
        <Svg s={s} label={`Step ${t} of ${T}: ${fmt(Math.sqrt(a) * 100, 0)}% of the signal remains.`}>
          {base.map((p, i) => (
            <circle key={i} className="tiny dot-c0" cx={s.x(Math.sqrt(a) * p.x + Math.sqrt(1 - a) * p.ex)} cy={s.y(Math.sqrt(a) * p.y + Math.sqrt(1 - a) * p.ey)} r={2.2} />
          ))}
        </Svg>
        <div>
          <Slider label="step t" value={t} min={0} max={T} step={1} onChange={setT} />
          <Bars
            label="Mix"
            items={[
              { label: "signal √ᾱ", value: Math.sqrt(a) },
              { label: "noise √(1 − ᾱ)", value: Math.sqrt(1 - a) },
            ]}
            f={(v) => fmt(v, 2)}
          />
        </div>
      </div>
    </Figure>
  );
}
