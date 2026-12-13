// Visuals for Part 5, Advanced topics.
import { useMemo, useState } from "react";
import { Axes, Bars, Btn, clamp, Controls, Figure, fmt, linspace, Mark, path, Readout, rng, scale, sigmoid, Slider, Svg } from "./kit.tsx";

/** bayesian-regression: the posterior over lines narrows as data arrives. */
export function BayesLine() {
  const all = useMemo(() => {
    const r = rng(43);
    return Array.from({ length: 20 }, () => {
      const x = r.range(-1, 1);
      return [x, 0.5 + 1.2 * x + 0.3 * r.normal()] as const;
    });
  }, []);
  const [n, setN] = useState(0);
  const alpha = 1; // prior precision on the weights
  const beta = 1 / 0.09; // noise precision
  const data = all.slice(0, n);
  // posterior over (b, w): S^-1 = alpha I + beta Phi^T Phi, m = beta S Phi^T y
  const A = [
    [alpha + beta * data.length, beta * data.reduce((s, d) => s + d[0], 0)],
    [beta * data.reduce((s, d) => s + d[0], 0), alpha + beta * data.reduce((s, d) => s + d[0] * d[0], 0)],
  ];
  const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
  const S = [
    [A[1][1] / det, -A[0][1] / det],
    [-A[1][0] / det, A[0][0] / det],
  ];
  const ty = [beta * data.reduce((s, d) => s + d[1], 0), beta * data.reduce((s, d) => s + d[0] * d[1], 0)];
  const m = [S[0][0] * ty[0] + S[0][1] * ty[1], S[1][0] * ty[0] + S[1][1] * ty[1]];
  // samples via the Cholesky factor of S
  const l11 = Math.sqrt(S[0][0]);
  const l21 = S[1][0] / l11;
  const l22 = Math.sqrt(Math.max(S[1][1] - l21 * l21, 1e-12));
  const r = rng(5 + n);
  const lines = Array.from({ length: 12 }, () => {
    const z1 = r.normal();
    const z2 = r.normal();
    return [m[0] + l11 * z1, m[1] + l21 * z1 + l22 * z2];
  });
  const s = scale(-1, 1, -2, 3, 480, 280);
  return (
    <Figure title="A distribution over lines" caption="Bayesian linear regression keeps every plausible line, weighted by how well it explains the data and the prior. Each faint line is a sample from the posterior. With no data they point everywhere; each new point rules some out, and the bundle tightens where the data is.">
      <Svg s={s} label={`${n} points seen; posterior mean line y = ${fmt(m[1])}x + ${fmt(m[0])}.`}>
        <Axes s={s} xs={[-1, 0, 1]} ys={[-2, 0, 2]} xl="x" yl="y" />
        {lines.map(([b, w], i) => (
          <line key={i} className="sample" x1={s.x(-1)} y1={s.y(b - w)} x2={s.x(1)} y2={s.y(b + w)} />
        ))}
        <line className="fit" x1={s.x(-1)} y1={s.y(m[0] - m[1])} x2={s.x(1)} y2={s.y(m[0] + m[1])} />
        {data.map(([x, y], i) => (
          <Mark key={i} x={s.x(x)} y={s.y(y)} />
        ))}
      </Svg>
      <Controls>
        <Btn primary onClick={() => setN(Math.min(all.length, n + 1))} disabled={n >= all.length}>
          Add a point
        </Btn>
        <Btn onClick={() => setN(0)}>Forget all</Btn>
      </Controls>
      <Readout>
        {n} points · slope {fmt(m[1])} ± {fmt(Math.sqrt(S[1][1]))} · intercept {fmt(m[0])} ± {fmt(Math.sqrt(S[0][0]))}
      </Readout>
    </Figure>
  );
}

/** gaussian-processes: mean and uncertainty band from a few observations. */
export function GP() {
  const [pts, setPts] = useState<[number, number][]>([[-3, -0.6], [-1, 0.8], [1.5, -0.4]]);
  const [ell, setEll] = useState(1);
  const noise = 0.01;
  const k = (a: number, b: number) => Math.exp(-((a - b) ** 2) / (2 * ell * ell));
  const n = pts.length;
  // invert K + noise I by Gauss-Jordan (n stays small)
  const K = pts.map(([a], i) => pts.map(([b], j) => k(a, b) + (i === j ? noise : 0)));
  const inv = (() => {
    const M = K.map((row, i) => [...row, ...row.map((_, j) => (i === j ? 1 : 0))]);
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      const d = M[c][c];
      for (let j = 0; j < 2 * n; j++) M[c][j] /= d;
      for (let r = 0; r < n; r++)
        if (r !== c) {
          const f = M[r][c];
          for (let j = 0; j < 2 * n; j++) M[r][j] -= f * M[c][j];
        }
    }
    return M.map((row) => row.slice(n));
  })();
  const alpha = inv.map((row) => row.reduce((s, v, j) => s + v * pts[j][1], 0));
  const xs = linspace(-5, 5, 120);
  const pred = xs.map((x) => {
    const ks = pts.map(([a]) => k(x, a));
    const mean = ks.reduce((s, v, i) => s + v * alpha[i], 0);
    const v = ks.map((_, i) => inv[i].reduce((s, w, j) => s + w * ks[j], 0));
    const varx = Math.max(1 - ks.reduce((s, kv, i) => s + kv * v[i], 0), 0);
    return [x, mean, Math.sqrt(varx)] as const;
  });
  const s = scale(-5, 5, -3, 3, 480, 280);
  const band = path(pred.map(([x, m, sd]) => [s.x(x), s.y(clamp(m + 2 * sd, -3, 3))])) + path(pred.slice().reverse().map(([x, m, sd]) => [s.x(x), s.y(clamp(m - 2 * sd, -3, 3))])).replace("M", "L") + "Z";
  return (
    <Figure title="A Gaussian process" caption="Click to add an observation. The line is the predicted mean and the band covers two standard deviations: thin near data, back to the prior far away. The length scale says how far one observation's influence reaches; short makes wiggly fits, long makes smooth ones.">
      <Svg s={s} label={`${n} observations, length scale ${fmt(ell)}.`} onPointer={(x, y) => n < 12 && setPts([...pts, [clamp(s.ix(x), -5, 5), clamp(s.iy(y), -3, 3)]])}>
        <Axes s={s} xs={[-4, -2, 0, 2, 4]} ys={[-2, 0, 2]} xl="x" yl="f(x)" />
        <path className="band" d={band} />
        <path className="fit-path" d={path(pred.map(([x, m]) => [s.x(x), s.y(clamp(m, -3, 3))]))} />
        {pts.map(([x, y], i) => (
          <Mark key={i} x={s.x(x)} y={s.y(y)} r={5} />
        ))}
      </Svg>
      <Controls>
        <Slider label="length scale" value={ell} min={0.2} max={3} step={0.1} onChange={setEll} />
        <Btn onClick={() => setPts([])}>Clear</Btn>
      </Controls>
      <Readout>{n} observations · click the plot to add one (up to 12)</Readout>
    </Figure>
  );
}

/** time-series: trend, season and noise, and a moving average. */
export function Seasonal() {
  const ys = useMemo(() => {
    const r = rng(47);
    return Array.from({ length: 96 }, (_, t) => 10 + 0.08 * t + 3 * Math.sin((2 * Math.PI * t) / 12) + 1.2 * r.normal());
  }, []);
  const [win, setWin] = useState(12);
  const [lag, setLag] = useState(12);
  const ma = ys.map((_, t) => (t < win - 1 ? null : ys.slice(t - win + 1, t + 1).reduce((a, b) => a + b, 0) / win));
  const mean = ys.reduce((a, b) => a + b, 0) / ys.length;
  const acf = (k: number) => ys.slice(k).reduce((s, y, i) => s + (y - mean) * (ys[i] - mean), 0) / ys.reduce((s, y) => s + (y - mean) ** 2, 0);
  const s = scale(0, 95, 4, 24, 480, 240);
  const a = scale(0, 24, -1, 1, 480, 140, { l: 40, r: 14, t: 10, b: 28 });
  return (
    <Figure title="Trend, season and noise" caption="Eight years of a monthly series. A moving average over a full season (12 months) cancels the seasonal wave and leaves the trend. The autocorrelation chart shows how much the series resembles itself shifted by k months: the peaks at 12 and 24 are the yearly season." wide>
      <Svg s={s} label={`Series of 96 months with a ${win}-month moving average.`}>
        <Axes s={s} xs={[0, 24, 48, 72, 95]} xl="month" />
        <path className="curve faint" d={path(ys.map((y, t) => [s.x(t), s.y(y)]))} />
        <path className="fit-path" d={path(ma.flatMap((v, t) => (v === null ? [] : [[s.x(t), s.y(v)] as [number, number]])))} />
      </Svg>
      <Svg s={a} label={`Autocorrelation; at lag ${lag} it is ${fmt(acf(lag))}.`}>
        <Axes s={a} xs={[0, 6, 12, 18, 24]} ys={[-1, 0, 1]} xl="lag (months)" />
        <line className="ref" x1={a.x(0)} y1={a.y(0)} x2={a.x(24)} y2={a.y(0)} />
        {Array.from({ length: 25 }, (_, k) => (
          <rect key={k} className={k === lag ? "bar hi" : "bar"} x={a.x(k) - 6} y={Math.min(a.y(acf(k)), a.y(0))} width={12} height={Math.abs(a.y(acf(k)) - a.y(0))} />
        ))}
      </Svg>
      <Controls>
        <Slider label="moving-average window" value={win} min={1} max={24} step={1} onChange={setWin} show={(v) => `${v} months`} />
        <Slider label="lag" value={lag} min={0} max={24} step={1} onChange={setLag} />
      </Controls>
      <Readout>autocorrelation at lag {lag}: {fmt(acf(lag))}</Readout>
    </Figure>
  );
}

/** recommender-systems: filling a ratings matrix with low-rank factors. */
export function MatrixFactorization() {
  const users = ["Ana", "Budi", "Cici", "Dedi", "Eka"];
  const films = ["Action 1", "Action 2", "Drama 1", "Drama 2", "Comedy"];
  const R: (number | null)[][] = [
    [5, 4, null, 1, 3],
    [4, null, 1, 1, 3],
    [1, 1, 5, 4, null],
    [null, 2, 4, 5, 2],
    [5, 5, 2, null, 4],
  ];
  const [rank, setRank] = useState(2);
  const [iters, setIters] = useState(0);
  const fit = useMemo(() => {
    const r = rng(53);
    let U = users.map(() => Array.from({ length: rank }, () => 0.5 + 0.3 * r.normal()));
    let V = films.map(() => Array.from({ length: rank }, () => 0.5 + 0.3 * r.normal()));
    const lr = 0.02;
    const reg = 0.05;
    for (let it = 0; it < iters * 20; it++)
      R.forEach((row, i) =>
        row.forEach((v, j) => {
          if (v === null) return;
          const e = v - U[i].reduce((s, u, k) => s + u * V[j][k], 0);
          const ui = [...U[i]];
          U[i] = U[i].map((u, k) => u + lr * (e * V[j][k] - reg * u));
          V[j] = V[j].map((w, k) => w + lr * (e * ui[k] - reg * w));
        }),
      );
    U = U.map((u) => [...u]);
    V = V.map((v) => [...v]);
    const P = users.map((_, i) => films.map((_, j) => U[i].reduce((s, u, k) => s + u * V[j][k], 0)));
    const rmse = Math.sqrt(R.flatMap((row, i) => row.flatMap((v, j) => (v === null ? [] : [(v - P[i][j]) ** 2]))).reduce((a, b, _, arr) => a + b / arr.length, 0));
    return { P, rmse };
  }, [rank, iters]);
  return (
    <Figure title="Matrix factorisation fills the gaps" caption="Each person and each film gets a short vector of hidden tastes; a predicted rating is their dot product. Training fits only the known ratings (bold). The empty cells are then filled by the model; Ana's missing drama comes out low because her taste vector points towards action.">
      <table className="viz-table ratings">
        <caption className="sr-only">Ratings: known in bold, predicted in italics</caption>
        <thead>
          <tr>
            <th />
            {films.map((f) => (
              <th key={f} scope="col">
                {f}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {users.map((u, i) => (
            <tr key={u}>
              <th scope="row">{u}</th>
              {films.map((f, j) => (
                <td key={f} className={R[i][j] === null ? "predicted" : "known"}>
                  {R[i][j] === null ? (iters ? fmt(fit.P[i][j], 1) : "?") : R[i][j]}
                  {R[i][j] !== null && iters > 0 && <span className="muted small"> ({fmt(fit.P[i][j], 1)})</span>}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <Controls>
        <Btn primary onClick={() => setIters(iters + 5)}>
          Train 100 steps
        </Btn>
        <Btn onClick={() => setIters(0)}>Start again</Btn>
        <Slider
          label="rank (hidden tastes)"
          value={rank}
          min={1}
          max={4}
          step={1}
          onChange={(v) => {
            setRank(v);
          }}
        />
      </Controls>
      <Readout>{iters ? <>training error (RMSE on known ratings) {fmt(fit.rmse, 3)}</> : "Press train to fit the factors."}</Readout>
    </Figure>
  );
}

/** bandits: explore or exploit. */
export function Bandits() {
  const truth = [0.3, 0.5, 0.62];
  const [algo, setAlgo] = useState<"greedy" | "eps" | "ucb" | "thompson">("eps");
  const [n, setN] = useState(200);
  const run = useMemo(() => {
    const r = rng(59);
    const pulls = [0, 0, 0];
    const wins = [0, 0, 0];
    let regret = 0;
    const curve: number[] = [];
    // a beta sample via the sum of exponentials trick (integer parameters)
    const gamma = (k: number) => {
      let s = 0;
      for (let i = 0; i < k; i++) s -= Math.log(1 - r.next());
      return s;
    };
    for (let t = 1; t <= 500; t++) {
      let a = 0;
      const mean = pulls.map((p, i) => (p ? wins[i] / p : 0));
      if (t <= 3) a = t - 1;
      else if (algo === "greedy") a = mean.indexOf(Math.max(...mean));
      else if (algo === "eps") a = r.next() < 0.1 ? r.int(3) : mean.indexOf(Math.max(...mean));
      else if (algo === "ucb") {
        const u = mean.map((m, i) => m + Math.sqrt((2 * Math.log(t)) / pulls[i]));
        a = u.indexOf(Math.max(...u));
      } else {
        const smp = pulls.map((p, i) => {
          const x = gamma(wins[i] + 1);
          const y = gamma(p - wins[i] + 1);
          return x / (x + y);
        });
        a = smp.indexOf(Math.max(...smp));
      }
      pulls[a]++;
      if (r.next() < truth[a]) wins[a]++;
      regret += truth[2] - truth[a];
      curve.push(regret);
    }
    return { curve, counts: pulls };
  }, [algo]);
  const shown = run.curve.slice(0, n);
  const s = scale(0, 500, 0, Math.max(10, ...run.curve), 480, 240);
  return (
    <Figure title="Explore or exploit" caption="Three slot machines pay out 30%, 50% and 62% of the time, but you do not know which is which. Regret is what you lose compared with always playing the best one. Greedy can lock onto a bad machine forever; ε-greedy keeps exploring a little; UCB and Thompson sampling explore exactly where they are unsure, and their regret flattens out.">
      <Svg s={s} label={`${algo}: regret after ${n} pulls is ${fmt(shown[shown.length - 1] ?? 0, 1)}.`}>
        <Axes s={s} xs={[0, 250, 500]} xl="pulls" yl="regret" />
        <path className="fit-path" d={path(shown.map((v, i) => [s.x(i + 1), s.y(v)]))} />
      </Svg>
      <Controls>
        <div className="viz-choice" role="group" aria-label="Strategy">
          {(
            [
              ["greedy", "Greedy"],
              ["eps", "ε-greedy (10%)"],
              ["ucb", "UCB"],
              ["thompson", "Thompson"],
            ] as const
          ).map(([v, t]) => (
            <button key={v} type="button" aria-pressed={algo === v} onClick={() => setAlgo(v)}>
              {t}
            </button>
          ))}
        </div>
        <Btn primary onClick={() => setN(Math.min(500, n + 100))}>
          Pull 100 times
        </Btn>
        <Btn onClick={() => setN(0)}>Start again</Btn>
      </Controls>
      {n >= 500 && <Bars label="Pulls per machine after 500" max={500} f={(v) => String(v)} items={run.counts.map((c, i) => ({ label: `machine ${i + 1} (${truth[i] * 100}%)`, value: c, hi: i === 2 }))} />}
      <Readout>
        {n} pulls · regret {fmt(shown[shown.length - 1] ?? 0, 1)}
      </Readout>
    </Figure>
  );
}

/** q-learning: values spreading back from the goal in a small grid world. */
export function GridWorld() {
  const W = 5;
  const H = 4;
  const goal = 4;
  const pit = 9;
  const walls = new Set([7, 12]);
  const [episodes, setEpisodes] = useState(0);
  const [eps, setEps] = useState(0.2);
  const Q = useMemo(() => {
    const r = rng(61);
    const q = Array.from({ length: W * H }, () => [0, 0, 0, 0]); // up right down left
    const move = (s: number, a: number) => {
      const x = s % W;
      const y = Math.floor(s / W);
      const [nx, ny] = [x + [0, 1, 0, -1][a], y + [-1, 0, 1, 0][a]];
      if (nx < 0 || ny < 0 || nx >= W || ny >= H || walls.has(ny * W + nx)) return s;
      return ny * W + nx;
    };
    for (let e = 0; e < episodes; e++) {
      let s = 15;
      for (let step = 0; step < 60; step++) {
        const a = r.next() < eps ? r.int(4) : q[s].indexOf(Math.max(...q[s]));
        const s2 = move(s, a);
        const rew = s2 === goal ? 1 : s2 === pit ? -1 : -0.01;
        const done = s2 === goal || s2 === pit;
        q[s][a] += 0.5 * (rew + (done ? 0 : 0.9 * Math.max(...q[s2])) - q[s][a]);
        s = s2;
        if (done) break;
      }
    }
    return q;
  }, [episodes, eps]);
  const C = 70;
  const arrows = ["↑", "→", "↓", "←"];
  return (
    <Figure title="Q-learning in a grid world" caption="Start at S, reach the goal (+1), avoid the pit (−1); every step costs a little. After each move the value of that state and action is nudged towards the reward plus the best value of the next state. Run episodes and watch value spread backwards from the goal, then the arrows (the greedy policy) line up into a path.">
      <Svg s={{ W: W * C + 20, H: H * C + 20 }} label={`After ${episodes} episodes.`}>
        {Array.from({ length: W * H }, (_, s) => {
          const x = 10 + (s % W) * C;
          const y = 10 + Math.floor(s / W) * C;
          const v = Math.max(...Q[s]);
          const best = Q[s].indexOf(v);
          return (
            <g key={s}>
              <rect className={`gw${walls.has(s) ? " wall" : s === goal ? " goal" : s === pit ? " pit" : ""}`} x={x} y={y} width={C - 2} height={C - 2} style={!walls.has(s) && s !== goal && s !== pit ? { opacity: 0.25 + 0.75 * clamp(v, 0, 1) } : undefined} />
              <text x={x + C / 2 - 1} y={y + C / 2 + 6} textAnchor="middle" className="gw-label">
                {walls.has(s) ? "" : s === goal ? "+1" : s === pit ? "−1" : episodes && v !== 0 ? arrows[best] : s === 15 ? "S" : ""}
              </text>
              {!walls.has(s) && s !== goal && s !== pit && episodes > 0 && (
                <text x={x + 6} y={y + 14} className="small-label">
                  {fmt(v, 2)}
                </text>
              )}
            </g>
          );
        })}
      </Svg>
      <Controls>
        <Btn primary onClick={() => setEpisodes(episodes + 10)}>
          Run 10 episodes
        </Btn>
        <Btn onClick={() => setEpisodes(0)}>Start again</Btn>
        <Slider label="exploration ε" value={eps} min={0} max={0.5} step={0.05} onChange={setEps} />
      </Controls>
      <Readout>{episodes} episodes</Readout>
    </Figure>
  );
}

/** policy-gradients: nudging a softmax policy towards actions that paid off. */
export function PolicyGradient() {
  const reward = [1, 3, 2];
  const names = ["left", "middle", "right"];
  const [theta, setTheta] = useState([0, 0, 0]);
  const [steps, setSteps] = useState(0);
  const [lr, setLr] = useState(0.1);
  const soft = (t: number[]) => {
    const e = t.map((v) => Math.exp(v - Math.max(...t)));
    const s = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / s);
  };
  const p = soft(theta);
  const expected = p.reduce((s, v, i) => s + v * reward[i], 0);
  const update = (k: number) => {
    let t = [...theta];
    const r = rng(67 + steps);
    for (let i = 0; i < k; i++) {
      const pi = soft(t);
      let u = r.next();
      let a = 0;
      while (a < 2 && u > pi[a]) u -= pi[a++];
      const baseline = pi.reduce((s, v, j) => s + v * reward[j], 0);
      // REINFORCE: grad log pi(a) = onehot(a) - pi, scaled by the advantage
      t = t.map((v, j) => v + lr * (reward[a] - baseline) * ((j === a ? 1 : 0) - pi[j]));
    }
    setTheta(t);
    setSteps(steps + k);
  };
  return (
    <Figure title="Policy gradient (REINFORCE)" caption="The policy is a softmax over three actions that pay 1, 3 and 2. Each episode samples an action; if it did better than average (the baseline), its probability is raised, otherwise lowered. Over many episodes probability flows to the best action, without ever being told which one it is.">
      <Bars label="Policy" items={p.map((v, i) => ({ label: `${names[i]} (reward ${reward[i]})`, value: v, hi: v === Math.max(...p) }))} f={(v) => `${fmt(v * 100, 1)}%`} />
      <Controls>
        <Btn primary onClick={() => update(10)}>
          Play 10 episodes
        </Btn>
        <Btn
          onClick={() => {
            setTheta([0, 0, 0]);
            setSteps(0);
          }}
        >
          Start again
        </Btn>
        <Slider label="learning rate" value={lr} min={0.02} max={0.5} step={0.02} onChange={setLr} />
      </Controls>
      <Readout>
        {steps} episodes · expected reward {fmt(expected)} (best possible 3)
      </Readout>
    </Figure>
  );
}

/** graph-neural-networks: message passing smooths features over neighbours. */
export function MessagePassing() {
  const nodes: [number, number][] = [[80, 60], [190, 40], [140, 140], [260, 120], [60, 200], [200, 230], [330, 210], [380, 80]];
  const edges = [[0, 1], [0, 2], [1, 2], [2, 3], [1, 3], [2, 4], [4, 5], [3, 5], [5, 6], [3, 7], [6, 7]];
  const start = [1, 1, 1, 0, 1, 0, 0, 0];
  const [h, setH] = useState(start);
  const [rounds, setRounds] = useState(0);
  const nb = nodes.map((_, i) => edges.flatMap(([a, b]) => (a === i ? [b] : b === i ? [a] : [])));
  const step = () => {
    setH(h.map((v, i) => (v + nb[i].reduce((s, j) => s + h[j], 0)) / (nb[i].length + 1)));
    setRounds(rounds + 1);
  };
  return (
    <Figure title="Message passing" caption="Each node starts with a feature (dark is 1, pale is 0). One layer of a graph neural network replaces every node's feature with an average over itself and its neighbours (real layers also apply learned weights). After k layers a node has heard from everything k hops away; too many layers and everything blurs into the same value.">
      <Svg s={{ W: 440, H: 270 }} label={`After ${rounds} rounds: ${h.map((v) => fmt(v)).join(", ")}.`}>
        {edges.map(([a, b], k) => (
          <line key={k} className="flow" x1={nodes[a][0]} y1={nodes[a][1]} x2={nodes[b][0]} y2={nodes[b][1]} />
        ))}
        {nodes.map(([x, y], i) => (
          <g key={i}>
            <circle className="gnode" cx={x} cy={y} r={20} style={{ fillOpacity: 0.1 + 0.9 * h[i] }} />
            <text x={x} y={y + 5} textAnchor="middle" className="gnode-label">
              {fmt(h[i], 2)}
            </text>
          </g>
        ))}
      </Svg>
      <Controls>
        <Btn primary onClick={step}>
          One layer
        </Btn>
        <Btn
          onClick={() => {
            setH(start);
            setRounds(0);
          }}
        >
          Start again
        </Btn>
      </Controls>
      <Readout>{rounds} layers</Readout>
    </Figure>
  );
}

/** tokenization: byte-pair encoding, one merge at a time. */
export function BPE() {
  const [text, setText] = useState("low lower lowest slow slower newest widest");
  const [merges, setMerges] = useState(0);
  const result = useMemo(() => {
    let words = text.split(/\s+/).filter(Boolean).map((w) => [...w, "_"]);
    const rules: string[] = [];
    for (let m = 0; m < merges; m++) {
      const count = new Map<string, number>();
      for (const w of words) for (let i = 0; i < w.length - 1; i++) count.set(w[i] + "\u0000" + w[i + 1], (count.get(w[i] + "\u0000" + w[i + 1]) ?? 0) + 1);
      let best = "";
      let n = 1;
      for (const [k, v] of count) if (v > n) [best, n] = [k, v];
      if (!best) break;
      const [a, b] = best.split("\u0000");
      rules.push(`${a} + ${b} → ${a + b} (${n}×)`);
      words = words.map((w) => {
        const out: string[] = [];
        for (let i = 0; i < w.length; i++) {
          if (i < w.length - 1 && w[i] === a && w[i + 1] === b) {
            out.push(a + b);
            i++;
          } else out.push(w[i]);
        }
        return out;
      });
    }
    return { words, rules };
  }, [text, merges]);
  const tokens = result.words.reduce((s, w) => s + w.length, 0);
  return (
    <Figure title="Byte-pair encoding" caption="Start from single characters (_ marks the end of a word). Each merge finds the most frequent neighbouring pair and fuses it into a new token. Common words become one token; rare words stay split into reusable pieces such as low + est_. A real tokenizer learns tens of thousands of merges.">
      <label className="viz-text">
        Text <input value={text} onChange={(e) => { setText(e.target.value); setMerges(0); }} />
      </label>
      <div className="token-row" aria-label="Tokens">
        {result.words.map((w, i) => (
          <span key={i} className="token-word">
            {w.map((t, j) => (
              <span key={j} className="token">
                {t}
              </span>
            ))}
          </span>
        ))}
      </div>
      <Controls>
        <Btn primary onClick={() => setMerges(merges + 1)}>
          One merge
        </Btn>
        <Btn onClick={() => setMerges(0)}>Back to characters</Btn>
      </Controls>
      <Readout>
        {merges} merges · {tokens} tokens{result.rules.length ? ` · last: ${result.rules[result.rules.length - 1]}` : ""}
      </Readout>
    </Figure>
  );
}

/** language-models: next-token probabilities and temperature, from a tiny bigram model. */
export function NextToken() {
  const corpus = "the cat sat on the mat . the dog sat on the rug . the cat saw the dog . the dog saw the cat on the mat .";
  const words = corpus.split(" ");
  const counts = useMemo(() => {
    const m = new Map<string, Map<string, number>>();
    for (let i = 0; i < words.length - 1; i++) {
      const a = m.get(words[i]) ?? new Map<string, number>();
      a.set(words[i + 1], (a.get(words[i + 1]) ?? 0) + 1);
      m.set(words[i], a);
    }
    return m;
  }, []);
  const [ctx, setCtx] = useState("the");
  const [T, setT] = useState(1);
  const [out, setOut] = useState<string[]>([]);
  const [seed, setSeed] = useState(1);
  const dist = (w: string) => {
    const c = [...(counts.get(w) ?? new Map()).entries()];
    const logits = c.map(([, n]) => Math.log(n) / T);
    const mx = Math.max(...logits);
    const e = logits.map((v) => Math.exp(v - mx));
    const s = e.reduce((a, b) => a + b, 0);
    return c.map(([t], i) => ({ t, p: e[i] / s })).sort((a, b) => b.p - a.p);
  };
  const d = dist(ctx);
  const sample = () => {
    const r = rng(seed * 31);
    let w = "the";
    const seq = [w];
    for (let i = 0; i < 12; i++) {
      const dd = dist(w);
      let u = r.next();
      let k = 0;
      while (k < dd.length - 1 && u > dd[k].p) u -= dd[k++].p;
      w = dd[k].t;
      seq.push(w);
    }
    setOut(seq);
    setSeed(seed + 1);
  };
  return (
    <Figure title="Predicting the next word" caption="A language model gives a probability to every possible next token; this tiny one only counts which word followed which in four sentences. Text is generated by sampling one token at a time. Temperature below 1 sharpens the distribution (safe, repetitive); above 1 flattens it (varied, eventually nonsense). Large models do the same with far longer contexts.">
      <Controls>
        <label className="viz-select">
          After the word{" "}
          <select value={ctx} onChange={(e) => setCtx(e.target.value)}>
            {[...counts.keys()].map((w) => (
              <option key={w}>{w}</option>
            ))}
          </select>
        </label>
        <Slider label="temperature" value={T} min={0.2} max={3} step={0.1} onChange={setT} />
      </Controls>
      <Bars label={`Next word after "${ctx}"`} items={d.map((x) => ({ label: x.t, value: x.p, hi: x === d[0] }))} f={(v) => `${fmt(v * 100, 0)}%`} />
      <Controls>
        <Btn primary onClick={sample}>
          Generate a sentence
        </Btn>
      </Controls>
      <Readout>{out.length ? out.join(" ") : "Press generate to sample 12 words."}</Readout>
    </Figure>
  );
}

/** interpretability: one prediction split into feature contributions. */
export function Contributions() {
  const feats: [string, number, number][] = [
    ["income (k$)", 0.04, 45],
    ["debt ratio", -3, 0.3],
    ["years employed", 0.12, 4],
    ["late payments", -0.8, 1],
  ]; // name, weight, average value
  const [x, setX] = useState([70, 0.5, 2, 3]);
  const bias = -0.4;
  const base = bias + feats.reduce((s, [, w, m]) => s + w * m, 0);
  const contrib = feats.map(([, w, m], i) => w * (x[i] - m));
  const z = base + contrib.reduce((a, b) => a + b, 0);
  const max = Math.max(1, ...contrib.map(Math.abs));
  return (
    <Figure title="Why did the model say that?" caption="For a linear model the explanation is exact: each feature pushes the score by weight × (value − average). Positive bars push towards approval, negative bars away. Methods such as SHAP generalise this idea of fair contributions to non-linear models.">
      <Controls>
        <Slider label="income (k$)" value={x[0]} min={10} max={150} step={5} onChange={(v) => setX([v, x[1], x[2], x[3]])} />
        <Slider label="debt ratio" value={x[1]} min={0} max={1} step={0.05} onChange={(v) => setX([x[0], v, x[2], x[3]])} />
        <Slider label="years employed" value={x[2]} min={0} max={20} step={1} onChange={(v) => setX([x[0], x[1], v, x[3]])} />
        <Slider label="late payments" value={x[3]} min={0} max={8} step={1} onChange={(v) => setX([x[0], x[1], x[2], v])} />
      </Controls>
      <Bars label="Contributions to the score" max={max} f={(v) => (v >= 0 ? "+" : "") + fmt(v, 2)} items={feats.map(([n], i) => ({ label: n, value: contrib[i], hi: Math.abs(contrib[i]) === max }))} />
      <Readout>
        average applicant score {fmt(base)} + contributions {fmt(z - base)} = {fmt(z)} → P(approve) = {fmt(sigmoid(z) * 100, 0)}%
      </Readout>
    </Figure>
  );
}

/** calibration-uncertainty: a reliability diagram and temperature scaling. */
export function Reliability() {
  const data = useMemo(() => {
    const r = rng(71);
    // an overconfident model: true probability is a softened version of its score
    return Array.from({ length: 2000 }, () => {
      const z = 3 * r.normal();
      const y = r.next() < sigmoid(z / 2.2) ? 1 : 0;
      return { z, y };
    });
  }, []);
  const [T, setT] = useState(1);
  const bins = 10;
  const B = Array.from({ length: bins }, () => ({ n: 0, conf: 0, acc: 0 }));
  for (const { z, y } of data) {
    const p = sigmoid(z / T);
    const b = Math.min(bins - 1, Math.floor(p * bins));
    B[b].n++;
    B[b].conf += p;
    B[b].acc += y;
  }
  const ece = B.reduce((s, b) => (b.n ? s + (b.n / data.length) * Math.abs(b.acc / b.n - b.conf / b.n) : s), 0);
  const s = scale(0, 1, 0, 1, 300, 300, { l: 40, r: 10, t: 10, b: 34 });
  return (
    <Figure title="Is 90% really 90%?" caption="Group predictions by confidence and check how often they were right. A calibrated model sits on the diagonal. This one is overconfident: its 90% predictions are right far less often. Temperature scaling divides the scores by one number T fitted on held-out data; T ≈ 2.2 fixes it here without changing a single ranking.">
      <Svg s={s} label={`Temperature ${fmt(T, 1)}: expected calibration error ${fmt(ece, 3)}.`}>
        <Axes s={s} xs={[0, 0.5, 1]} ys={[0, 0.5, 1]} xl="confidence" yl="accuracy" />
        <line className="ref" x1={s.x(0)} y1={s.y(0)} x2={s.x(1)} y2={s.y(1)} />
        {B.map((b, i) =>
          b.n ? <rect key={i} className="bar" x={s.x(i / bins) + 2} y={s.y(b.acc / b.n)} width={s.x(1 / bins) - s.x(0) - 4} height={s.y(0) - s.y(b.acc / b.n)} /> : null,
        )}
        {B.map((b, i) => (b.n ? <Mark key={`m${i}`} x={s.x(b.conf / b.n)} y={s.y(b.acc / b.n)} c={1} r={4} /> : null))}
      </Svg>
      <Controls>
        <Slider label="temperature T" value={T} min={0.5} max={4} step={0.1} onChange={setT} />
      </Controls>
      <Readout>expected calibration error {fmt(ece, 3)}</Readout>
    </Figure>
  );
}

/** causal-inference: Simpson's paradox. */
export function Simpson() {
  const groups = useMemo(() => {
    const r = rng(73);
    // within each group more exercise means lower cholesterol, but older groups exercise more and have higher cholesterol
    return [0, 1, 2, 3].map((g) =>
      Array.from({ length: 25 }, () => {
        const x = 2 + 2 * g + 1.5 * r.normal();
        return { x, y: 3 + 4 * g - 0.8 * (x - 2 - 2 * g) + 0.8 * r.normal(), g };
      }),
    );
  }, []);
  const [split, setSplit] = useState(false);
  const all = groups.flat();
  const fit = (pts: { x: number; y: number }[]) => {
    const mx = pts.reduce((a, p) => a + p.x, 0) / pts.length;
    const my = pts.reduce((a, p) => a + p.y, 0) / pts.length;
    const w = pts.reduce((a, p) => a + (p.x - mx) * (p.y - my), 0) / pts.reduce((a, p) => a + (p.x - mx) ** 2, 0);
    return { w, b: my - w * mx, lo: Math.min(...pts.map((p) => p.x)), hi: Math.max(...pts.map((p) => p.x)) };
  };
  const s = scale(-2, 12, -2, 20, 480, 300);
  const total = fit(all);
  const ages = ["20s", "30s", "40s", "50s"];
  return (
    <Figure title="Simpson's paradox" caption="Overall, people who exercise more seem to have higher cholesterol. Split by age and the trend reverses inside every group: older people both exercise more and have higher cholesterol. Age is a confounder. Which line answers 'does exercise help?' depends on the causal story, not on the data alone.">
      <Svg s={s} label={split ? `Within each age group the slope is negative.` : `Pooled slope ${fmt(total.w)}.`}>
        <Axes s={s} xs={[0, 5, 10]} ys={[0, 10, 20]} xl="hours of exercise per week" yl="cholesterol (scaled)" />
        {all.map((p, i) => (
          <Mark key={i} x={s.x(p.x)} y={s.y(p.y)} c={split ? p.g % 3 : 0} r={3.5} hollow={split && p.g === 3} />
        ))}
        {split ? (
          groups.map((g, i) => {
            const f = fit(g);
            return <line key={i} className="fit" x1={s.x(f.lo)} y1={s.y(f.b + f.w * f.lo)} x2={s.x(f.hi)} y2={s.y(f.b + f.w * f.hi)} />;
          })
        ) : (
          <line className="fit" x1={s.x(total.lo)} y1={s.y(total.b + total.w * total.lo)} x2={s.x(total.hi)} y2={s.y(total.b + total.w * total.hi)} />
        )}
      </Svg>
      <Controls>
        <div className="viz-choice" role="group" aria-label="View">
          <button type="button" aria-pressed={!split} onClick={() => setSplit(false)}>
            everyone together
          </button>
          <button type="button" aria-pressed={split} onClick={() => setSplit(true)}>
            split by age
          </button>
        </div>
      </Controls>
      <Readout>
        {split ? groups.map((g, i) => `${ages[i]}: slope ${fmt(fit(g).w)}`).join(" · ") : `pooled slope ${fmt(total.w)}`}
      </Readout>
    </Figure>
  );
}

/** ml-in-production: data drift quietly lowers accuracy. */
export function Drift() {
  const [shift, setShift] = useState(0);
  // the model was trained when feature x ~ N(0, 1) and labels follow x > 0; the live world moves its threshold
  const xs = linspace(-4, 6, 200);
  const train = (x: number) => Math.exp(-(x * x) / 2) / Math.sqrt(2 * Math.PI);
  const live = (x: number) => Math.exp(-((x - shift) ** 2) / 2) / Math.sqrt(2 * Math.PI);
  // the true boundary moves with half the shift; the model still uses 0
  const tb = shift / 2;
  const acc = xs.reduce((s, x, i) => (i ? s + live(x) * ((x > 0) === (x > tb) ? 1 : 0) * (xs[1] - xs[0]) : 0), 0);
  // population stability index over 10 bins of the training distribution
  const edges = linspace(-3, 3, 11);
  const cdf = (x: number, m: number) => 0.5 * (1 + erf((x - m) / Math.SQRT2));
  const psi = edges.slice(0, -1).reduce((s, e, i) => {
    const a = Math.max(cdf(edges[i + 1], 0) - cdf(e, 0), 1e-4);
    const b = Math.max(cdf(edges[i + 1], shift) - cdf(e, shift), 1e-4);
    return s + (b - a) * Math.log(b / a);
  }, 0);
  const s = scale(-4, 6, 0, 0.45, 480, 220);
  return (
    <Figure title="Drift after deployment" caption="A model is trained on one picture of the world (blue) and then the world moves (orange). Nothing crashes, but accuracy falls. Monitoring compares live inputs with the training data, for example with the population stability index (PSI); above about 0.25 is usually a reason to investigate and retrain.">
      <Svg s={s} label={`Shift ${fmt(shift, 1)}: accuracy ${fmt(acc * 100, 0)}%, PSI ${fmt(psi, 2)}.`}>
        <Axes s={s} xs={[-4, -2, 0, 2, 4, 6]} xl="feature value" />
        <path className="area c0" d={path(xs.map((x) => [s.x(x), s.y(train(x))])) + `L${s.x(6)},${s.y(0)}L${s.x(-4)},${s.y(0)}Z`} />
        <path className="area c1" d={path(xs.map((x) => [s.x(x), s.y(live(x))])) + `L${s.x(6)},${s.y(0)}L${s.x(-4)},${s.y(0)}Z`} />
        <line className="ref strong" x1={s.x(0)} y1={s.y(0)} x2={s.x(0)} y2={s.y(0.45)} />
      </Svg>
      <Controls>
        <Slider label="months since deployment (drift)" value={shift} min={0} max={3} step={0.1} onChange={setShift} show={(v) => `${fmt(v * 4, 0)} months`} />
      </Controls>
      <Readout>
        accuracy {fmt(acc * 100, 0)}% · PSI {fmt(psi, 2)} {psi > 0.25 ? "· retrain" : psi > 0.1 ? "· keep an eye on it" : "· stable"}
      </Readout>
    </Figure>
  );
}

/** error function (Abramowitz and Stegun 7.1.26), accurate to about 1e-7 */
function erf(x: number) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
}
