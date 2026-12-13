// Visuals for Part 2, Supervised learning.
import { useMemo, useState } from "react";
import { Axes, Bars, Btn, clamp, Clip, Controls, Figure, fmt, linspace, Mark, path, Readout, rng, scale, sigmoid, Slider, Svg } from "./kit.tsx";

// ---------- small numeric helpers
/** Solves A x = b by Gaussian elimination with partial pivoting (small systems only). */
function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c] || 1e-12;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const k = M[r][c] / d;
      for (let j = c; j <= n; j++) M[r][j] -= k * M[c][j];
    }
  }
  return M.map((r, i) => r[n] / (r[i] || 1e-12));
}
/** Least-squares polynomial fit with an optional ridge penalty on every coefficient but the intercept. */
function polyfit(xs: number[], ys: number[], deg: number, lambda = 0): number[] {
  const n = deg + 1;
  const A = Array.from({ length: n }, () => Array(n).fill(0));
  const b = Array(n).fill(0);
  xs.forEach((x, k) => {
    const pw = Array.from({ length: n }, (_, i) => x ** i);
    for (let i = 0; i < n; i++) {
      b[i] += pw[i] * ys[k];
      for (let j = 0; j < n; j++) A[i][j] += pw[i] * pw[j];
    }
  });
  for (let i = 1; i < n; i++) A[i][i] += lambda;
  return solve(A, b);
}
const polyval = (c: number[], x: number) => c.reduce((s, ci, i) => s + ci * x ** i, 0);
const mse = (c: number[], xs: number[], ys: number[]) => xs.reduce((s, x, i) => s + (polyval(c, x) - ys[i]) ** 2, 0) / xs.length;

/** Two Gaussian blobs, labelled 0 and 1. */
function blobs(seed: number, n: number, sep = 2.2, spread = 1): { x: number; y: number; c: number }[] {
  const r = rng(seed);
  return Array.from({ length: n }, (_, i) => {
    const c = i % 2;
    return { x: (c ? sep / 2 : -sep / 2) + spread * r.normal(), y: (c ? 0.6 : -0.6) * sep * 0.5 + spread * r.normal(), c };
  });
}

/** linear-regression: residuals as squares, and the least-squares answer. */
export function LeastSquares() {
  const data = useMemo(() => {
    const r = rng(11);
    return linspace(0.5, 9.5, 12).map((x) => [x, 1.2 + 0.6 * x + 1.1 * r.normal()] as const);
  }, []);
  const [w, setW] = useState(0.2);
  const [b, setB] = useState(3);
  const xs = data.map((d) => d[0]);
  const ys = data.map((d) => d[1]);
  const [b0, w0] = polyfit(xs, ys, 1);
  const sse = data.reduce((s, [x, y]) => s + (w * x + b - y) ** 2, 0);
  const sst = ys.reduce((s, y) => s + (y - ys.reduce((a, c) => a + c, 0) / ys.length) ** 2, 0);
  const s = scale(0, 10, 0, 9, 480, 300);
  return (
    <Figure title="Least squares, literally" caption="Each square's side is a residual, so its area is the squared error. Least squares makes the total area as small as possible; drag the sliders and watch the squares, then compare with the exact answer.">
      <Svg s={s} label={`Line y = ${fmt(w)}x + ${fmt(b)}; sum of squared errors ${fmt(sse, 1)}, R squared ${fmt(1 - sse / sst)}.`}>
        <Axes s={s} xs={[0, 2, 4, 6, 8, 10]} ys={[0, 3, 6, 9]} xl="x" yl="y" />
        <Clip s={s}>
          {data.map(([x, y], i) => {
            // a true square on screen: its side is the residual's length in pixels
            const side = Math.abs(s.y(y) - s.y(w * x + b));
            return <rect key={i} className="sq" x={s.x(x)} y={Math.min(s.y(y), s.y(w * x + b))} width={side} height={side} />;
          })}
          <line className="fit" x1={s.x(0)} y1={s.y(b)} x2={s.x(10)} y2={s.y(w * 10 + b)} />
        </Clip>
        {data.map(([x, y], i) => (
          <Mark key={i} x={s.x(x)} y={s.y(y)} />
        ))}
      </Svg>
      <Controls>
        <Slider label="slope w" value={w} min={-0.5} max={1.5} step={0.01} onChange={setW} />
        <Slider label="intercept b" value={b} min={-2} max={6} step={0.05} onChange={setB} />
        <Btn
          primary
          onClick={() => {
            setW(Number(w0.toFixed(2)));
            setB(Number(b0.toFixed(2)));
          }}
        >
          Least-squares answer
        </Btn>
      </Controls>
      <Readout>
        total squared error {fmt(sse, 1)} · R² = {fmt(1 - sse / sst)} · best possible: w = {fmt(w0)}, b = {fmt(b0)}
      </Readout>
    </Figure>
  );
}

const sineData = (seed: number, n: number) => {
  const r = rng(seed);
  return Array.from({ length: n }, () => {
    const x = r.range(-1, 1);
    return [x, Math.sin(Math.PI * x) + 0.25 * r.normal()] as const;
  });
};

/** bias-variance: polynomial degree against training and test error. */
export function PolyDegree() {
  const train = useMemo(() => sineData(4, 14), []);
  const test = useMemo(() => sineData(99, 200), []);
  const [deg, setDeg] = useState(3);
  const fitOf = (d: number) => polyfit(train.map((p) => p[0]), train.map((p) => p[1]), d, 1e-9);
  const c = fitOf(deg);
  const errs = useMemo(() => Array.from({ length: 12 }, (_, d) => {
    const cc = fitOf(d + 1);
    return [mse(cc, train.map((p) => p[0]), train.map((p) => p[1])), mse(cc, test.map((p) => p[0]), test.map((p) => p[1]))];
  }), []);
  const s = scale(-1, 1, -2, 2, 360, 260);
  const e = scale(1, 12, 0, 0.6, 260, 260, { l: 40, r: 10, t: 14, b: 32 });
  const curve = linspace(-1, 1, 200).map((x) => [s.x(x), s.y(clamp(polyval(c, x), -2.2, 2.2))] as [number, number]);
  return (
    <Figure title="Underfitting and overfitting" caption="Fourteen noisy points from a sine wave. A straight line is too simple (high bias); degree 12 threads every training point and swings wildly between them (high variance). The test error, on new points, is lowest in between." wide>
      <div className="viz-split">
        <Svg s={s} label={`Polynomial of degree ${deg}: training error ${fmt(errs[deg - 1][0], 3)}, test error ${fmt(errs[deg - 1][1], 3)}.`}>
          <Axes s={s} xl="x" yl="y" />
          <path className="curve faint" d={path(linspace(-1, 1, 100).map((x) => [s.x(x), s.y(Math.sin(Math.PI * x))]))} />
          <Clip s={s}>
            <path className="fit-path" d={path(curve)} />
          </Clip>
          {train.map(([x, y], i) => (
            <Mark key={i} x={s.x(x)} y={s.y(y)} />
          ))}
        </Svg>
        <Svg s={e} label="Training and test error for degrees 1 to 12.">
          <Axes s={e} xs={[1, 4, 8, 12]} ys={[0, 0.3, 0.6]} xl="degree" yl="error" />
          <path className="curve" d={path(errs.map(([tr], i) => [e.x(i + 1), e.y(Math.min(tr, 0.6))]))} />
          <path className="curve c1" d={path(errs.map(([, te], i) => [e.x(i + 1), e.y(Math.min(te, 0.6))]))} />
          <line className="ref" x1={e.x(deg)} y1={e.y(0)} x2={e.x(deg)} y2={e.y(0.6)} />
          <text className="small-label" x={e.x(12) - 4} y={e.y(Math.min(errs[11][1], 0.6)) - 6} textAnchor="end">
            test
          </text>
          <text className="small-label" x={e.x(12) - 4} y={e.y(errs[11][0]) - 6} textAnchor="end">
            train
          </text>
        </Svg>
      </div>
      <Controls>
        <Slider label="degree" value={deg} min={1} max={12} step={1} onChange={setDeg} />
      </Controls>
      <Readout>
        training error {fmt(errs[deg - 1][0], 3)} · test error {fmt(errs[deg - 1][1], 3)}
      </Readout>
    </Figure>
  );
}

/** regularization: ridge shrinks a wiggly degree-10 fit. */
export function RidgePath() {
  const train = useMemo(() => sineData(4, 14), []);
  const [logL, setLogL] = useState(-6);
  const lambda = 10 ** logL;
  const c = polyfit(train.map((p) => p[0]), train.map((p) => p[1]), 10, lambda);
  const s = scale(-1, 1, -2, 2, 360, 260);
  const norm = Math.sqrt(c.slice(1).reduce((a, v) => a + v * v, 0));
  return (
    <Figure title="Ridge regression shrinks the weights" caption="The same fourteen points and a degree-10 polynomial. A larger λ charges more for big weights, so the curve calms down; too large and it flattens into a line that misses the shape.">
      <div className="viz-split">
        <Svg s={s} label={`Ridge with lambda ${lambda.toExponential(0)}; weight norm ${fmt(norm, 1)}.`}>
          <Axes s={s} xl="x" yl="y" />
          <path className="curve faint" d={path(linspace(-1, 1, 100).map((x) => [s.x(x), s.y(Math.sin(Math.PI * x))]))} />
          <Clip s={s}>
            <path className="fit-path" d={path(linspace(-1, 1, 200).map((x) => [s.x(x), s.y(clamp(polyval(c, x), -2.5, 2.5))]))} />
          </Clip>
          {train.map(([x, y], i) => (
            <Mark key={i} x={s.x(x)} y={s.y(y)} />
          ))}
        </Svg>
        <Bars label="Weights" max={Math.max(1, ...c.slice(1).map(Math.abs))} f={(v) => fmt(v, 1)} items={c.slice(1).map((v, i) => ({ label: `w${i + 1}`, value: v }))} />
      </div>
      <Controls>
        <Slider label="λ" value={logL} min={-8} max={1} step={0.25} onChange={setLogL} show={(v) => (10 ** v).toExponential(0)} />
      </Controls>
      <Readout>‖w‖ = {fmt(norm, 2)}</Readout>
    </Figure>
  );
}

/** logistic-regression: a sigmoid over two classes on one feature, and its log loss. */
export function Sigmoid1D() {
  const data = useMemo(() => {
    const r = rng(8);
    return Array.from({ length: 30 }, (_, i) => {
      const c = i % 2;
      return [(c ? 1.2 : -1.2) + 1.1 * r.normal(), c] as const;
    });
  }, []);
  const [w, setW] = useState(1);
  const [b, setB] = useState(0);
  const loss = data.reduce((s, [x, y]) => {
    const p = clamp(sigmoid(w * x + b), 1e-9, 1 - 1e-9);
    return s - (y * Math.log(p) + (1 - y) * Math.log(1 - p));
  }, 0) / data.length;
  const acc = data.filter(([x, y]) => (sigmoid(w * x + b) >= 0.5 ? 1 : 0) === y).length / data.length;
  const s = scale(-4, 4, -0.1, 1.1, 480, 260);
  const boundary = -b / w;
  return (
    <Figure title="Logistic regression on one feature" caption="Circles are class 0 (drawn at 0), squares class 1 (drawn at 1). The curve is the predicted probability of class 1. The weight sets how sharp the step is, the bias moves it; log loss punishes confident mistakes hardest.">
      <Svg s={s} label={`p = sigmoid(${fmt(w)} x + ${fmt(b)}); log loss ${fmt(loss, 3)}, accuracy ${fmt(acc * 100, 0)}%.`}>
        <Axes s={s} xs={[-4, -2, 0, 2, 4]} ys={[0, 0.5, 1]} xl="x" yl="P(y = 1)" />
        <line className="ref" x1={s.x(-4)} y1={s.y(0.5)} x2={s.x(4)} y2={s.y(0.5)} />
        {Math.abs(boundary) < 4 && <line className="ref strong" x1={s.x(boundary)} y1={s.y(-0.1)} x2={s.x(boundary)} y2={s.y(1.1)} />}
        <path className="fit-path" d={path(linspace(-4, 4, 150).map((x) => [s.x(x), s.y(sigmoid(w * x + b))]))} />
        {data.map(([x, y], i) => (
          <Mark key={i} x={s.x(x)} y={s.y(y)} c={y} />
        ))}
      </Svg>
      <Controls>
        <Slider label="weight w" value={w} min={0.1} max={6} step={0.1} onChange={setW} />
        <Slider label="bias b" value={b} min={-4} max={4} step={0.1} onChange={setB} />
      </Controls>
      <Readout>
        log loss {fmt(loss, 3)} · accuracy {fmt(acc * 100, 0)}% · decision boundary at x = {fmt(boundary)}
      </Readout>
    </Figure>
  );
}

/** softmax-regression: logits to probabilities, with temperature. */
export function Softmax() {
  const [z, setZ] = useState([2, 1, -0.5]);
  const [T, setT] = useState(1);
  const ex = z.map((v) => Math.exp(v / T));
  const sum = ex.reduce((a, b) => a + b, 0);
  const p = ex.map((v) => v / sum);
  const names = ["cat", "dog", "bird"];
  return (
    <Figure title="Softmax turns scores into probabilities" caption="Softmax exponentiates each score and divides by the total, so the outputs are positive and add up to 1. Adding the same number to every score changes nothing. Temperature divides the scores first: low temperature sharpens the winner, high temperature spreads probability out.">
      <Controls>
        {z.map((v, i) => (
          <Slider key={i} label={`score for ${names[i]}`} value={v} min={-4} max={4} step={0.1} onChange={(x) => setZ(z.map((o, j) => (j === i ? x : o)))} />
        ))}
        <Slider label="temperature" value={T} min={0.2} max={5} step={0.1} onChange={setT} />
        <Btn onClick={() => setZ(z.map((v) => v + 1))}>Add 1 to every score</Btn>
      </Controls>
      <Bars label="Probabilities" items={p.map((v, i) => ({ label: names[i], value: v, hi: v === Math.max(...p) }))} f={(v) => `${fmt(v * 100, 1)}%`} />
    </Figure>
  );
}

/** evaluation-metrics: one threshold, the confusion matrix, and the ROC curve. */
export function Threshold() {
  const scores = useMemo(() => {
    const r = rng(21);
    return Array.from({ length: 400 }, (_, i) => {
      const c = i < 100 ? 1 : 0; // 25% positives
      return { c, s: sigmoid((c ? 1.1 : -1.1) + 1.2 * r.normal()) };
    });
  }, []);
  const [t, setT] = useState(0.5);
  const count = (th: number) => {
    let tp = 0, fp = 0, fn = 0, tn = 0;
    for (const { c, s } of scores) {
      if (s >= th) c ? tp++ : fp++;
      else c ? fn++ : tn++;
    }
    return { tp, fp, fn, tn };
  };
  const { tp, fp, fn, tn } = count(t);
  const prec = tp + fp ? tp / (tp + fp) : 1;
  const rec = tp / (tp + fn);
  const f1 = prec + rec ? (2 * prec * rec) / (prec + rec) : 0;
  const roc = linspace(1, 0, 60).map((th) => {
    const k = count(th);
    return [k.fp / (k.fp + k.tn), k.tp / (k.tp + k.fn)] as [number, number];
  });
  const auc = roc.reduce((a, [x, y], i) => (i ? a + (x - roc[i - 1][0]) * (y + roc[i - 1][1]) / 2 : 0), 0);
  const h = scale(0, 1, 0, 1, 300, 220);
  const r = scale(0, 1, 0, 1, 220, 220, { l: 34, r: 10, t: 10, b: 30 });
  const bins = 20;
  const hist = [0, 1].map((c) => {
    const k = Array(bins).fill(0);
    scores.filter((x) => x.c === c).forEach((x) => k[Math.min(bins - 1, Math.floor(x.s * bins))]++);
    return k;
  });
  const top = Math.max(...hist[0], ...hist[1]);
  return (
    <Figure title="One threshold, many metrics" caption="The model gives each example a score. Everything to the right of the threshold is called positive. Moving it trades false positives for false negatives; the ROC curve traces every threshold at once, and its area (AUC) does not depend on the threshold at all." wide>
      <div className="viz-split">
        <Svg s={h} label={`Threshold ${fmt(t)}: ${tp} true positives, ${fp} false positives, ${fn} false negatives, ${tn} true negatives.`}>
          <Axes s={h} xs={[0, 0.5, 1]} xl="score" />
          {hist.map((k, c) =>
            k.map((n, i) => <rect key={`${c}-${i}`} className={`bar c${c} see-through`} x={h.x(i / bins) + 1} y={h.y((n / top) * 0.95)} width={h.x(1 / bins) - h.x(0) - 2} height={h.y(0) - h.y((n / top) * 0.95)} />),
          )}
          <line className="ref strong" x1={h.x(t)} y1={h.y(0)} x2={h.x(t)} y2={h.y(1)} />
        </Svg>
        <Svg s={r} label={`ROC curve, AUC ${fmt(auc, 3)}.`}>
          <Axes s={r} xs={[0, 1]} ys={[0, 1]} xl="false positive rate" yl="true positive rate" />
          <line className="ref" x1={r.x(0)} y1={r.y(0)} x2={r.x(1)} y2={r.y(1)} />
          <path className="fit-path" d={path(roc.map(([x, y]) => [r.x(x), r.y(y)]))} />
          <Mark x={r.x(fp / (fp + tn))} y={r.y(rec)} r={6} />
        </Svg>
      </div>
      <Controls>
        <Slider label="threshold" value={t} min={0.02} max={0.98} step={0.01} onChange={setT} />
      </Controls>
      <table className="viz-table confusion">
        <caption className="sr-only">Confusion matrix</caption>
        <thead>
          <tr>
            <th />
            <th scope="col">predicted positive</th>
            <th scope="col">predicted negative</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">actually positive</th>
            <td>TP {tp}</td>
            <td>FN {fn}</td>
          </tr>
          <tr>
            <th scope="row">actually negative</th>
            <td>FP {fp}</td>
            <td>TN {tn}</td>
          </tr>
        </tbody>
      </table>
      <Readout>
        precision {fmt(prec)} · recall {fmt(rec)} · F1 {fmt(f1)} · accuracy {fmt((tp + tn) / 400)} · AUC {fmt(auc, 3)}
      </Readout>
    </Figure>
  );
}

/** cross-validation: which rows each fold trains and validates on. */
export function KFold() {
  const [k, setK] = useState(5);
  const n = 20;
  const W = 500;
  const cw = (W - 80) / n;
  return (
    <Figure title="k-fold cross-validation" caption="The data is cut into k folds. Each round trains on k − 1 folds (pale) and validates on the remaining one (dark), so every example is used for validation exactly once. The k scores are averaged.">
      <Svg s={{ W, H: 26 * k + 20 }} label={`${k} folds over ${n} examples.`}>
        {Array.from({ length: k }, (_, round) => (
          <g key={round}>
            <text className="small-label" x={4} y={24 + round * 26}>
              round {round + 1}
            </text>
            {Array.from({ length: n }, (_, i) => {
              const fold = Math.floor((i * k) / n);
              return <rect key={i} className={fold === round ? "cell val" : "cell train"} x={76 + i * cw} y={10 + round * 26} width={cw - 2} height="18" />;
            })}
          </g>
        ))}
      </Svg>
      <Controls>
        <Slider label="k" value={k} min={2} max={10} step={1} onChange={setK} />
      </Controls>
      <Readout>
        each round trains on {Math.round((n * (k - 1)) / k)} of {n} examples and validates on {Math.round(n / k)}
      </Readout>
    </Figure>
  );
}

/** knn: move a query point and see its k nearest neighbours vote. */
export function KNN() {
  const data = useMemo(() => {
    const r = rng(5);
    return Array.from({ length: 60 }, (_, i) => {
      const c = i % 3;
      const cx = [-1.4, 1.4, 0][c];
      const cy = [-0.8, -0.8, 1.4][c];
      return { x: cx + 0.9 * r.normal(), y: cy + 0.9 * r.normal(), c };
    });
  }, []);
  const [q, setQ] = useState({ x: 0.2, y: 0 });
  const [k, setK] = useState(5);
  const s = scale(-3.5, 3.5, -3, 3, 480, 320);
  const near = [...data].map((d) => ({ ...d, dist: Math.hypot(d.x - q.x, d.y - q.y) })).sort((a, b) => a.dist - b.dist).slice(0, k);
  const votes = [0, 1, 2].map((c) => near.filter((d) => d.c === c).length);
  const win = votes.indexOf(Math.max(...votes));
  return (
    <Figure title="k nearest neighbours" caption="Click to move the query (the large hollow mark). Its k closest training points vote. Small k follows every local wiggle and noisy point; large k smooths the boundary but can be outvoted by the bigger class.">
      <Svg s={s} label={`Query at (${fmt(q.x)}, ${fmt(q.y)}); with k = ${k} the votes are ${votes.join(", ")}, predicted class ${win + 1}.`} onPointer={(x, y) => setQ({ x: clamp(s.ix(x), -3.5, 3.5), y: clamp(s.iy(y), -3, 3) })}>
        <circle className="reach" cx={s.x(q.x)} cy={s.y(q.y)} r={s.x(near[near.length - 1].dist) - s.x(0)} />
        {near.map((d, i) => (
          <line key={i} className="link" x1={s.x(q.x)} y1={s.y(q.y)} x2={s.x(d.x)} y2={s.y(d.y)} />
        ))}
        {data.map((d, i) => (
          <Mark key={i} x={s.x(d.x)} y={s.y(d.y)} c={d.c} r={4} />
        ))}
        <Mark x={s.x(q.x)} y={s.y(q.y)} c={win} r={9} hollow />
      </Svg>
      <Controls>
        <Slider label="k" value={k} min={1} max={25} step={2} onChange={setK} />
        <Slider label="query x" value={q.x} min={-3.5} max={3.5} step={0.1} onChange={(x) => setQ({ ...q, x })} />
        <Slider label="query y" value={q.y} min={-3} max={3} step={0.1} onChange={(y) => setQ({ ...q, y })} />
      </Controls>
      <Readout>
        votes: circles {votes[0]}, squares {votes[1]}, triangles {votes[2]} → {["circle", "square", "triangle"][win]}
      </Readout>
    </Figure>
  );
}

/** naive-bayes: spam filtering with a few words. */
export function NaiveBayes() {
  const words: [string, number, number][] = [
    ["free", 0.45, 0.04],
    ["winner", 0.3, 0.01],
    ["meeting", 0.03, 0.25],
    ["invoice", 0.08, 0.12],
    ["click", 0.4, 0.06],
  ]; // word, P(word | spam), P(word | ham)
  const [on, setOn] = useState([true, false, false, false, true]);
  const [prior, setPrior] = useState(0.3);
  let ls = Math.log(prior);
  let lh = Math.log(1 - prior);
  words.forEach(([, ps, ph], i) => {
    ls += Math.log(on[i] ? ps : 1 - ps);
    lh += Math.log(on[i] ? ph : 1 - ph);
  });
  const p = 1 / (1 + Math.exp(lh - ls));
  return (
    <Figure title="Naive Bayes reads an email" caption="Tick the words the email contains. Naive Bayes multiplies the prior by one likelihood per word, pretending the words are independent given the class, and compares the two products. Adding logs instead of multiplying keeps tiny numbers from vanishing.">
      <fieldset className="viz-checks">
        <legend>Words in the email</legend>
        {words.map(([w, ps, ph], i) => (
          <label key={w}>
            <input type="checkbox" checked={on[i]} onChange={() => setOn(on.map((v, j) => (j === i ? !v : v)))} /> {w}{" "}
            <span className="muted small">
              (spam {fmt(ps * 100, 0)}%, normal {fmt(ph * 100, 0)}%)
            </span>
          </label>
        ))}
      </fieldset>
      <Controls>
        <Slider label="P(spam) before reading" value={prior} min={0.05} max={0.95} step={0.05} onChange={setPrior} show={(v) => `${fmt(v * 100, 0)}%`} />
      </Controls>
      <Bars
        label="Posterior"
        items={[
          { label: "spam", value: p, hi: p >= 0.5 },
          { label: "normal", value: 1 - p, hi: p < 0.5 },
        ]}
        f={(v) => `${fmt(v * 100, 1)}%`}
      />
      <Readout>
        log P(spam, words) = {fmt(ls)} · log P(normal, words) = {fmt(lh)}
      </Readout>
    </Figure>
  );
}

const gini = (n0: number, n1: number) => {
  const n = n0 + n1;
  return n ? 1 - (n0 / n) ** 2 - (n1 / n) ** 2 : 0;
};

/** decision-trees: choosing a split by impurity. */
export function TreeSplit() {
  const data = useMemo(() => blobs(13, 40, 2.2, 1), []);
  const [axis, setAxis] = useState<"x" | "y">("x");
  const [t, setT] = useState(0.5);
  const score = (ax: "x" | "y", th: number) => {
    const L = data.filter((d) => d[ax] < th);
    const R = data.filter((d) => d[ax] >= th);
    const c = (arr: typeof data) => [arr.filter((d) => d.c === 0).length, arr.filter((d) => d.c === 1).length] as const;
    const [l0, l1] = c(L);
    const [r0, r1] = c(R);
    return { L: [l0, l1], R: [r0, r1], w: (L.length * gini(l0, l1) + R.length * gini(r0, r1)) / data.length };
  };
  const cur = score(axis, t);
  const best = (["x", "y"] as const).flatMap((ax) => linspace(-3, 3, 121).map((th) => ({ ax, th, w: score(ax, th).w }))).sort((a, b) => a.w - b.w)[0];
  const s = scale(-3.5, 3.5, -3, 3, 420, 300);
  return (
    <Figure title="Choosing a split" caption="A tree asks one yes/no question at a time. For every feature and threshold it measures how mixed the two sides are (Gini impurity: 0 means pure) and keeps the split with the lowest weighted impurity.">
      <Svg s={s} label={`Split ${axis} < ${fmt(t)}: weighted Gini ${fmt(cur.w, 3)}.`}>
        <Axes s={s} xl="x" yl="y" />
        {axis === "x" ? <line className="split" x1={s.x(t)} y1={s.y(-3)} x2={s.x(t)} y2={s.y(3)} /> : <line className="split" x1={s.x(-3.5)} y1={s.y(t)} x2={s.x(3.5)} y2={s.y(t)} />}
        {data.map((d, i) => (
          <Mark key={i} x={s.x(d.x)} y={s.y(d.y)} c={d.c} />
        ))}
      </Svg>
      <Controls>
        <div className="viz-choice" role="group" aria-label="Feature">
          <button type="button" aria-pressed={axis === "x"} onClick={() => setAxis("x")}>
            split on x
          </button>
          <button type="button" aria-pressed={axis === "y"} onClick={() => setAxis("y")}>
            split on y
          </button>
        </div>
        <Slider label="threshold" value={t} min={-3} max={3} step={0.05} onChange={setT} />
        <Btn
          primary
          onClick={() => {
            setAxis(best.ax);
            setT(Number(best.th.toFixed(2)));
          }}
        >
          Find the best split
        </Btn>
      </Controls>
      <Readout>
        left: {cur.L[0]} circles, {cur.L[1]} squares (Gini {fmt(gini(cur.L[0], cur.L[1]), 3)}) · right: {cur.R[0]} circles, {cur.R[1]} squares (Gini {fmt(gini(cur.R[0], cur.R[1]), 3)}) · weighted {fmt(cur.w, 3)}
      </Readout>
    </Figure>
  );
}

/** random-forests: many trees on bootstrap samples, one vote. */
export function Bagging() {
  const data = useMemo(() => blobs(17, 60, 1.6, 1.1), []);
  const [trees, setTrees] = useState(1);
  // each "tree" is a depth-2 stump pair fitted on a bootstrap sample with a random feature
  const forest = useMemo(() => {
    const r = rng(23);
    return Array.from({ length: 50 }, () => {
      const sample = Array.from({ length: data.length }, () => data[r.int(data.length)]);
      const ax: "x" | "y" = r.next() < 0.5 ? "x" : "y";
      let best = { th: 0, w: 9, left: 0, right: 1 };
      for (const th of linspace(-3, 3, 61)) {
        const L = sample.filter((d) => d[ax] < th);
        const R = sample.filter((d) => d[ax] >= th);
        const l1 = L.filter((d) => d.c).length;
        const r1 = R.filter((d) => d.c).length;
        const w = (L.length * gini(L.length - l1, l1) + R.length * gini(R.length - r1, r1)) / sample.length;
        if (w < best.w) best = { th, w, left: l1 * 2 >= L.length ? 1 : 0, right: r1 * 2 >= R.length ? 1 : 0 };
      }
      return { ax, ...best };
    });
  }, [data]);
  const vote = (x: number, y: number) => forest.slice(0, trees).reduce((s, t) => s + ((t.ax === "x" ? x : y) < t.th ? t.left : t.right), 0) / trees;
  const s = scale(-3.5, 3.5, -3, 3, 420, 300);
  const n = 28;
  const cells = [];
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const x = -3.5 + ((i + 0.5) * 7) / n;
      const y = -3 + ((j + 0.5) * 6) / n;
      const v = vote(x, y);
      cells.push(<rect key={`${i}-${j}`} className={v >= 0.5 ? "region c1" : "region c0"} style={{ opacity: 0.06 + 0.4 * Math.abs(v - 0.5) * 2 }} x={s.x(-3.5 + (i * 7) / n)} y={s.y(-3 + ((j + 1) * 6) / n)} width={s.x(7 / n) - s.x(0) + 0.5} height={s.y(0) - s.y(6 / n) + 0.5} />);
    }
  const acc = data.filter((d) => (vote(d.x, d.y) >= 0.5 ? 1 : 0) === d.c).length / data.length;
  return (
    <Figure title="A forest votes" caption="Each tree here is a single split, trained on a bootstrap sample (drawn with replacement) and on a random feature. One tree draws a crude straight cut; averaging many different trees gives a smoother, steadier boundary. The shading is how sure the vote is.">
      <Svg s={s} label={`${trees} trees, training accuracy ${fmt(acc * 100, 0)}%.`}>
        <g aria-hidden="true">{cells}</g>
        {data.map((d, i) => (
          <Mark key={i} x={s.x(d.x)} y={s.y(d.y)} c={d.c} r={4} />
        ))}
      </Svg>
      <Controls>
        <Slider label="trees" value={trees} min={1} max={50} step={1} onChange={setTrees} />
      </Controls>
      <Readout>
        {trees} tree{trees === 1 ? "" : "s"} · training accuracy {fmt(acc * 100, 0)}%
      </Readout>
    </Figure>
  );
}

/** boosting: each new stump fits what the previous ones got wrong. */
export function Boosting() {
  const data = useMemo(() => {
    const r = rng(31);
    return linspace(0, 10, 40).map((x) => [x, Math.sin(x * 0.8) * 2 + 0.3 * x + 0.35 * r.normal()] as const);
  }, []);
  const [rounds, setRounds] = useState(0);
  const [lr, setLr] = useState(0.5);
  const model = useMemo(() => {
    const mean = data.reduce((a, d) => a + d[1], 0) / data.length;
    const stumps: { th: number; l: number; r: number }[] = [];
    let pred = data.map(() => mean);
    for (let k = 0; k < 60; k++) {
      const res = data.map((d, i) => d[1] - pred[i]);
      let best = { th: 0, l: 0, r: 0, e: Infinity };
      for (let i = 1; i < data.length; i++) {
        const th = (data[i - 1][0] + data[i][0]) / 2;
        const L = res.slice(0, i);
        const R = res.slice(i);
        const l = L.reduce((a, b) => a + b, 0) / L.length;
        const r = R.reduce((a, b) => a + b, 0) / R.length;
        const e = L.reduce((a, b) => a + (b - l) ** 2, 0) + R.reduce((a, b) => a + (b - r) ** 2, 0);
        if (e < best.e) best = { th, l, r, e };
      }
      stumps.push(best);
      pred = pred.map((p, i) => p + lr * (data[i][0] < best.th ? best.l : best.r));
    }
    return { mean, stumps };
  }, [data, lr]);
  const f = (x: number) => model.stumps.slice(0, rounds).reduce((s, st) => s + lr * (x < st.th ? st.l : st.r), model.mean);
  const err = data.reduce((s, [x, y]) => s + (y - f(x)) ** 2, 0) / data.length;
  const s = scale(0, 10, -2, 6, 480, 280);
  return (
    <Figure title="Boosting adds small corrections" caption="Start from the average. Each round fits one split (a stump) to the residuals, the part still unexplained, and adds a shrunk copy of it. The step function climbs towards the data; the learning rate trades speed for stability.">
      <Svg s={s} label={`${rounds} rounds, mean squared error ${fmt(err, 3)}.`}>
        <Axes s={s} xs={[0, 5, 10]} ys={[-2, 0, 2, 4, 6]} xl="x" yl="y" />
        {data.map(([x, y], i) => (
          <line key={`r${i}`} className="residual" x1={s.x(x)} y1={s.y(y)} x2={s.x(x)} y2={s.y(f(x))} />
        ))}
        <path className="fit-path" d={path(linspace(0, 10, 400).map((x) => [s.x(x), s.y(f(x))]))} />
        {data.map(([x, y], i) => (
          <Mark key={i} x={s.x(x)} y={s.y(y)} r={3.5} />
        ))}
      </Svg>
      <Controls>
        <Btn primary onClick={() => setRounds(Math.min(60, rounds + 1))}>
          Add one stump
        </Btn>
        <Btn onClick={() => setRounds(Math.min(60, rounds + 10))}>Add 10</Btn>
        <Btn onClick={() => setRounds(0)}>Start again</Btn>
        <Slider label="learning rate" value={lr} min={0.1} max={1} step={0.1} onChange={setLr} />
      </Controls>
      <Readout>
        {rounds} stumps · mean squared error {fmt(err, 3)}
      </Readout>
    </Figure>
  );
}

/** svm: the widest street between two classes. */
export function SVMMargin() {
  const data = useMemo(() => blobs(41, 30, 3.6, 0.7), []);
  const [ang, setAng] = useState(30);
  const [off, setOff] = useState(0);
  const margin = (a: number, o: number) => {
    const w = [Math.cos((a * Math.PI) / 180), Math.sin((a * Math.PI) / 180)];
    let m = Infinity;
    let ok = true;
    for (const d of data) {
      const v = (w[0] * d.x + w[1] * d.y - o) * (d.c ? 1 : -1);
      if (v <= 0) ok = false;
      m = Math.min(m, v);
    }
    return { w, m: ok ? m : -1 };
  };
  const cur = margin(ang, off);
  const best = () => {
    let b = { a: 0, o: 0, m: -Infinity };
    for (let a = 0; a < 360; a += 1)
      for (let o = -2; o <= 2; o += 0.05) {
        const { m } = margin(a, o);
        if (m > b.m) b = { a, o, m };
      }
    setAng(b.a);
    setOff(Number(b.o.toFixed(2)));
  };
  const s = scale(-4, 4, -3, 3, 480, 300);
  const [wx, wy] = cur.w;
  const lineAt = (o: number) => {
    // points on w·x = o, far along the direction perpendicular to w
    const px = wx * o;
    const py = wy * o;
    return [s.x(px - 10 * wy), s.y(py + 10 * wx), s.x(px + 10 * wy), s.y(py - 10 * wx)];
  };
  const [a1, b1, c1, d1] = lineAt(off);
  const sv = data.filter((d) => cur.m > 0 && Math.abs((wx * d.x + wy * d.y - off) * (d.c ? 1 : -1) - cur.m) < 1e-6);
  return (
    <Figure title="The maximum-margin line" caption="Many lines separate the two classes. The SVM picks the one with the widest empty street around it. Only the points on the edge of the street (the support vectors, ringed) decide where it goes; moving any other point changes nothing.">
      <Svg s={s} label={cur.m > 0 ? `Separating line with margin ${fmt(cur.m)}.` : "This line misclassifies some points."}>
        <defs>
          <clipPath id="svm-clip">
            <rect x={s.m.l} y={s.m.t} width={s.W - s.m.l - s.m.r} height={s.H - s.m.t - s.m.b} />
          </clipPath>
        </defs>
        <g clipPath="url(#svm-clip)">
          {cur.m > 0 &&
            [cur.m, -cur.m].map((m, i) => {
              const [x1, y1, x2, y2] = lineAt(off + m);
              return <line key={i} className="ref" x1={x1} y1={y1} x2={x2} y2={y2} />;
            })}
          <line className="split" x1={a1} y1={b1} x2={c1} y2={d1} />
        </g>
        {data.map((d, i) => (
          <Mark key={i} x={s.x(d.x)} y={s.y(d.y)} c={d.c} />
        ))}
        {sv.map((d, i) => (
          <circle key={`sv${i}`} className="ring" cx={s.x(d.x)} cy={s.y(d.y)} r={9} />
        ))}
      </Svg>
      <Controls>
        <Slider label="direction" value={ang} min={0} max={359} step={1} onChange={setAng} show={(v) => `${v}°`} />
        <Slider label="offset" value={off} min={-2} max={2} step={0.05} onChange={setOff} />
        <Btn primary onClick={best}>
          Widest street
        </Btn>
      </Controls>
      <Readout>{cur.m > 0 ? <>margin {fmt(cur.m)} on each side · {sv.length} support vectors</> : <span className="bad-text">Some points are on the wrong side.</span>}</Readout>
    </Figure>
  );
}
