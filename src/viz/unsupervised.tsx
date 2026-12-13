// Visuals for Part 3, Unsupervised learning.
import { useMemo, useState } from "react";
import { Axes, Btn, clamp, Clip, Controls, Figure, fmt, linspace, Mark, path, Readout, rng, scale, Slider, Svg } from "./kit.tsx";

type P = { x: number; y: number };

/** Three loose clusters, the same on every visit. */
function clusters(seed: number, n: number, spread = 0.7): P[] {
  const r = rng(seed);
  const centres = [[-1.6, -0.9], [1.5, -0.6], [0, 1.6]];
  return Array.from({ length: n }, (_, i) => {
    const [cx, cy] = centres[i % 3];
    return { x: cx + spread * r.normal(), y: cy + spread * r.normal() };
  });
}

/** k-means: assign, then move, one half-step at a time. */
export function KMeans() {
  const data = useMemo(() => clusters(2, 90), []);
  const [k, setK] = useState(3);
  const [seed, setSeed] = useState(1);
  const start = (kk: number, sd: number) => {
    const r = rng(sd * 97);
    return Array.from({ length: kk }, () => data[r.int(data.length)]).map((p) => ({ ...p }));
  };
  const [cent, setCent] = useState<P[]>(() => start(3, 1));
  const [phase, setPhase] = useState<"assign" | "move">("assign");
  const [iter, setIter] = useState(0);
  const nearest = (p: P, cs: P[]) => cs.reduce((b, c, i) => ((p.x - c.x) ** 2 + (p.y - c.y) ** 2 < (p.x - cs[b].x) ** 2 + (p.y - cs[b].y) ** 2 ? i : b), 0);
  const labels = data.map((p) => nearest(p, cent));
  const inertia = data.reduce((s, p, i) => s + (p.x - cent[labels[i]].x) ** 2 + (p.y - cent[labels[i]].y) ** 2, 0);
  const step = () => {
    if (phase === "assign") setPhase("move");
    else {
      setCent(cent.map((c, j) => {
        const mine = data.filter((_, i) => labels[i] === j);
        return mine.length ? { x: mine.reduce((a, p) => a + p.x, 0) / mine.length, y: mine.reduce((a, p) => a + p.y, 0) / mine.length } : c;
      }));
      setPhase("assign");
      setIter(iter + 1);
    }
  };
  const reset = (kk: number, sd: number) => {
    setCent(start(kk, sd));
    setPhase("assign");
    setIter(0);
  };
  const s = scale(-4, 4, -3, 3.6, 480, 320);
  return (
    <Figure title="k-means, step by step" caption="Two steps repeat: give every point to its nearest centre, then move each centre to the mean of its points. The total squared distance (inertia) never goes up, so it stops, but where it stops depends on the starting centres. Try another start.">
      <Svg s={s} label={`k-means with k = ${k}, iteration ${iter}, inertia ${fmt(inertia, 1)}.`}>
        {phase === "move" &&
          data.map((p, i) => <line key={`l${i}`} className="link" x1={s.x(p.x)} y1={s.y(p.y)} x2={s.x(cent[labels[i]].x)} y2={s.y(cent[labels[i]].y)} />)}
        {data.map((p, i) => (
          <Mark key={i} x={s.x(p.x)} y={s.y(p.y)} c={labels[i] % 3} r={3.5} className={labels[i] >= 3 ? "extra" : ""} />
        ))}
        {cent.map((c, j) => (
          <g key={`c${j}`} className="centroid">
            <circle cx={s.x(c.x)} cy={s.y(c.y)} r={10} />
            <text x={s.x(c.x)} y={s.y(c.y) + 4} textAnchor="middle">
              {j + 1}
            </text>
          </g>
        ))}
      </Svg>
      <Controls>
        <Btn primary onClick={step}>
          {phase === "assign" ? "Assign points" : "Move centres"}
        </Btn>
        <Btn
          onClick={() => {
            setSeed(seed + 1);
            reset(k, seed + 1);
          }}
        >
          Another start
        </Btn>
        <Slider
          label="k"
          value={k}
          min={1}
          max={6}
          step={1}
          onChange={(v) => {
            setK(v);
            reset(v, seed);
          }}
        />
      </Controls>
      <Readout>
        iteration {iter} · inertia {fmt(inertia, 1)}
      </Readout>
    </Figure>
  );
}

/** hierarchical-dbscan: DBSCAN's core, border and noise points. */
export function DBSCAN() {
  const data = useMemo(() => {
    const r = rng(9);
    const pts: P[] = [];
    // two moons and some noise
    for (let i = 0; i < 70; i++) {
      const t = Math.PI * r.next();
      pts.push(i % 2 ? { x: Math.cos(t) - 0.5 + 0.12 * r.normal(), y: Math.sin(t) - 0.2 + 0.12 * r.normal() } : { x: 0.5 - Math.cos(t) + 0.12 * r.normal(), y: 0.3 - Math.sin(t) + 0.12 * r.normal() });
    }
    for (let i = 0; i < 10; i++) pts.push({ x: r.range(-2, 2), y: r.range(-1.4, 1.4) });
    return pts;
  }, []);
  const [eps, setEps] = useState(0.3);
  const [minPts, setMinPts] = useState(4);
  const res = useMemo(() => {
    const nb = data.map((p) => data.map((q, j) => j).filter((j) => Math.hypot(data[j].x - p.x, data[j].y - p.y) <= eps));
    const core = nb.map((n) => n.length >= minPts);
    const label = Array(data.length).fill(-1);
    let c = 0;
    for (let i = 0; i < data.length; i++) {
      if (!core[i] || label[i] >= 0) continue;
      const queue = [i];
      label[i] = c;
      while (queue.length) {
        const j = queue.pop()!;
        if (!core[j]) continue;
        for (const k of nb[j])
          if (label[k] < 0) {
            label[k] = c;
            queue.push(k);
          }
      }
      c++;
    }
    return { core, label, clusters: c };
  }, [data, eps, minPts]);
  const s = scale(-2.2, 2.2, -1.6, 1.6, 480, 320);
  const noise = res.label.filter((l) => l < 0).length;
  return (
    <Figure title="DBSCAN finds shapes, not centres" caption="A point is core if at least minPts points (itself included) lie within ε. Clusters grow from core points through their neighbours; border points join but do not spread the cluster; the rest is noise (hollow). Unlike k-means it follows curved shapes and needs no k.">
      <Svg s={s} label={`epsilon ${fmt(eps)}, minPts ${minPts}: ${res.clusters} clusters, ${noise} noise points.`}>
        {data.map((p, i) =>
          res.core[i] ? <circle key={`e${i}`} className="reach" cx={s.x(p.x)} cy={s.y(p.y)} r={s.x(eps) - s.x(0)} /> : null,
        )}
        {data.map((p, i) => (
          <Mark key={i} x={s.x(p.x)} y={s.y(p.y)} c={res.label[i] < 0 ? 0 : res.label[i] % 3} r={res.core[i] ? 4.5 : 3.5} hollow={res.label[i] < 0} />
        ))}
      </Svg>
      <Controls>
        <Slider label="ε (radius)" value={eps} min={0.1} max={0.8} step={0.02} onChange={setEps} />
        <Slider label="minPts" value={minPts} min={2} max={10} step={1} onChange={setMinPts} />
      </Controls>
      <Readout>
        {res.clusters} cluster{res.clusters === 1 ? "" : "s"} · {res.core.filter(Boolean).length} core points · {noise} noise
      </Readout>
    </Figure>
  );
}

const gauss = (x: number, m: number, s: number) => Math.exp(-((x - m) ** 2) / (2 * s * s)) / (s * Math.sqrt(2 * Math.PI));

/** gaussian-mixtures: EM on one dimension. */
export function GMM1D() {
  const data = useMemo(() => {
    const r = rng(12);
    return Array.from({ length: 160 }, (_, i) => (i < 100 ? -1.2 + 0.7 * r.normal() : 2 + 0.5 * r.normal()));
  }, []);
  const init = { m: [-0.5, 0.5], s: [1.5, 1.5], w: [0.5, 0.5] };
  const [th, setTh] = useState(init);
  const [it, setIt] = useState(0);
  const resp = (x: number, t = th) => {
    const a = t.w[0] * gauss(x, t.m[0], t.s[0]);
    const b = t.w[1] * gauss(x, t.m[1], t.s[1]);
    return a / (a + b || 1e-300);
  };
  const ll = data.reduce((s, x) => s + Math.log(th.w[0] * gauss(x, th.m[0], th.s[0]) + th.w[1] * gauss(x, th.m[1], th.s[1]) + 1e-300), 0);
  const em = () => {
    const r0 = data.map((x) => resp(x));
    const n0 = r0.reduce((a, b) => a + b, 0);
    const n1 = data.length - n0;
    const m0 = data.reduce((s, x, i) => s + r0[i] * x, 0) / n0;
    const m1 = data.reduce((s, x, i) => s + (1 - r0[i]) * x, 0) / n1;
    const s0 = Math.sqrt(data.reduce((s, x, i) => s + r0[i] * (x - m0) ** 2, 0) / n0) || 0.1;
    const s1 = Math.sqrt(data.reduce((s, x, i) => s + (1 - r0[i]) * (x - m1) ** 2, 0) / n1) || 0.1;
    setTh({ m: [m0, m1], s: [s0, s1], w: [n0 / data.length, n1 / data.length] });
    setIt(it + 1);
  };
  const s = scale(-4, 4, 0, 0.6, 480, 260);
  const bins = 32;
  const counts = Array(bins).fill(0);
  data.forEach((x) => counts[clamp(Math.floor(((x + 4) / 8) * bins), 0, bins - 1)]++);
  const dens = (c: number) => c / data.length / (8 / bins);
  return (
    <Figure title="Expectation-maximisation for a mixture" caption="E-step: for each point, how much each component explains it (its responsibility, shown by the dot's shape and position). M-step: refit each component's mean, spread and weight from the points it is responsible for. The log-likelihood rises every round.">
      <Svg s={s} label={`After ${it} EM steps: means ${fmt(th.m[0])} and ${fmt(th.m[1])}, log-likelihood ${fmt(ll, 1)}.`}>
        <Axes s={s} xs={[-4, -2, 0, 2, 4]} xl="x" yl="density" />
        {counts.map((c, i) => (
          <rect key={i} className="bar faint-bar" x={s.x(-4 + (i * 8) / bins) + 1} y={s.y(dens(c))} width={s.x(8 / bins) - s.x(0) - 2} height={s.y(0) - s.y(dens(c))} />
        ))}
        {[0, 1].map((k) => (
          <path key={k} className={`curve c${k}`} d={path(linspace(-4, 4, 200).map((x) => [s.x(x), s.y(th.w[k] * gauss(x, th.m[k], th.s[k]))]))} />
        ))}
        {data.map((x, i) => (
          <Mark key={i} x={s.x(x)} y={s.y(0.02 + 0.05 * (i % 5) / 5)} c={resp(x) >= 0.5 ? 0 : 1} r={2.5} />
        ))}
      </Svg>
      <Controls>
        <Btn primary onClick={em}>
          One EM step
        </Btn>
        <Btn
          onClick={() => {
            setTh(init);
            setIt(0);
          }}
        >
          Start again
        </Btn>
      </Controls>
      <Readout>
        step {it} · means {fmt(th.m[0])}, {fmt(th.m[1])} · spreads {fmt(th.s[0])}, {fmt(th.s[1])} · weights {fmt(th.w[0])}, {fmt(th.w[1])} · log-likelihood {fmt(ll, 1)}
      </Readout>
    </Figure>
  );
}

/** pca: the direction that keeps the most variance. */
export function PCA() {
  const data = useMemo(() => {
    const r = rng(14);
    return Array.from({ length: 70 }, () => {
      const a = 1.6 * r.normal();
      const b = 0.45 * r.normal();
      const t = 0.6;
      return { x: a * Math.cos(t) - b * Math.sin(t), y: a * Math.sin(t) + b * Math.cos(t) };
    });
  }, []);
  const [deg, setDeg] = useState(75);
  const mx = data.reduce((a, p) => a + p.x, 0) / data.length;
  const my = data.reduce((a, p) => a + p.y, 0) / data.length;
  const sxx = data.reduce((a, p) => a + (p.x - mx) ** 2, 0) / data.length;
  const syy = data.reduce((a, p) => a + (p.y - my) ** 2, 0) / data.length;
  const sxy = data.reduce((a, p) => a + (p.x - mx) * (p.y - my), 0) / data.length;
  const best = ((0.5 * Math.atan2(2 * sxy, sxx - syy)) * 180) / Math.PI;
  const t = (deg * Math.PI) / 180;
  const u = [Math.cos(t), Math.sin(t)];
  const proj = data.map((p) => (p.x - mx) * u[0] + (p.y - my) * u[1]);
  const varKept = proj.reduce((a, v) => a + v * v, 0) / data.length;
  const total = sxx + syy;
  const s = scale(-4, 4, -3, 3, 480, 320);
  return (
    <Figure title="PCA keeps the widest direction" caption="Turn the line. Each point drops a perpendicular onto it, and the spread of those shadows is the variance this one direction keeps. The first principal component is the direction that keeps the most; it is also the one with the smallest perpendicular distances.">
      <Svg s={s} label={`Direction ${deg} degrees keeps ${fmt((varKept / total) * 100, 0)}% of the variance.`}>
        <Clip s={s}>
          <line className="split" x1={s.x(mx - 6 * u[0])} y1={s.y(my - 6 * u[1])} x2={s.x(mx + 6 * u[0])} y2={s.y(my + 6 * u[1])} />
        </Clip>
        {data.map((p, i) => {
          const qx = mx + proj[i] * u[0];
          const qy = my + proj[i] * u[1];
          return (
            <g key={i}>
              <line className="residual" x1={s.x(p.x)} y1={s.y(p.y)} x2={s.x(qx)} y2={s.y(qy)} />
              <circle className="shadow" cx={s.x(qx)} cy={s.y(qy)} r={2.5} />
              <Mark x={s.x(p.x)} y={s.y(p.y)} r={3.5} />
            </g>
          );
        })}
      </Svg>
      <Controls>
        <Slider label="direction" value={deg} min={-90} max={90} step={1} onChange={setDeg} show={(v) => `${v}°`} />
        <Btn primary onClick={() => setDeg(Math.round(best))}>
          First principal component
        </Btn>
      </Controls>
      <Readout>
        variance kept {fmt(varKept)} of {fmt(total)} ({fmt((varKept / total) * 100, 0)}%)
      </Readout>
    </Figure>
  );
}

/** manifold-learning: straight-line distance versus distance along a rolled-up sheet. */
export function SwissRoll() {
  const pts = useMemo(() => linspace(1.5 * Math.PI, 4.5 * Math.PI, 90).map((t) => ({ t, x: t * Math.cos(t), y: t * Math.sin(t) })), []);
  const [a, setA] = useState(10);
  const [b, setB] = useState(70);
  const P = pts[a];
  const Q = pts[b];
  const straight = Math.hypot(P.x - Q.x, P.y - Q.y);
  const along = pts.slice(Math.min(a, b), Math.max(a, b)).reduce((s, p, i, arr) => (i ? s + Math.hypot(p.x - arr[i - 1].x, p.y - arr[i - 1].y) : 0), 0);
  const s = scale(-15, 15, -15, 13, 300, 280, { l: 10, r: 10, t: 10, b: 10 });
  const u = scale(0, 90, -1, 1, 300, 120, { l: 10, r: 10, t: 10, b: 10 });
  return (
    <Figure title="Distance on a rolled-up sheet" caption="Points on a spiral sheet. Two points can be close in a straight line yet far apart along the sheet. Manifold methods such as Isomap and t-SNE try to keep distances along the surface, which is what unrolling the sheet (right) shows." wide>
      <div className="viz-split">
        <Svg s={s} label={`Straight-line distance ${fmt(straight, 1)}, distance along the spiral ${fmt(along, 1)}.`}>
          <path className="curve faint" d={path(pts.map((p) => [s.x(p.x), s.y(p.y)]))} />
          <path className="fit-path" d={path(pts.slice(Math.min(a, b), Math.max(a, b) + 1).map((p) => [s.x(p.x), s.y(p.y)]))} />
          <line className="ref strong" x1={s.x(P.x)} y1={s.y(P.y)} x2={s.x(Q.x)} y2={s.y(Q.y)} />
          {pts.map((p, i) => (
            <circle key={i} className="tiny" cx={s.x(p.x)} cy={s.y(p.y)} r={1.8} />
          ))}
          <Mark x={s.x(P.x)} y={s.y(P.y)} c={0} r={6} />
          <Mark x={s.x(Q.x)} y={s.y(Q.y)} c={1} r={6} />
        </Svg>
        <Svg s={u} label="The sheet unrolled into a line.">
          <line className="curve faint" x1={u.x(0)} y1={u.y(0)} x2={u.x(89)} y2={u.y(0)} />
          <line className="fit-path" x1={u.x(a)} y1={u.y(0)} x2={u.x(b)} y2={u.y(0)} />
          <Mark x={u.x(a)} y={u.y(0)} c={0} r={6} />
          <Mark x={u.x(b)} y={u.y(0)} c={1} r={6} />
        </Svg>
      </div>
      <Controls>
        <Slider label="first point" value={a} min={0} max={89} step={1} onChange={setA} />
        <Slider label="second point" value={b} min={0} max={89} step={1} onChange={setB} />
      </Controls>
      <Readout>
        straight line {fmt(straight, 1)} · along the sheet {fmt(along, 1)}
      </Readout>
    </Figure>
  );
}

/** anomaly-detection: points far from the bulk by Mahalanobis distance. */
export function Anomalies() {
  const data = useMemo(() => {
    const r = rng(16);
    const pts = Array.from({ length: 80 }, () => {
      const a = r.normal();
      const b = r.normal();
      return { x: 1.2 * a, y: 0.9 * a + 0.5 * b };
    });
    pts.push({ x: 1.6, y: -1.2 }, { x: -2.2, y: 0.4 }, { x: 3.2, y: 3.6 });
    return pts;
  }, []);
  const [thr, setThr] = useState(3);
  const [kind, setKind] = useState<"maha" | "euclid">("maha");
  const n = data.length;
  const mx = data.reduce((a, p) => a + p.x, 0) / n;
  const my = data.reduce((a, p) => a + p.y, 0) / n;
  const a = data.reduce((s, p) => s + (p.x - mx) ** 2, 0) / n;
  const d = data.reduce((s, p) => s + (p.y - my) ** 2, 0) / n;
  const b = data.reduce((s, p) => s + (p.x - mx) * (p.y - my), 0) / n;
  const det = a * d - b * b;
  const dist = (p: P) => {
    const dx = p.x - mx;
    const dy = p.y - my;
    return kind === "maha" ? Math.sqrt((d * dx * dx - 2 * b * dx * dy + a * dy * dy) / det) : Math.hypot(dx, dy) / Math.sqrt((a + d) / 2);
  };
  const flagged = data.filter((p) => dist(p) > thr).length;
  const s = scale(-4, 4, -3.5, 4, 480, 320);
  // the boundary: an ellipse (Mahalanobis) or a circle (Euclidean) at the threshold
  const boundary = linspace(0, 2 * Math.PI, 120).map((t) => {
    if (kind === "euclid") {
      const rr = thr * Math.sqrt((a + d) / 2);
      return [s.x(mx + rr * Math.cos(t)), s.y(my + rr * Math.sin(t))] as [number, number];
    }
    // x = L z with L the Cholesky factor of the covariance, z on a circle of radius thr
    const l11 = Math.sqrt(a);
    const l21 = b / l11;
    const l22 = Math.sqrt(d - l21 * l21);
    const z1 = thr * Math.cos(t);
    const z2 = thr * Math.sin(t);
    return [s.x(mx + l11 * z1), s.y(my + l21 * z1 + l22 * z2)] as [number, number];
  });
  return (
    <Figure title="How far is too far?" caption="Anything outside the boundary is flagged. A plain circle ignores that the data is stretched along a diagonal, so it misses the point that breaks the pattern and flags normal ones. The Mahalanobis ellipse measures distance in units of the data's own spread.">
      <Svg s={s} label={`${flagged} of ${n} points flagged with threshold ${fmt(thr, 1)}.`}>
        <path className="boundary" d={path(boundary) + "Z"} />
        {data.map((p, i) => (
          <Mark key={i} x={s.x(p.x)} y={s.y(p.y)} c={dist(p) > thr ? 1 : 0} r={dist(p) > thr ? 5.5 : 3.5} />
        ))}
      </Svg>
      <Controls>
        <div className="viz-choice" role="group" aria-label="Distance">
          <button type="button" aria-pressed={kind === "maha"} onClick={() => setKind("maha")}>
            Mahalanobis
          </button>
          <button type="button" aria-pressed={kind === "euclid"} onClick={() => setKind("euclid")}>
            Euclidean
          </button>
        </div>
        <Slider label="threshold" value={thr} min={1} max={5} step={0.1} onChange={setThr} />
      </Controls>
      <Readout>
        {flagged} point{flagged === 1 ? "" : "s"} flagged (squares)
      </Readout>
    </Figure>
  );
}
