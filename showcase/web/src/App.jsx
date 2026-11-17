import { useEffect, useState } from "react";

function ArrowMark() {
  return (
    <svg viewBox="0 0 22 28" aria-hidden="true">
      <path d="M11 0 V16" fill="none" stroke="#334155" strokeWidth="2" />
      <path d="M4 14 H18 L11 26 Z" fill="#334155" />
    </svg>
  );
}

export function FixedArrow() {
  return (
    <div className="fixed-arrow" aria-hidden="true">
      <ArrowMark />
    </div>
  );
}

export function StretchArrow() {
  return (
    <div className="stretch-arrow" aria-hidden="true">
      <svg className="shaft" viewBox="0 0 22 100" preserveAspectRatio="none">
        <path d="M11 0 V100" fill="none" stroke="#334155" strokeWidth="2" vectorEffect="non-scaling-stroke" />
      </svg>
      <svg className="head" viewBox="0 0 22 14">
        <path d="M3 1 H19 L11 13 Z" fill="#334155" />
      </svg>
    </div>
  );
}

export function Join3() {
  return (
    <div className="merge" aria-hidden="true">
      <svg className="lines" viewBox="0 0 100 16" preserveAspectRatio="none">
        <path d="M17 0 V8 H50 V16 M50 0 V8 M83 0 V8 H50" fill="none" stroke="#334155" strokeWidth="1.6" vectorEffect="non-scaling-stroke" />
      </svg>
      <svg className="head center" viewBox="0 0 14 12"><path d="M1 1 H13 L7 11 Z" fill="#334155" /></svg>
    </div>
  );
}

function NetSvg({ kind }) {
  const large = kind === "yolo";
  const layers = large ? [4, 6, 6, 3] : [3, 4, 3];
  const width = large ? 188 : 124;
  const height = large ? 104 : 72;
  const columns = layers.map((count, index) => {
    const x = 16 + (index * (width - 32)) / (layers.length - 1);
    return Array.from({ length: count }, (_, node) => {
      const y = 14 + (node * (height - 28)) / Math.max(count - 1, 1);
      return { x, y };
    });
  });
  const edges = [];
  columns.slice(0, -1).forEach((column, index) => {
    column.forEach((from) => {
      columns[index + 1].forEach((to) => {
        edges.push([from, to]);
      });
    });
  });
  return (
    <svg viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      <rect x="1" y="1" width={width - 2} height={height - 2} rx="10" fill="#f8fafc" stroke="#cbd5e1" />
      {edges.map(([from, to], index) => (
        <line key={index} x1={from.x} y1={from.y} x2={to.x} y2={to.y} stroke="#94a3b8" strokeWidth="1" />
      ))}
      {columns.flat().map((node, index) => (
        <circle key={index} cx={node.x} cy={node.y} r={large ? 5 : 4} fill="#0f172a" />
      ))}
    </svg>
  );
}

export function NetFigure({ kind, label }) {
  const src = kind === "yolo" ? "/nets/yolo26n.png" : "/nets/enhancement.png";
  const [photo, setPhoto] = useState(false);
  return (
    <figure className={`net ${kind}`}>
      <img
        src={src}
        alt=""
        className={photo ? "net-photo" : "net-photo hidden"}
        onLoad={() => setPhoto(true)}
        onError={() => setPhoto(false)}
      />
      {photo ? null : <NetSvg kind={kind} />}
      <figcaption>{label}</figcaption>
    </figure>
  );
}

export function Shot({ src, alt }) {
  const [broken, setBroken] = useState(false);
  useEffect(() => setBroken(false), [src]);
  if (!src || broken) {
    return <div className="missing">尚未匯出</div>;
  }
  return <img className="shot" src={src} alt={alt} onError={() => setBroken(true)} />;
}

function Stats({ stats }) {
  if (!stats) return null;
  const names = [];
  for (const side of [stats.gt, stats.pred]) {
    for (const item of side.items) {
      if (!names.includes(item.name)) names.push(item.name);
    }
  }
  const countOf = (side, name) => side.items.find((item) => item.name === name)?.count ?? 0;
  const block = (title, side) => (
    <div>
      <h3>{title}</h3>
      <ul>
        <li>物件 {side.total}</li>
        {names.map((name) => (
          <li key={name}>{name} {countOf(side, name)}</li>
        ))}
      </ul>
    </div>
  );
  return (
    <div className="stats">
      <div className="stats-grid">
        {block("GT", stats.gt)}
        {block("Predict", stats.pred)}
      </div>
    </div>
  );
}

function budgetLabel(p50, p99, budget) {
  if (p99 != null && Number(p99) < budget) return `P99 低於 ${budget} ms`;
  if (p50 != null && Number(p50) < budget) return `P50 低於 ${budget} ms`;
  if (p50 == null && p99 == null) return "—";
  return `超過 ${budget} ms`;
}

function msText(value) {
  if (value == null || Number.isNaN(Number(value))) return "—";
  return `${Number(value).toFixed(1)} ms`;
}

function SampleChart({ samples }) {
  const width = 680;
  const height = 148;
  const pad = { left: 40, right: 12, top: 12, bottom: 36 };
  const maxY = Math.max(...samples.map((sample) => sample.ms), 1) * 1.2;
  const xAt = (index) => pad.left + (index * (width - pad.left - pad.right)) / Math.max(samples.length - 1, 1);
  const yAt = (ms) => pad.top + (1 - ms / maxY) * (height - pad.top - pad.bottom);
  const ticks = [0, Math.floor(samples.length / 2), samples.length - 1].filter((value, index, all) => all.indexOf(value) === index);
  return (
    <svg className="sample-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="每張圖的前處理時間">
      <line x1={pad.left} y1={yAt(0)} x2={width - pad.right} y2={yAt(0)} stroke="#e2e8f0" />
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={yAt(0)} stroke="#e2e8f0" />
      <text x={pad.left - 6} y={pad.top + 4} textAnchor="end" className="axis">{maxY.toFixed(0)}</text>
      <text x={pad.left - 6} y={yAt(0)} textAnchor="end" className="axis">0</text>
      {samples.map((sample, index) => (
        <circle key={`${sample.id}-${index}`} cx={xAt(index)} cy={yAt(sample.ms)} r="2.4" fill="#10b981" />
      ))}
      {ticks.map((index) => (
        <text key={index} x={xAt(index)} y={height - 10} textAnchor="middle" className="axis">{samples[index].id}</text>
      ))}
    </svg>
  );
}

export function LatencyPanel({ latency }) {
  if (!latency) return <p>尚無階段圖。</p>;
  const budget = latency.budgetMs || 30;
  const stages = latency.stages || [];
  const samples = latency.samples || [];
  const scale = Math.max(...stages.map((stage) => Number(stage.p99Ms) || 0), 0.1);
  const onBudget = Number(latency.p99Ms) < budget || (latency.p99Ms == null && Number(latency.p50Ms) < budget);
  return (
    <div className="latency">
      <h3>本次前處理</h3>
      <div className="latency-summary">
        <div><span>P50</span><strong>{msText(latency.p50Ms)}</strong></div>
        <div><span>P99</span><strong>{msText(latency.p99Ms)}</strong></div>
        <div>
          <span>即時門檻 {budget} ms</span>
          <strong className={onBudget ? "ok" : "late"}>{budgetLabel(latency.p50Ms, latency.p99Ms, budget)}</strong>
        </div>
      </div>
      {stages.length ? (
        <div className="stage-chart">
          {stages.map((stage) => (
            <div className="stage-row" key={stage.name}>
              <span className="stage-name">
                {stage.name}
                {stage.name === "RM-VAES" ? <span className="stage-note">前處理總時長</span> : null}
              </span>
              <div className="stage-track">
                <span className="bar p99" style={{ width: `${(stage.p99Ms / scale) * 100}%` }} />
                <span className="bar p50" style={{ width: `${(stage.p50Ms / scale) * 100}%` }} />
              </div>
              <span className="stage-num">{Number(stage.p50Ms).toFixed(1)} / {Number(stage.p99Ms).toFixed(1)}</span>
            </div>
          ))}
          <p className="stage-legend"><i className="swatch p50" /> P50　<i className="swatch p99" /> P99　單位 ms</p>
        </div>
      ) : (
        <p className="quiet">各階段數字會在下一次「開始測試」後出現。</p>
      )}
      {samples.length ? (
        <details className="latency-fold">
          <summary>每張圖的處理時間（{samples.length}）</summary>
          <SampleChart samples={samples} />
        </details>
      ) : null}
      {latency.chart ? (
        <details className="latency-fold">
          <summary>完整基準圖</summary>
          <img src={latency.chart} alt="visualize.py 前處理延遲圖" />
        </details>
      ) : null}
    </div>
  );
}

function Flow({ item }) {
  if (!item) return <div className="empty">這個 manifest 沒有案例。</div>;
  return (
    <div className="board">
      <div className="top c1">
        <h2>baseline</h2>
        <div className="pad"><span className="chip green">Input 16-bit RAW</span></div>
        <Shot src={item.hdr} alt="baseline 輸入" />
        <FixedArrow />
        <div className="pad"><span className="chip green">ISP</span></div>
        <Shot src={item.isp} alt="baseline ISP" />
        <StretchArrow />
      </div>
      <div className="top c2">
        <h2>SCI++</h2>
        <div className="pad"><span className="chip slate">Input 16-bit RAW</span></div>
        <Shot src={item.hdr} alt="SCI++ 輸入" />
        <FixedArrow />
        <div className="pad"><span className="chip slate">ISP</span></div>
        <Shot src={item.isp} alt="SCI++ ISP" />
        <FixedArrow />
        <NetFigure kind="enhancement" label="Enhancement Model" />
        <FixedArrow />
        <Shot src={item.sci} alt="SCI++ 增強結果" />
        <StretchArrow />
      </div>
      <div className="top c3">
        <h2>Ours L-R</h2>
        <div className="pad"><span className="chip red">Input 16-bit RAW</span></div>
        <Shot src={item.hdr} alt="Ours 輸入" />
        <FixedArrow />
        <fieldset className="rm-section">
          <legend><span className="chip red">RM-VAES</span></legend>
          <div className="fusion-inputs">
            <div>
              <span>原始</span>
              <Shot src={item.hdr} alt="原始輸入" />
            </div>
            <div>
              <span>CLAHE 增強</span>
              <Shot src={item.clahe} alt="CLAHE 增強" />
            </div>
            <div>
              <span>Mask</span>
              <Shot src={item.mask} alt="Mask" />
            </div>
          </div>
          <Join3 />
          <div className="fusion-box">GASGB-Fusion</div>
          <FixedArrow />
          <div className="pad"><span className="chip red">Output</span></div>
          <Shot src={item.output} alt="Output" />
        </fieldset>
        <StretchArrow />
      </div>

      <div className="tail c1">
        <NetFigure kind="yolo" label="YOLO26n" />
        <FixedArrow />
        <div className="pad"><span className="chip amber">Detection Result</span></div>
        <Shot src={item.leftDet} alt="baseline 偵測" />
        <Stats stats={item.leftStats} />
      </div>
      <div className="tail c2">
        <NetFigure kind="yolo" label="YOLO26n" />
        <FixedArrow />
        <div className="pad"><span className="chip amber">Detection Result</span></div>
        {item.sci ? <Shot src={item.sciDet} alt="SCI++ 偵測" /> : <div className="missing">尚未匯出</div>}
        {item.sci ? <Stats stats={item.sciStats} /> : null}
        {item.sci ? <p className="timing">{item.sciTiming}</p> : null}
      </div>
      <div className="tail c3">
        <NetFigure kind="yolo" label="YOLO26n" />
        <FixedArrow />
        <div className="pad"><span className="chip amber">Detection Result</span></div>
        <Shot src={item.rightDet} alt="Ours 偵測" />
        <Stats stats={item.rightStats} />
        <p className="timing">{item.timing}</p>
      </div>
    </div>
  );
}

export default function App() {
  const [page, setPage] = useState(null);
  const [index, setIndex] = useState(0);
  const [limit, setLimit] = useState(4);
  const [status, setStatus] = useState("讀取中…");
  const [running, setRunning] = useState(false);

  useEffect(() => {
    let stop = false;
    fetch("/api/showcase")
      .then((response) => response.json())
      .then((data) => {
        if (stop) return;
        setPage(data);
        setLimit(data.limit || 1);
        setStatus(data.status || "");
      })
      .catch(() => {
        if (!stop) setStatus("無法讀取比較資料。");
      });
    return () => {
      stop = true;
    };
  }, []);

  async function startTest() {
    const ceiling = page?.ceiling || 1;
    const next = Math.min(Math.max(parseInt(limit, 10) || 1, 1), ceiling);
    setLimit(next);
    setRunning(true);
    setStatus("準備中…");
    const timer = setInterval(async () => {
      try {
        const progress = await fetch("/api/progress").then((response) => response.json());
        if (progress.message) {
          const step = progress.total ? `（${progress.done}/${progress.total}）` : "";
          setStatus(`${progress.message}${step}`);
        }
      } catch {
        /* the run request still owns the result */
      }
    }, 700);
    try {
      const response = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ limit: next }),
      });
      const data = await response.json();
      if (!response.ok) {
        setStatus(data.detail || "測試中斷");
        return;
      }
      setStatus(data.status || "");
      if (data.ok) {
        setPage(data);
        setIndex(0);
        setLimit(data.limit || next);
      }
    } catch {
      setStatus("無法連線到測試服務。");
    } finally {
      clearInterval(timer);
      setRunning(false);
    }
  }

  const cases = page?.cases || [];
  const current = cases[index] || null;
  const ceiling = page?.ceiling || 1;

  return (
    <main className="page">
      <p className="intro">{page?.intro || "LOD 比較"}</p>
      <div className="toolbar">
        <label>
          張數
          <input
            type="number"
            min={1}
            max={ceiling}
            value={limit}
            disabled={running || !page || page.available < 1}
            onChange={(event) => setLimit(event.target.value)}
          />
        </label>
        <button type="button" onClick={startTest} disabled={running || !page || page.available < 1}>
          {running ? "測試中…" : "開始測試"}
        </button>
        <span className="status">{status}</span>
      </div>

      <Flow item={current} />

      <section className="below">
        <div className="pager">
          <button type="button" onClick={() => setIndex((value) => Math.max(0, value - 1))} disabled={index <= 0}>
            上一張
          </button>
          <label>
            案例
            <select value={cases.length ? index : ""} onChange={(event) => setIndex(Number(event.target.value))} disabled={!cases.length}>
              {cases.map((item, itemIndex) => (
                <option key={item.id} value={itemIndex}>{item.id}</option>
              ))}
            </select>
          </label>
          <button type="button" onClick={() => setIndex((value) => Math.min(cases.length - 1, value + 1))} disabled={index >= cases.length - 1}>
            下一張
          </button>
          <span>{cases.length ? `第 ${index + 1} / ${cases.length} 張` : "沒有案例"}</span>
        </div>

        <div className="report">
        <div className="metrics">
          <h3>測試表現</h3>
          <table className="metrics">
            <thead>
              <tr>
                <th>指標</th>
                <th className="num">baseline</th>
                <th className="num">SCI++</th>
                <th className="num">Ours L-R</th>
                <th className="num">差值 (vs. SCI++)</th>
              </tr>
            </thead>
            <tbody>
              {(page?.metrics || []).map((row) => (
                <tr key={row.label}>
                  <td>{row.label}</td>
                  {row.cells.map((cell, cellIndex) => (
                    <td key={cellIndex} className="num">
                      {cell.higher ? <span className="best">{cell.text}</span> : cell.text}
                    </td>
                  ))}
                  <td className="num">{row.delta}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <LatencyPanel latency={page?.latency} />
        </div>

        <details className="paths">
          <summary>路徑</summary>
          <ul>
            {(page?.paths || []).map((row) => (
              <li key={row.label}>{row.label}：<code>{row.value}</code></li>
            ))}
          </ul>
        </details>
      </section>
    </main>
  );
}
