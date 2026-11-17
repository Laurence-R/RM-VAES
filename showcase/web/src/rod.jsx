import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { FixedArrow, Join3, NetFigure, Shot, StretchArrow } from "./App.jsx";
import "./styles.css";

function PredStats({ stats }) {
  if (!stats) return null;
  return (
    <div className="stats">
      <h3>Predict</h3>
      <ul>
        <li>物件 {stats.total}</li>
        {stats.items.map((item) => (
          <li key={item.name}>{item.name} {item.count}</li>
        ))}
      </ul>
    </div>
  );
}

function Flow({ item }) {
  if (!item) return <div className="empty">這個 manifest 沒有案例。</div>;
  return (
    <div className="board two">
      <div className="top c1">
        <h2>without RM-VAES</h2>
        <div className="pad"><span className="chip red">Input HDR</span></div>
        <div className="frame"><Shot src={item.hdr} alt="HDR 輸入" /></div>
        <FixedArrow />
        <div className="pad"><span className="chip green">ISP</span></div>
        <div className="frame"><Shot src={item.linear} alt="ISP" /></div>
        <StretchArrow />
      </div>
      <div className="top c2">
        <h2>with RM-VAES</h2>
        <div className="pad"><span className="chip red">Input HDR</span></div>
        <div className="frame"><Shot src={item.hdr} alt="HDR 輸入" /></div>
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
        <NetFigure kind="yolo" label="YOLO26l" />
        <FixedArrow />
        <div className="pad"><span className="chip amber">Detection Result</span></div>
        <div className="frame"><Shot src={item.linearDet} alt="ISP 偵測" /></div>
        <PredStats stats={item.linearStats} />
      </div>
      <div className="tail c2">
        <NetFigure kind="yolo" label="YOLO26l" />
        <FixedArrow />
        <div className="pad"><span className="chip amber">Detection Result</span></div>
        <div className="frame"><Shot src={item.fusedDet} alt="RM-VAES 偵測" /></div>
        <PredStats stats={item.fusedStats} />
      </div>
    </div>
  );
}

function App() {
  const [page, setPage] = useState(null);
  const [index, setIndex] = useState(0);
  const [limit, setLimit] = useState(1);
  const [status, setStatus] = useState("讀取中…");
  const [running, setRunning] = useState(false);
  const [playing, setPlaying] = useState(false);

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
        if (!stop) setStatus("無法讀取應用資料。");
      });
    return () => {
      stop = true;
    };
  }, []);

  const cases = page?.cases || [];

  useEffect(() => {
    if (!playing) return undefined;
    if (index >= cases.length - 1) {
      setPlaying(false);
      if (cases.length) setStatus(`展示完成，共 ${cases.length} 張。`);
      return undefined;
    }
    const timer = setTimeout(() => setIndex((value) => value + 1), 500);
    return () => clearTimeout(timer);
  }, [playing, index, cases.length]);

  async function startRun() {
    const ceiling = page?.ceiling || 1;
    const next = Math.min(Math.max(parseInt(limit, 10) || 1, 1), ceiling);
    setPlaying(false);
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
        setStatus(data.detail || "處理中斷");
        return;
      }
      setStatus(data.status || "");
      if (data.ok) {
        setPage(data);
        setIndex(0);
        setLimit(data.limit || next);
      }
    } catch {
      setStatus("無法連線到處理服務。");
    } finally {
      clearInterval(timer);
      setRunning(false);
    }
  }

  const current = cases[index] || null;
  const ceiling = page?.ceiling || 1;
  const busy = running || playing;

  return (
    <main className="page">
      <p className="intro">{page?.intro || "ROD 實際應用"}</p>
      <div className="toolbar">
        <label>
          張數
          <input
            type="number"
            min={1}
            max={ceiling}
            value={limit}
            disabled={busy || !page || page.available < 1}
            onChange={(event) => setLimit(event.target.value)}
          />
        </label>
        <button type="button" onClick={startRun} disabled={busy || !page || page.available < 1}>
          {running ? "處理中…" : "開始處理"}
        </button>
        <button
          type="button"
          onClick={() => {
            if (playing) {
              setPlaying(false);
              return;
            }
            setIndex(0);
            setPlaying(true);
            setStatus(cases.length ? `展示 1 / ${cases.length}` : "還沒有可展示的結果。");
          }}
          disabled={running || cases.length < 1}
        >
          {playing ? "停止展示" : "開始展示"}
        </button>
        <span className="status">{status}</span>
      </div>

      <Flow item={current} />

      <section className="below">
        <div className="pager">
          <button type="button" onClick={() => setIndex((value) => Math.max(0, value - 1))} disabled={busy || index <= 0}>
            上一張
          </button>
          <label>
            案例
            <select value={cases.length ? index : ""} onChange={(event) => setIndex(Number(event.target.value))} disabled={busy || !cases.length}>
              {cases.map((item, itemIndex) => (
                <option key={item.id} value={itemIndex}>{item.id}</option>
              ))}
            </select>
          </label>
          <button type="button" onClick={() => setIndex((value) => Math.min(cases.length - 1, value + 1))} disabled={busy || index >= cases.length - 1}>
            下一張
          </button>
          <span>{cases.length ? `第 ${index + 1} / ${cases.length} 張` : "沒有案例"}</span>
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

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
