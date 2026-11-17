import { useCallback, useEffect, useRef, useState } from "react";

/* ---------- formatting ---------- */

export const pct = (value, digits = 1) => (value == null ? "—" : `${(Number(value) * 100).toFixed(digits)}%`);
export const ms = (value, digits = 1) => (value == null ? "—" : `${Number(value).toFixed(digits)} ms`);
export function points(from, to) {
  if (from == null || to == null) return "—";
  const diff = (Number(to) - Number(from)) * 100;
  return `${diff >= 0 ? "+" : ""}${diff.toFixed(1)} 個百分點`;
}

const CLASS_COLORS = {
  car: "#ef4444",
  bus: "#22c55e",
  bicycle: "#3b82f6",
  motorbike: "#ec4899",
  motorcycle: "#ec4899",
  bottle: "#f97316",
  chair: "#a855f7",
  diningtable: "#ca8a04",
  "dining table": "#ca8a04",
  tvmonitor: "#06b6d4",
  tv: "#06b6d4",
  person: "#eab308",
  truck: "#14b8a6",
  "traffic light": "#f59e0b",
};
export const colorOf = (name) => CLASS_COLORS[name] ?? "#94a3b8";

const PORTS = { lod: 7860, rod: 7861 };
function pageUrl(key) {
  const port = PORTS[key];
  if (String(window.location.port) === String(port)) return "/";
  return `${window.location.protocol}//${window.location.hostname}:${port}/`;
}

/* ---------- data ---------- */

export function usePage(fallbackError) {
  const [page, setPage] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let stop = false;
    fetch("/api/showcase")
      .then((response) => response.json())
      .then((data) => !stop && setPage(data))
      .catch(() => !stop && setError(fallbackError));
    return () => {
      stop = true;
    };
  }, [fallbackError]);
  return { page, setPage, error };
}

/** Re-run the export through the operator panel and poll its progress. */
export function useRunner(page, onDone) {
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("");
  const [limit, setLimit] = useState(1);
  useEffect(() => {
    if (page?.limit) setLimit(page.limit);
    if (page?.status) setStatus(page.status);
  }, [page?.limit, page?.status]);

  async function start() {
    const ceiling = page?.ceiling || 1;
    const next = Math.min(Math.max(parseInt(limit, 10) || 1, 1), ceiling);
    setLimit(next);
    setRunning(true);
    setStatus("準備中…");
    const timer = setInterval(async () => {
      try {
        const progress = await fetch("/api/progress").then((response) => response.json());
        if (progress.message) setStatus(`${progress.message}${progress.total ? `（${progress.done}/${progress.total}）` : ""}`);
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
        setStatus(data.detail || "中斷");
        return;
      }
      setStatus(data.status || "");
      if (data.ok) onDone(data);
    } catch {
      setStatus("無法連線到服務。");
    } finally {
      clearInterval(timer);
      setRunning(false);
    }
  }
  return { running, status, limit, setLimit, start };
}

/* ---------- layout ---------- */

export function SiteHeader({ current, onPresent, presentDisabled }) {
  return (
    <header className="site-header">
      <div className="brand">
        <span className="logo" aria-hidden="true">RM</span>
        <div>
          <strong>RM-VAES</strong>
          <span>夜間自駕的機器視覺增強系統</span>
        </div>
      </div>
      <nav>
        <a className={current === "lod" ? "active" : ""} href={pageUrl("lod")}>① 測試集驗證</a>
        <a className={current === "rod" ? "active" : ""} href={pageUrl("rod")}>② 真實夜間道路</a>
      </nav>
      <button type="button" className="present-btn" onClick={onPresent} disabled={presentDisabled}>
        ▶ 簡報模式
      </button>
    </header>
  );
}

export function Section({ id, eyebrow, title, lead, children }) {
  return (
    <section className="section" id={id}>
      <div className="section-head">
        {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
        <h2>{title}</h2>
        {lead ? <p className="lead">{lead}</p> : null}
      </div>
      {children}
    </section>
  );
}

export function Stat({ label, value, sub, tone = "default" }) {
  return (
    <div className={`stat ${tone}`}>
      <span className="stat-label">{label}</span>
      <strong className="stat-value">{value}</strong>
      {sub ? <span className="stat-sub">{sub}</span> : null}
    </div>
  );
}

/* ---------- images ---------- */

export function Shot({ src, alt, className = "" }) {
  const [broken, setBroken] = useState(false);
  useEffect(() => setBroken(false), [src]);
  if (!src || broken) return <div className={`missing ${className}`}>尚無影像</div>;
  return <img className={`shot ${className}`} src={src} alt={alt} onError={() => setBroken(true)} />;
}

/** Full-resolution image with detection boxes drawn as SVG, so labels stay sharp at any size. */
export function BoxImage({ view, alt, showGt = false, labelScale = 1 }) {
  const [broken, setBroken] = useState(false);
  useEffect(() => setBroken(false), [view?.src]);
  if (!view?.src || broken) return <div className="missing">尚無影像</div>;
  const [width, height] = view.size;
  const font = Math.max(height * 0.034, 12) * labelScale;
  const stroke = Math.max(height * 0.0045, 2);
  const label = (text, x, y, color) => {
    const w = text.length * font * 0.58 + font * 0.5;
    const top = Math.max(0, y - font * 1.25);
    return (
      <g>
        <rect x={x} y={top} width={w} height={font * 1.25} fill={color} />
        <text x={x + font * 0.25} y={top + font * 0.98} fontSize={font} fill="#fff" fontWeight="700">{text}</text>
      </g>
    );
  };
  return (
    <div className="boximg">
      <img src={view.src} alt={alt} onError={() => setBroken(true)} />
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true">
        {showGt
          ? view.gt.map((box, index) => {
              const [x1, y1, x2, y2] = box.xyxy;
              return (
                <rect key={`g${index}`} x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none"
                  stroke="#facc15" strokeWidth={stroke} strokeDasharray={`${stroke * 3} ${stroke * 2}`} />
              );
            })
          : null}
        {view.pred.map((box, index) => {
          const [x1, y1, x2, y2] = box.xyxy;
          const color = colorOf(box.cls);
          return (
            <g key={`p${index}`}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={color} strokeWidth={stroke} />
              {label(`${box.cls} ${Number(box.conf).toFixed(2)}`, x1, y1, color)}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

/** Drag to wipe between two aligned images. */
export function CompareSlider({ before, after, beforeLabel, afterLabel }) {
  const [position, setPosition] = useState(50);
  if (!before || !after) return null;
  return (
    <div className="compare">
      <img className="compare-after" src={after} alt={afterLabel} />
      <img className="compare-before" src={before} alt={beforeLabel} style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }} />
      <div className="compare-line" style={{ left: `${position}%` }}>
        <span className="compare-knob" aria-hidden="true">⟷</span>
      </div>
      <span className="compare-tag left">{beforeLabel}</span>
      <span className="compare-tag right">{afterLabel}</span>
      <input
        type="range"
        min="0"
        max="100"
        value={position}
        aria-label="拖曳比較前後影像"
        onChange={(event) => setPosition(Number(event.target.value))}
      />
    </div>
  );
}

/* ---------- case picking ---------- */

export function CasePicker({ cases, featured, index, onPick, thumb, badge }) {
  return (
    <div className="picker">
      {featured.length ? (
        <>
          <p className="picker-title">精選案例 <span>（RM-VAES 多找到最多物件的畫面，點選切換）</span></p>
          <div className="thumbs">
            {featured.map((caseIndex) => (
              <button
                type="button"
                key={caseIndex}
                className={caseIndex === index ? "thumb active" : "thumb"}
                onClick={() => onPick(caseIndex)}
              >
                <Shot src={thumb(cases[caseIndex])} alt={`案例 ${cases[caseIndex].id}`} />
                <span className="thumb-badge">{badge(cases[caseIndex])}</span>
              </button>
            ))}
          </div>
        </>
      ) : null}
      <div className="pager">
        <button type="button" onClick={() => onPick(Math.max(0, index - 1))} disabled={index <= 0}>‹ 上一張</button>
        <label>
          全部 {cases.length} 張：
          <select value={cases.length ? index : ""} onChange={(event) => onPick(Number(event.target.value))} disabled={!cases.length}>
            {cases.map((item, itemIndex) => (
              <option key={item.id} value={itemIndex}>#{item.id}</option>
            ))}
          </select>
        </label>
        <button type="button" onClick={() => onPick(Math.min(cases.length - 1, index + 1))} disabled={index >= cases.length - 1}>下一張 ›</button>
      </div>
    </div>
  );
}

/* ---------- how it works ---------- */

export function HowItWorks({ item, inputLabel }) {
  const steps = [
    { key: "in", n: "1", title: inputLabel, src: item?.hdr, text: "車載相機的高動態範圍原始影像，暗部細節還在，但人眼與偵測器看起來幾乎全黑。" },
    { key: "mask", n: "2", title: "AI 標出暗區", src: item?.mask, text: "分割網路只判斷「哪裡太暗」（白色），不產生任何像素，決策可追溯。" },
    { key: "clahe", n: "3", title: "局部對比增強", src: item?.clahe, text: "CLAHE 拉開暗處的對比，但會放大亮處與雜訊，所以不能直接拿來用。" },
    { key: "out", n: "4", title: "平滑融合後輸出", src: item?.output, text: "只在暗區用增強結果、亮處保留原圖，邊界以高斯權重平滑，最後壓成 8-bit 給偵測器。" },
  ];
  return (
    <div className="how">
      {steps.map((step, index) => (
        <div className="how-step" key={step.key}>
          <div className="how-img">
            <Shot src={step.src} alt={step.title} />
            <span className="how-n">{step.n}</span>
          </div>
          <h3>{step.title}</h3>
          <p>{step.text}</p>
          {index < steps.length - 1 ? <span className="how-arrow" aria-hidden="true">→</span> : null}
        </div>
      ))}
    </div>
  );
}

/* ---------- latency ---------- */

const STAGE_ZH = {
  "RM-VAES": "整體前處理",
  "Linear TM": "線性色調映射",
  "YOLO26-SEM-DARK": "暗區分割（AI）",
  CLAHE: "局部對比增強",
  "Gaussian Blur": "遮罩平滑",
  Fusion: "融合",
  "Reinhard TM": "色調映射輸出",
};

export function LatencyBars({ latency, note }) {
  if (!latency?.stages?.length) return <p className="quiet">尚無計時資料。</p>;
  const budget = latency.budgetMs || 30;
  const scale = Math.max(budget * 1.15, ...latency.stages.map((stage) => Number(stage.p50Ms) || 0));
  return (
    <div className="latency">
      <div className="lat-rows">
        {latency.stages.map((stage) => (
          <div className={stage.name === "RM-VAES" ? "lat-row total" : "lat-row"} key={stage.name}>
            <span className="lat-name">{STAGE_ZH[stage.name] ?? stage.name}</span>
            <div className="lat-track">
              <span className="lat-bar" style={{ width: `${Math.min(100, (stage.p50Ms / scale) * 100)}%` }} />
              <span className="lat-budget" style={{ left: `${(budget / scale) * 100}%` }} />
            </div>
            <span className="lat-num">{Number(stage.p50Ms).toFixed(1)} ms</span>
          </div>
        ))}
      </div>
      <p className="quiet small">
        中位數（P50），單位毫秒。紅色虛線為 {budget} ms 即時門檻。CLAHE 與暗區分割在兩條 GPU 串流上同時執行，所以各階段相加會大於整體。{note}
      </p>
      {latency.chart ? (
        <details className="fold">
          <summary>完整延遲基準圖</summary>
          <img src={latency.chart} alt="前處理延遲基準圖" />
        </details>
      ) : null}
    </div>
  );
}

/* ---------- presentation mode ---------- */

export function Presenter({ open, onClose, title, count, index, setIndex, interval, hint, extraKeys, children }) {
  const [playing, setPlaying] = useState(false);
  const root = useRef(null);
  const go = useCallback((step) => setIndex((value) => (count ? (value + step + count) % count : 0)), [count, setIndex]);

  useEffect(() => {
    if (!open) {
      setPlaying(false);
      return undefined;
    }
    const onKey = (event) => {
      if (event.key === "ArrowRight" || event.key === "PageDown") go(1);
      else if (event.key === "ArrowLeft" || event.key === "PageUp") go(-1);
      else if (event.key === " ") setPlaying((value) => !value);
      else if (event.key === "Escape") onClose();
      else if (event.key === "Home") setIndex(0);
      else if (extraKeys?.[event.key.toLowerCase()]) extraKeys[event.key.toLowerCase()]();
      else return;
      event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, go, onClose, setIndex, extraKeys]);

  useEffect(() => {
    if (!open || !playing) return undefined;
    const timer = setTimeout(() => go(1), interval);
    return () => clearTimeout(timer);
  }, [open, playing, index, interval, go]);

  useEffect(() => {
    if (!open) return undefined;
    const onExit = () => {
      if (!document.fullscreenElement) onClose();
    };
    document.addEventListener("fullscreenchange", onExit);
    return () => document.removeEventListener("fullscreenchange", onExit);
  }, [open, onClose]);

  if (!open) return null;
  return (
    <div className="presenter" ref={root}>
      <div className="pres-top">
        <strong>{title}</strong>
        <span className="pres-count">{count ? `${index + 1} / ${count}` : ""}</span>
        <button type="button" onClick={() => setPlaying((value) => !value)}>{playing ? "❚❚ 暫停" : "▶ 自動播放"}</button>
        <button type="button" onClick={onClose}>✕ 離開</button>
      </div>
      <div className="pres-body">{children}</div>
      <div className="pres-hint">← → 切換　空白鍵 自動播放　{hint}　Esc 離開</div>
    </div>
  );
}

export function enterFullscreen() {
  if (document.documentElement.requestFullscreen && !document.fullscreenElement) {
    document.documentElement.requestFullscreen().catch(() => {});
  }
}

export function exitFullscreen() {
  if (document.fullscreenElement && document.exitFullscreen) document.exitFullscreen().catch(() => {});
}

/* ---------- operator ---------- */

export function OperatorPanel({ runner, page, unit, runLabel }) {
  const [open, setOpen] = useState(false);
  const disabled = runner.running || !page || page.available < 1;
  return (
    <>
      {runner.running ? <div className="run-toast">{runner.status || "處理中…"}</div> : null}
      <button type="button" className="gear" onClick={() => setOpen((value) => !value)} aria-label="操作員面板" title="操作員面板">
        ⚙
      </button>
      {open ? (
        <aside className="operator">
          <h3>操作員面板</h3>
          <p className="quiet small">重新跑一次完整流程並更新頁面上所有圖片與數字。張數越多越久。</p>
          <div className="op-row">
            <label>
              {unit}
              <input
                type="number"
                min={1}
                max={page?.ceiling || 1}
                value={runner.limit}
                disabled={disabled}
                onChange={(event) => runner.setLimit(event.target.value)}
              />
            </label>
            <button type="button" onClick={runner.start} disabled={disabled}>{runner.running ? "執行中…" : runLabel}</button>
          </div>
          <p className="op-status">{runner.status}</p>
          <details className="fold">
            <summary>路徑與權重</summary>
            <ul>
              {(page?.paths || []).map((row) => (
                <li key={row.label}>{row.label}：<code>{row.value}</code></li>
              ))}
            </ul>
          </details>
        </aside>
      ) : null}
    </>
  );
}
