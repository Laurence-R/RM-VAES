import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  CasePicker,
  CompareSlider,
  HowItWorks,
  LatencyBars,
  OperatorPanel,
  Presenter,
  Section,
  Shot,
  SiteHeader,
  Stat,
  colorOf,
  enterFullscreen,
  exitFullscreen,
  ms,
  usePage,
  useRunner,
} from "./shared.jsx";
import "./styles.css";

const SIDES = [
  { key: "linear", title: "一般相機處理", tag: "原本", det: "linearDet", stats: "linearStats" },
  { key: "fused", title: "RM-VAES", tag: "本專題", det: "fusedDet", stats: "fusedStats" },
];

function Hero({ headline }) {
  const h = headline;
  const ratio = h?.width && h?.height ? ((h.width * h.height) / (1200 * 800)).toFixed(1) : null;
  const times = h?.linearTotal ? (h.fusedTotal / h.linearTotal).toFixed(1) : null;
  return (
    <section className="hero">
      <p className="eyebrow">
        ROD 真實夜間道路 · {h?.n ?? "—"} 幀連續畫面 · {h?.width ?? "—"}×{h?.height ?? "—"} 24-bit RAW
      </p>
      <h1>不用重新訓練，現成偵測器立刻看得更多</h1>
      <p className="hero-lead">
        這是真實道路上連續拍攝的夜間相機原始影像。左右兩邊用的是<b>同一個、沒有重新訓練的 YOLO26l 偵測器</b>：
        左邊輸入一般相機處理後的影像，右邊先經過 RM-VAES。
      </p>
      <div className="stats">
        <Stat
          tone="good"
          label="偵測到的物件（全部幀加總）"
          value={h ? `${h.linearTotal} → ${h.fusedTotal}` : "—"}
          sub={times ? `約為原本的 ${times} 倍` : ""}
        />
        <Stat
          tone="good"
          label="偵測數變多的畫面"
          value={h ? `${h.moreFrames} / ${h.n}` : "—"}
          sub={h ? `變少的只有 ${h.fewerFrames} 幀` : ""}
        />
        <Stat
          label="每幀前處理時間（中位數）"
          value={ms(h?.p50Ms)}
          sub={ratio ? `${h.width}×${h.height} 全解析度，像素量約為 LOD 影像的 ${ratio} 倍` : ""}
        />
        <Stat label="即插即用" value="偵測器不必重訓" sub="直接接在現成 YOLO26l 前面，偵測器權重完全不變" />
      </div>
      <p className="caveat">
        ROD 沒有人工標註，所以這裡比較的是「偵測到多少物件」。數量變多不保證每一個都正確，請搭配下方畫面判斷。
      </p>
    </section>
  );
}

function SideCard({ side, item, big = false }) {
  const stats = item?.[side.stats];
  return (
    <figure className={`flow-card ${side.key === "fused" ? "ours" : "baseline"}${big ? " big" : ""}`}>
      <figcaption>
        <span className="flow-title">{side.title}</span>
        <span className="flow-tag">{side.tag}</span>
      </figcaption>
      <Shot src={item?.[side.det]} alt={`${side.title} 偵測結果`} />
      <div className="found">
        <span className="found-text">偵測到 <b>{stats?.total ?? "—"}</b> 個物件</span>
        <span className="chips">
          {(stats?.items || []).map((entry) => (
            <span className="chip" key={entry.name} style={{ "--c": colorOf(entry.name) }}>
              {entry.name} {entry.count}
            </span>
          ))}
        </span>
      </div>
    </figure>
  );
}

function App() {
  const { page, setPage, error } = usePage("無法讀取應用資料，請確認服務已啟動。");
  const [index, setIndex] = useState(0);
  const [presenting, setPresenting] = useState(false);
  const picked = useRef(false);
  const runner = useRunner(page, (data) => {
    setPage(data);
    setIndex(data.featured?.[0] ?? 0);
  });

  useEffect(() => {
    if (page && !picked.current) {
      picked.current = true;
      setIndex(page.featured?.[0] ?? 0);
      if (window.location.hash === "#present" && page.cases?.length) setPresenting(true);
    }
  }, [page]);

  const cases = page?.cases || [];
  const item = cases[index] || null;
  const h = page?.headline;

  const openPresenter = () => {
    enterFullscreen();
    setIndex(0);
    setPresenting(true);
  };
  const closePresenter = () => {
    exitFullscreen();
    setPresenting(false);
  };

  return (
    <>
      <SiteHeader current="rod" onPresent={openPresenter} presentDisabled={!cases.length} />
      <main className="page">
        {error ? <p className="error">{error}</p> : null}
        <Hero headline={h} />

        <Section
          id="compare"
          eyebrow="逐幀比較"
          title="同一幀畫面，加與不加 RM-VAES"
          lead="彩色框是偵測器找到的物件與信心分數。簡報模式按空白鍵可以連續播放，看起來就像行車影片。"
        >
          {cases.length ? (
            <>
              <CasePicker
                cases={cases}
                featured={page?.featured || []}
                index={index}
                onPick={setIndex}
                thumb={(entry) => entry.output}
                badge={(entry) => `+${entry.fusedStats.total - entry.linearStats.total}`}
              />
              <div className="flow-grid two">
                {SIDES.map((side) => (
                  <SideCard key={side.key} side={side} item={item} />
                ))}
              </div>
            </>
          ) : (
            <p className="empty">尚未匯出任何畫面。請由右下角操作員面板執行一次處理。</p>
          )}
        </Section>

        <Section id="slider" eyebrow="前後對照" title="拖曳看差異" lead="左邊是一般相機處理後的影像，右邊是 RM-VAES 的輸出。">
          <CompareSlider before={item?.linear} after={item?.output} beforeLabel="原本" afterLabel="RM-VAES" />
        </Section>

        <Section id="how" eyebrow="方法" title="RM-VAES 怎麼做到的" lead="四個步驟，全部在 GPU 上完成；第 2 步與第 3 步同時進行。">
          <HowItWorks item={item} inputLabel="24-bit RAW 輸入" />
        </Section>

        <Section id="latency" eyebrow="速度" title="前處理各階段耗時" lead={`以 ${h?.width ?? "—"}×${h?.height ?? "—"} 全解析度、共 ${h?.n ?? "—"} 幀計算。`}>
          <LatencyBars latency={page?.latency} note="這裡的影像是全解析度，未先縮小；1200×800 的 LOD 影像約 15 ms。" />
        </Section>
      </main>

      <Presenter
        open={presenting}
        onClose={closePresenter}
        title="RM-VAES · 真實夜間道路"
        count={cases.length}
        index={index}
        setIndex={setIndex}
        interval={600}
        hint=""
      >
        <div className="slide-stats">
          <span>全部幀偵測數　{h?.linearTotal ?? "—"} → <b>{h?.fusedTotal ?? "—"}</b></span>
          <span>同一個 YOLO26l，未重新訓練</span>
          <span className="slide-id">{item?.id}</span>
        </div>
        <div className="slide-grid two">
          {SIDES.map((side) => (
            <SideCard key={side.key} side={side} item={item} big />
          ))}
        </div>
      </Presenter>

      <OperatorPanel runner={runner} page={page} unit="幀數" runLabel="重新處理" />
    </>
  );
}

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
