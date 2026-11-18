import { useEffect, useMemo, useRef, useState } from "react";
import {
  BoxImage,
  CasePicker,
  CompareSlider,
  HowItWorks,
  LatencyBars,
  OperatorPanel,
  Presenter,
  RunDialog,
  Section,
  SiteHeader,
  Stat,
  enterFullscreen,
  exitFullscreen,
  ms,
  pct,
  points,
  usePage,
  useRunner,
} from "./shared.jsx";

const FLOWS = [
  { key: "baseline", title: "一般相機處理", tag: "原本", sub: "8-bit 暗光影像 → YOLO26n" },
  { key: "sci", title: "SCI++", tag: "2025 低光增強網路", sub: "同一張影像先經神經網路增強 → YOLO26n" },
  { key: "ours", title: "RM-VAES", tag: "本專題", sub: "16-bit HDR → RM-VAES → YOLO26n" },
];

const METRICS = [
  { label: "mAP50", zh: "整體偵測準確度" },
  { label: "mAP50-95", zh: "框選位置的精準度" },
  { label: "Recall", zh: "物件被找到的比例" },
  { label: "Precision", zh: "找到的物件是對的比例" },
  { label: "F1", zh: "準確與找全的平衡" },
  { label: "FPS", zh: "每秒可處理張數（只算前處理）" },
];

function Hero({ headline }) {
  const m = headline?.metrics;
  const found = headline?.found;
  const budget = headline?.budgetMs ?? 30;
  const realtime = headline?.p50Ms != null && headline.p50Ms < budget;
  return (
    <section className="hero">
      <p className="eyebrow">LOD 低光物件偵測測試集 · {headline?.n ?? "—"} 張夜間影像</p>
      <h1>讓物件偵測器在夜裡也看得見</h1>
      <p className="hero-lead">
        夜間相機畫面常常暗部全黑、亮部過曝，用一般影像訓練的偵測器因此漏看暗處的物件。
        RM-VAES 直接從相機的 16-bit 高動態範圍（HDR）影像出發，<b>只增強太暗的區域</b>，
        再交給現有偵測器使用；而且神經網路只負責「標出哪裡太暗」，影像本身由可解釋的傳統演算法修改。
      </p>
      <div className="stats">
        <Stat
          tone="good"
          label="整體偵測準確度（mAP50）"
          value={pct(m?.ours?.map50)}
          sub={`原本 ${pct(m?.baseline?.map50)}，提升 ${points(m?.baseline?.map50, m?.ours?.map50)}`}
        />
        <Stat
          tone="good"
          label="找到的物件"
          value={found?.gt ? `${found.ours} / ${found.gt}` : "—"}
          sub={found?.gt ? `原本 ${found.baseline} 個，多找到 ${found.ours - found.baseline} 個` : ""}
        />
        <Stat
          tone={realtime ? "good" : "default"}
          label="每張前處理時間（中位數）"
          value={ms(headline?.p50Ms)}
          sub={realtime ? `低於 ${budget} ms 即時門檻，約 ${(1000 / headline.p50Ms).toFixed(0)} 張／秒` : `即時門檻 ${budget} ms`}
        />
        <Stat label="可解釋、可驗證" value="AI 不改像素" sub="神經網路只輸出暗區遮罩，對應車用安全標準 ISO 21448 重視的可驗證性" />
      </div>
    </section>
  );
}

function FlowCard({ flow, item, showGt, big = false }) {
  const view = item?.views?.[flow.key];
  const found = item?.found;
  const total = found?.gt ?? 0;
  const value = found?.[flow.key];
  return (
    <figure className={`flow-card ${flow.key}${big ? " big" : ""}`}>
      <figcaption>
        <span className="flow-title">{flow.title}</span>
        <span className="flow-tag">{flow.tag}</span>
      </figcaption>
      <BoxImage view={view} alt={`${flow.title} 偵測結果`} showGt={showGt} labelScale={big ? 1.4 : 1} />
      <div className="found">
        <span className="found-text">
          找到 <b>{value ?? "—"}</b> / {total} 個物件
        </span>
        <span className="found-bar"><i style={{ width: `${total && value != null ? (value / total) * 100 : 0}%` }} /></span>
      </div>
      {big ? null : <p className="flow-sub">{flow.sub}</p>}
    </figure>
  );
}

function MetricsTable({ rows }) {
  const byLabel = Object.fromEntries((rows || []).map((row) => [row.label, row]));
  return (
    <table className="metrics">
      <thead>
        <tr>
          <th>指標</th>
          <th className="num">一般相機處理</th>
          <th className="num">SCI++</th>
          <th className="num ours">RM-VAES</th>
        </tr>
      </thead>
      <tbody>
        {METRICS.filter((metric) => byLabel[metric.label]).map((metric) => (
          <tr key={metric.label}>
            <td>
              <b>{metric.label}</b>
              <span className="metric-zh">{metric.zh}</span>
            </td>
            {byLabel[metric.label].cells.map((cell, index) => (
              <td key={index} className={`num${index === 2 ? " ours" : ""}${cell.higher ? " best" : ""}`}>
                {cell.text}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export default function App() {
  const { page, setPage, error } = usePage("無法讀取比較資料，請確認服務已啟動。");
  const [index, setIndex] = useState(0);
  const [showGt, setShowGt] = useState(false);
  const [presenting, setPresenting] = useState(false);
  const [withSci, setWithSci] = useState(true);
  const [runOpen, setRunOpen] = useState(false);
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
      if (window.location.hash === "#run") setRunOpen(true);
    }
  }, [page]);

  const cases = page?.cases || [];
  const item = cases[index] || null;
  const headline = page?.headline;
  const m = headline?.metrics;
  const presentKeys = useMemo(
    () => ({ g: () => setShowGt((value) => !value), s: () => setWithSci((value) => !value) }),
    [],
  );
  const slideFlows = withSci ? FLOWS : FLOWS.filter((flow) => flow.key !== "sci");

  const openPresenter = () => {
    enterFullscreen();
    setPresenting(true);
  };
  const closePresenter = () => {
    exitFullscreen();
    setPresenting(false);
  };

  return (
    <>
      <SiteHeader
        current="lod"
        onPresent={openPresenter}
        presentDisabled={!cases.length}
        onRun={() => {
          if (!runner.running) runner.setLimit(Math.min(4, page?.ceiling || 4));
          setRunOpen(true);
        }}
        runner={runner}
      />
      <RunDialog
        open={runOpen}
        onClose={() => setRunOpen(false)}
        runner={runner}
        page={page}
        unit="張"
        title="開始處理測試集"
        intro="從測試集取出成對的影像，依序跑三種流程（一般相機處理、SCI++、RM-VAES）、計算指標與各階段延遲，完成後整頁會更新。"
        resultHref="compare"
      />
      <main className="page">
        {error ? <p className="error">{error}</p> : null}
        <Hero headline={headline} />

        <Section
          id="compare"
          eyebrow="逐張比較"
          title="同一個夜晚，三種處理方式"
          lead="三條流程使用同一張夜間影像與同一種偵測器架構。彩色框是偵測器找到的物件；勾選下方選項可疊上人工標註的正確答案。"
        >
          <CasePicker
            cases={cases}
            featured={page?.featured || []}
            index={index}
            onPick={setIndex}
            thumb={(entry) => entry.output}
            badge={(entry) => `+${entry.found.ours - entry.found.baseline}`}
          />
          <label className="toggle">
            <input type="checkbox" checked={showGt} onChange={(event) => setShowGt(event.target.checked)} />
            顯示正確答案（黃色虛線框）
          </label>
          <div className="flow-grid">
            {FLOWS.map((flow) => (
              <FlowCard key={flow.key} flow={flow} item={item} showGt={showGt} />
            ))}
          </div>
          {item?.wallMs ? <p className="quiet small center">這張影像的 RM-VAES 前處理時間：{ms(item.wallMs)}</p> : null}
        </Section>

        <Section
          id="slider"
          eyebrow="前後對照"
          title="拖曳看差異"
          lead="左邊是一般相機處理後的影像，右邊是 RM-VAES 的輸出。注意暗處的車輛、建築與路面細節。"
        >
          <CompareSlider
            before={item?.views?.baseline?.src}
            after={item?.views?.ours?.src}
            beforeLabel="原本"
            afterLabel="RM-VAES"
          />
        </Section>

        <Section id="how" eyebrow="方法" title="RM-VAES 怎麼做到的" lead="四個步驟，全部在 GPU 上完成；第 2 步與第 3 步同時進行。">
          <HowItWorks item={item} inputLabel="16-bit HDR 輸入" />
        </Section>

        <Section
          id="results"
          eyebrow="完整結果"
          title={`${headline?.n ?? "—"} 張測試影像的平均表現`}
          lead="綠色粗體是三者中最好的數字。"
        >
          <div className="results">
            <div>
              <div className="table-wrap">
                <MetricsTable rows={page?.metrics} />
              </div>
              <p className="quiet small">
                每種前處理各自訓練一個 YOLO26n 偵測器（相同架構與訓練設定），比較的是整條流程。
                偵測信心閾值 {page?.conf ?? 0.25}，以 IoU 0.5 判定是否找到。
                FPS 只計前處理：SCI++ 從 8-bit 影像開始、只跑一個小型網路；RM-VAES 處理 16-bit HDR 並包含暗區分割網路。
              </p>
            </div>
            <div>
              <h3 className="sub-title">前處理各階段耗時</h3>
              <LatencyBars latency={page?.latency} />
            </div>
          </div>
        </Section>
      </main>

      <Presenter
        open={presenting}
        onClose={closePresenter}
        title="RM-VAES · LOD 測試集"
        count={cases.length}
        index={index}
        setIndex={setIndex}
        interval={4000}
        hint="G 顯示正確答案　S 顯示／隱藏 SCI++"
        extraKeys={presentKeys}
      >
        <div className="slide-stats">
          <span>mAP50　{pct(m?.baseline?.map50)} → <b>{pct(m?.ours?.map50)}</b></span>
          <span>找到物件　{headline?.found?.baseline ?? "—"} → <b>{headline?.found?.ours ?? "—"}</b> / {headline?.found?.gt ?? "—"}</span>
          <span>前處理　<b>{ms(headline?.p50Ms)}</b></span>
          <span className="slide-id">#{item?.id}</span>
        </div>
        <div className={`slide-grid ${withSci ? "three" : "two"}`}>
          {slideFlows.map((flow) => (
            <FlowCard key={flow.key} flow={flow} item={item} showGt={showGt} big />
          ))}
        </div>
      </Presenter>

      <OperatorPanel runner={runner} page={page} unit="張數" runLabel="重新測試" />
    </>
  );
}
