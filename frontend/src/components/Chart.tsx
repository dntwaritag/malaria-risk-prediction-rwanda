import { useEffect, useRef, useState } from "react";
import * as echarts from "echarts/core";
import { BarChart, LineChart, ScatterChart } from "echarts/charts";
import { GridComponent, TooltipComponent, LegendComponent, MarkLineComponent, DataZoomComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { EChartsCoreOption } from "echarts/core";

echarts.use([BarChart, LineChart, ScatterChart, GridComponent, TooltipComponent, LegendComponent, MarkLineComponent, DataZoomComponent, CanvasRenderer]);

export const TIER_COLOR: Record<string, string> = { Highest: "#DC2626", High: "#F59E0B", Medium: "#0D9488", Lower: "#64748B" };

function cssVar(name: string) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

interface Props {
  option: EChartsCoreOption; height?: number; label: string;
  onPointClick?: (p: { name: string; dataIndex: number; seriesName?: string }) => void;
}

/** Canvas ECharts wrapper: themed from CSS variables, resizes with its container, announces a text label for screen readers. */
export function Chart({ option, height = 320, label, onPointClick }: Props) {
  const el = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);
  const [theme, setTheme] = useState(document.documentElement.dataset.theme);

  useEffect(() => {
    const obs = new MutationObserver(() => setTheme(document.documentElement.dataset.theme));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => obs.disconnect();
  }, []);

  useEffect(() => {
    if (!el.current) return;
    const c = echarts.init(el.current, undefined, { renderer: "canvas" });
    chart.current = c;
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(el.current);
    return () => { ro.disconnect(); c.dispose(); chart.current = null; };
  }, []);

  useEffect(() => {
    const c = chart.current;
    if (!c) return;
    const text = cssVar("--muted"), line = cssVar("--line"), fg = cssVar("--fg");
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    c.setOption({
      animation: !reduce, textStyle: { color: text, fontFamily: "inherit" },
      tooltip: { backgroundColor: cssVar("--panel"), borderColor: line, textStyle: { color: fg }, confine: true },
      ...option,
    } as EChartsCoreOption, true);
    c.off("click");
    if (onPointClick) c.on("click", (p) => onPointClick({ name: String(p.name), dataIndex: p.dataIndex, seriesName: p.seriesName }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [option, theme]);

  return <div ref={el} role="img" aria-label={label} style={{ height, width: "100%" }} />;
}

export const axisStyle = () => ({
  axisLine: { lineStyle: { color: cssVar("--line") } },
  axisLabel: { color: cssVar("--muted") },
  splitLine: { lineStyle: { color: cssVar("--line"), opacity: 0.6 } },
});
