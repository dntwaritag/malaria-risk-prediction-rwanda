import chromium from "@sparticuz/chromium"; import puppeteer from "puppeteer-core"; import fs from "fs";
const OUT = process.argv[2]; fs.mkdirSync(OUT, { recursive: true });
const routes = ["", "overview", "clusters", "assess", "performance", "insights", "method", "library", "api"];
const b = await puppeteer.launch({ args: [...chromium.args, "--no-sandbox"], executablePath: await chromium.executablePath(), headless: "shell" });
const problems = [];
for (const [name, vp, theme] of [["desktop", { width: 1440, height: 900 }, "light"], ["desktop-dark", { width: 1440, height: 900 }, "dark"], ["mobile", { width: 390, height: 844, isMobile: true, deviceScaleFactor: 2 }, "light"]]) {
  const p = await b.newPage(); await p.setViewport(vp);
  await p.evaluateOnNewDocument((t) => { try { localStorage.setItem("ml-theme", t); localStorage.setItem("ml-motion", "off"); } catch {} }, theme);
  p.on("console", (m) => { if (["error", "warning"].includes(m.type())) problems.push(`[${name}] console ${m.type()}: ${m.text()}`); });
  p.on("pageerror", (e) => problems.push(`[${name}] pageerror: ${e.message}`));
  p.on("requestfailed", (r) => problems.push(`[${name}] requestfailed: ${r.url()}`));
  p.on("response", (r) => { if (r.status() >= 400) problems.push(`[${name}] HTTP ${r.status()} ${r.url()}`); });
  for (const r of routes) {
    await p.goto(`http://127.0.0.1:8080/#/${r ? "app/" + r : ""}`, { waitUntil: "networkidle0" });
    await new Promise((s) => setTimeout(s, 500));
    await p.screenshot({ path: `${OUT}/${name}-${r || "landing"}.png`, fullPage: r === "" || name === "mobile" ? false : false });
    const overflow = await p.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 2);
    if (overflow) problems.push(`[${name}] horizontal overflow on ${r || "landing"}`);
  }
  await p.close();
}
console.log(problems.length ? problems.join("\n") : "NO PROBLEMS"); await b.close();
