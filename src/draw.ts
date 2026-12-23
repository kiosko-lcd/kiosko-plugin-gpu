/**
 * Painting. The normal state is darkness: figures in dim ink, bars in faint
 * ink. Amber and red appear only past the thresholds, so a GPU that runs
 * hot is the one thing on the strip that claims you.
 */
import type { Graphics, Localized, RenderContext, ThemeColors } from '@kiosko/sdk';
import { gib, gpuTempLevel, gpuTitle, mainTemp, tempLevel, vramLevel, vramRatio, watts, type Level, type Thresholds } from './gpu.ts';
import type { GpuDevice, GpuSnapshot, HistoryPoint } from './types.ts';

type Ctx = Pick<RenderContext<unknown, unknown>, 'box' | 'theme' | 'kit' | 't' | 'now' | 'fmt'>;

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

export const TEXT = {
  temp: { en: 'temp', es: 'temp', de: 'Temp', 'zh-Hant': '溫度', 'zh-Hans': '温度' },
  util: { en: 'load', es: 'carga', de: 'Last', 'zh-Hant': '負載', 'zh-Hans': '负载' },
  vram: { en: 'vram', es: 'vram', de: 'VRAM', 'zh-Hant': 'VRAM', 'zh-Hans': '显存' },
  power: { en: 'power', es: 'potencia', de: 'Leistung', 'zh-Hant': '功率', 'zh-Hans': '功率' },
  fan: { en: 'fan', es: 'vent.', de: 'Lüfter', 'zh-Hant': '風扇', 'zh-Hans': '风扇' },
  free: { en: 'free', es: 'libre', de: 'frei', 'zh-Hant': '可用', 'zh-Hans': '可用' },
  other: { en: 'other', es: 'otros', de: 'andere', 'zh-Hant': '其他', 'zh-Hans': '其他' },
  noProcs: { en: 'no processes', es: 'sin procesos', de: 'keine Prozesse', 'zh-Hant': '無處理程序', 'zh-Hans': '无进程' },
  noData: { en: 'no GPU data (needs the gpu/devices source)', es: 'sin datos de GPU (necesita la fuente gpu/devices)', de: 'keine GPU-Daten (braucht die Datenquelle gpu/devices)', 'zh-Hant': '無 GPU 資料（需要 gpu/devices 資料來源）', 'zh-Hans': '无 GPU 数据（需要 gpu/devices 数据源）' },
  unavailable: { en: 'no GPU: {reason}', es: 'sin GPU: {reason}', de: 'keine GPU: {reason}', 'zh-Hant': '無 GPU：{reason}', 'zh-Hans': '无 GPU：{reason}' },
  noMatch: { en: 'no GPU matches the filter', es: 'ninguna GPU coincide con el filtro', de: 'keine GPU passt zum Filter', 'zh-Hant': '沒有符合篩選條件的 GPU', 'zh-Hans': '没有符合筛选条件的 GPU' },
  last: { en: 'last {span}', es: 'últimos {span}', de: 'letzte {span}', 'zh-Hant': '最近 {span}', 'zh-Hans': '最近 {span}' },
  collecting: { en: 'collecting…', es: 'recogiendo…', de: 'sammle…', 'zh-Hant': '收集中…', 'zh-Hans': '采集中…' },
} satisfies Record<string, Localized>;

/** Throttle reasons as `nvidia-smi` names them, in the user's language. */
export const THROTTLE: Record<string, Localized> = {
  'power cap': { en: 'power cap', es: 'tope de potencia', de: 'Leistungslimit', 'zh-Hant': '功耗上限', 'zh-Hans': '功耗上限' },
  'hw slowdown': { en: 'hw slowdown', es: 'freno hw', de: 'HW-Drosselung', 'zh-Hant': '硬體降頻', 'zh-Hans': '硬件降频' },
  thermal: { en: 'thermal', es: 'térmico', de: 'thermisch', 'zh-Hant': '過熱降頻', 'zh-Hans': '过热降频' },
  'hw thermal': { en: 'hw thermal', es: 'térmico hw', de: 'HW thermisch', 'zh-Hant': '硬體過熱降頻', 'zh-Hans': '硬件过热降频' },
  'power brake': { en: 'power brake', es: 'freno de potencia', de: 'Leistungsbremse', 'zh-Hant': '電源制動降頻', 'zh-Hans': '电源制动降频' },
};

const fill = (text: string, vars: Record<string, string | number>) => text.replace(/\{(\w+)\}/g, (_, k: string) => String(vars[k] ?? ''));

export function levelColor(l: Level, c: ThemeColors, normal = c.inkDim): string {
  return l === 'alert' ? c.alert : l === 'warn' ? c.warn : normal;
}

/**
 * Prints why there's nothing to draw, faint; returns false when there is
 * something. An available snapshot without GPUs is one the `gpus` filter emptied.
 */
function drawEmpty(g: Graphics, ctx: Ctx, s: GpuSnapshot | undefined): s is undefined {
  const { box, kit, theme, t } = ctx;
  if (s?.available && s.gpus.length) return false;
  const size = Math.max(10, Math.round(clamp(box.h / 18, 10, 18)));
  const msg = !s ? t(TEXT.noData) : s.available ? t(TEXT.noMatch) : fill(t(TEXT.unavailable), { reason: s.reasonText ? t(s.reasonText) : (s.reason ?? '?') });
  const lines = kit.wrapLines(g, msg, box.w, 4, { size, family: theme.fonts.mono });
  lines.forEach((l, i) => kit.drawTracked(g, l, box.x, box.y + size * 1.2 * (i + 1), { size, family: theme.fonts.mono, color: theme.colors.inkFaint }));
  return true;
}

/** Faint host label above the GPUs; returns the height it took (none where the GPUs need it all). */
function drawLabel(g: Graphics, ctx: Ctx, s: GpuSnapshot, scale: number): number {
  if (!s.label || ctx.box.h < 90) return 0;
  const size = Math.max(10, Math.round(12 * scale));
  ctx.kit.drawClipped(g, s.label, ctx.box.x, ctx.box.y + size, ctx.box.w, { size, family: ctx.theme.fonts.sansBold, tracking: 2 * scale, smallCaps: true, color: ctx.theme.colors.inkFaint });
  return size + 6 * scale;
}

/** Splits the box into one slot per GPU: columns when wide, rows when tall. */
function slots(x: number, y: number, w: number, h: number, n: number, minColW: number, c = w >= h * 1.2 ? clamp(Math.floor(w / minColW), 1, n) : 1): { x: number; y: number; w: number; h: number }[] {
  const rows = Math.ceil(n / c);
  const gap = h < 90 ? 4 : 14;
  const sw = (w - gap * (c - 1)) / c;
  const sh = (h - gap * (rows - 1)) / rows;
  return Array.from({ length: n }, (_, i) => ({ x: x + (i % c) * (sw + gap), y: y + Math.floor(i / c) * (sh + gap), w: sw, h: sh }));
}

function bar(g: Graphics, c: ThemeColors, x: number, y: number, w: number, h: number, ratio: number, color: string): void {
  g.fillStyle = c.bg;
  g.fillRect(x, y, w, h);
  g.fillStyle = color;
  g.fillRect(x, y, Math.max(ratio > 0 ? 2 : 0, Math.round(w * clamp(ratio, 0, 1))), h);
  g.strokeStyle = c.surfaceEdge;
  g.lineWidth = 1;
  g.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
}

/** A GPU with no room for its figures or bar: its name and them in one line. `figures` go from the right. */
function drawOneLine(g: Graphics, ctx: Ctx, d: GpuDevice, r: { x: number; y: number; w: number; h: number }, figures: [text: string, color: string][], color: string): void {
  const { kit, theme } = ctx;
  const size = Math.round(clamp(Math.min(r.h * 0.6, r.w / 12), 10, 24));
  const y = r.y + r.h / 2 + size * 0.36;
  let right = r.x + r.w;
  for (const [text, ink] of figures) right -= kit.drawTracked(g, text, right, y, { size, family: theme.fonts.monoBold, color: ink, align: 'right' }) + size * 0.5;
  const w = Math.max(0, right - r.x);
  const name = { size, family: theme.fonts.sansBold, color };
  kit.drawClipped(g, kit.measureTracked(g, gpuTitle(d), name) <= w ? gpuTitle(d) : `GPU ${d.index}`, r.x, y, w, name);
}

/* ---------- gpu/cards ---------- */

/** Height of a whole card at scale 1: title, figures, two bars and the footer. */
const CARD_H = 196;

export function drawCards(g: Graphics, ctx: Ctx, s: GpuSnapshot | undefined, th: Thresholds): void {
  if (drawEmpty(g, ctx, s)) return;
  const { box } = ctx;
  const top = drawLabel(g, ctx, s!, clamp(box.h / 300, 0.6, 1.4));
  for (const [i, r] of slots(box.x, box.y + top, box.w, box.h - top, s!.gpus.length, 150).entries()) drawCard(g, ctx, s!.gpus[i]!, r, th);
}

function drawCard(g: Graphics, ctx: Ctx, d: GpuDevice, r: { x: number; y: number; w: number; h: number }, th: Thresholds): void {
  const { kit, theme } = ctx;
  const c = theme.colors;
  const f = theme.fonts;
  const s = clamp(Math.min(r.w / 280, r.h / CARD_H), 0.5, 3);
  // Height left over: taller bars, figures and gaps, up to double.
  const v = clamp(r.h / (CARD_H * s), 1, 2);
  const tempL = gpuTempLevel(d, th);
  const temp = mainTemp(d);
  if (r.h < 82 * s) {
    const figures: [string, string][] = [];
    if (d.util !== undefined) figures.push([`${Math.round(d.util)}%`, c.inkDim]);
    if (temp !== undefined) figures.push([`${Math.round(temp)}°`, levelColor(tempL, c)]);
    return drawOneLine(g, ctx, d, r, figures, levelColor(tempL, c));
  }
  const label = { size: Math.max(9, Math.round(12 * s)), family: f.sansBold, tracking: 2.2 * s, smallCaps: true, color: c.inkFaint };
  let y = r.y + Math.round(16 * s);
  kit.drawClipped(g, gpuTitle(d), r.x, y, r.w, { size: Math.max(10, Math.round(16 * s)), family: f.sansBold, tracking: 1.5 * s, color: tempL === 'normal' ? c.inkDim : levelColor(tempL, c) });

  // Big figures: temperature and load.
  const half = r.w / 2;
  const big = Math.round(Math.min(46 * s * v, Math.max(46 * s, half / 2.6)));
  y += big * 0.85 + 10 * s * v;
  kit.drawClipped(g, temp === undefined ? '–' : `${Math.round(temp)}°`, r.x, y, half - 4, { size: big, family: f.monoBold, color: levelColor(tempL, c), tracking: -0.5 * s });
  kit.drawClipped(g, d.util === undefined ? '–' : `${Math.round(d.util)}%`, r.x + half, y, half, { size: big, family: f.monoBold, color: c.inkDim, tracking: -0.5 * s });
  const extra = [d.hotspot !== undefined ? `hot ${Math.round(d.hotspot)}°` : '', d.memTemp !== undefined ? `mem ${Math.round(d.memTemp)}°` : ''].filter(Boolean).join(' ');
  kit.drawClipped(g, extra ? `${ctx.t(TEXT.temp)} · ${extra}` : ctx.t(TEXT.temp), r.x, y + 16 * s, half - 4, label);
  kit.drawClipped(g, ctx.t(TEXT.util), r.x + half, y + 16 * s, half, label);
  y += 16 * s;

  // Bars: VRAM, then power.
  const barH = Math.max(6, Math.round(12 * s * v * v));
  const lead = 24 * s * v;
  const slot = lead + 6 * s + barH;
  const rows: [string, string, number, string][] = [];
  const vr = vramRatio(d);
  if (vr !== undefined) rows.push([ctx.t(TEXT.vram), `${gib(d.memUsed!)}/${gib(d.memTotal!)}`, vr, levelColor(vramLevel(d, th), c, c.inkFaint)]);
  if (d.power !== undefined) rows.push([ctx.t(TEXT.power), d.powerLimit ? `${watts(d.power)}/${watts(d.powerLimit)}` : watts(d.power), d.powerLimit ? d.power / d.powerLimit : 0, c.inkFaint]);
  for (const [name, value, ratio, color] of rows) {
    if (y + slot > r.y + r.h) return;
    y += lead;
    const vw = kit.drawTracked(g, value, r.x + r.w, y, { size: Math.max(10, Math.round(15 * s)), family: f.mono, color: color === c.inkFaint ? c.inkDim : color, align: 'right' });
    kit.drawClipped(g, name, r.x, y, Math.max(0, r.w - vw - 6), label);
    bar(g, c, r.x, y + 6 * s, r.w, barH, ratio, color);
    y += 6 * s + barH;
  }

  // Footer: fan, clocks, throttling — only if there's room.
  const foot = [d.fan !== undefined ? `${ctx.t(TEXT.fan)} ${Math.round(d.fan)}%` : '', d.smClock ? `${Math.round(d.smClock)}MHz` : '', ...(d.throttle ?? []).map((x) => (THROTTLE[x] ? ctx.t(THROTTLE[x]) : x))].filter(Boolean);
  const fs = Math.max(9, Math.round(13 * s));
  if (foot.length && y + fs * 1.8 <= r.y + r.h) {
    const throttled = (d.throttle?.length ?? 0) > 0 && d.throttle!.some((x) => /thermal|slowdown|brake/.test(x));
    kit.drawClipped(g, foot.join(' · '), r.x, Math.min(y + fs * 1.6 * v, r.y + r.h - fs * 0.25), r.w, { size: fs, family: f.mono, color: throttled ? c.warn : c.inkFaint });
  }
}

/* ---------- gpu/vram ---------- */

/** Columns that let the bars and their text be biggest: a monitor stacks two GPUs, a strip sets them side by side. */
function vramColumns(w: number, h: number, n: number): number {
  const scale = (cols: number) => Math.min(w / cols / 420, h / Math.ceil(n / cols) / 110);
  let best = 1;
  for (let cols = 2; cols <= n && w / cols >= 200; cols++) if (scale(cols) > scale(best)) best = cols;
  return best;
}

export function drawVram(g: Graphics, ctx: Ctx, s: GpuSnapshot | undefined, th: Thresholds, maxProcs: number): void {
  if (drawEmpty(g, ctx, s)) return;
  const { box, kit, theme } = ctx;
  const c = theme.colors;
  const f = theme.fonts;
  const gpus = s!.gpus.filter((d) => d.memTotal);
  const top = drawLabel(g, ctx, s!, clamp(box.h / 300, 0.6, 1.4));
  for (const [i, r] of slots(box.x, box.y + top, box.w, box.h - top, gpus.length, 420, vramColumns(box.w, box.h - top, gpus.length)).entries()) {
    const d = gpus[i]!;
    const sc = clamp(Math.min(r.h / 110, r.w / 420), 0.5, 3);
    const level = vramLevel(d, th);
    const used = d.memUsed ?? 0;
    const total = d.memTotal!;
    if (r.h < 42 * sc) {
      drawOneLine(g, ctx, d, r, [[`${gib(used)}/${gib(total)}`, levelColor(level, c)]], c.inkDim);
      continue;
    }
    const titleY = r.y + Math.round(16 * sc);
    const vw = kit.drawTracked(g, `${gib(used)} / ${gib(total)}`, r.x + r.w, titleY, { size: Math.max(10, Math.round(17 * sc)), family: f.monoBold, color: levelColor(level, c), align: 'right' });
    kit.drawClipped(g, gpuTitle(d), r.x, titleY, Math.max(0, r.w - vw - 10), { size: Math.max(10, Math.round(15 * sc)), family: f.sansBold, tracking: 1.5 * sc, color: c.inkDim });
    const by = titleY + 8 * sc;
    const rest = r.y + r.h - by;
    const bh = Math.round(Math.max(10, Math.min(clamp(rest * 0.55, 36 * sc, Math.max(86 * sc, r.w * 0.35)), rest - (rest > 40 * sc ? 22 * sc : 0))));
    g.fillStyle = c.bg;
    g.fillRect(r.x, by, r.w, bh);
    // Process segments, biggest first; the rest of what's used is "other".
    const procs = (d.processes ?? []).filter((p) => p.mib > 0).sort((a, b) => b.mib - a.mib);
    const shown = procs.slice(0, maxProcs);
    const hidden = procs.slice(maxProcs).reduce((a, p) => a + p.mib, 0);
    const other = Math.max(0, used - shown.reduce((a, p) => a + p.mib, 0));
    const segs: [string, number][] = shown.map((p) => [p.name, p.mib]);
    if (other >= total * 0.01 || (hidden && other)) segs.push([procs.length ? ctx.t(TEXT.other) : '', other]);
    const lit = level === 'normal' ? [c.inkDim, c.inkFaint] : [levelColor(level, c), levelColor(level, c)];
    let x = r.x;
    const ts = Math.max(9, Math.round(Math.min(15 * sc, bh * 0.5)));
    segs.forEach(([name, mib], k) => {
      const w = Math.round((mib / total) * r.w);
      if (w <= 0) return;
      g.globalAlpha = level === 'normal' ? 1 : k % 2 ? 0.55 : 0.85;
      g.fillStyle = lit[k % 2]!;
      g.fillRect(x, by, Math.max(1, w - 1), bh);
      g.globalAlpha = 1;
      const txt = name ? `${name} ${gib(mib)}` : gib(mib);
      if (w > ts * 2.5) kit.drawClipped(g, txt, x + 5 * sc, by + bh / 2 + ts * 0.35, w - 10 * sc, { size: ts, family: f.monoBold, color: c.bg });
      x += w;
    });
    g.strokeStyle = c.surfaceEdge;
    g.lineWidth = 1;
    g.strokeRect(r.x + 0.5, by + 0.5, r.w - 1, bh - 1);
    // Under the bar: the free space, and the processes, which the bar can't always name: one per line when they fit.
    const left = r.y + r.h - by - bh;
    if (left < 16 * sc) continue;
    const names = procs.slice(0, maxProcs).map((p) => `${p.name} ${gib(p.mib)}`);
    const each = names.length > 1 && left >= names.length * 22 * sc;
    const lines = each ? names : [names.length ? names.join(' · ') : d.processes ? ctx.t(TEXT.noProcs) : ''];
    const ls = Math.max(9, Math.round(clamp(left / lines.length / 1.6, 13 * sc, 18 * sc)));
    const small = { size: ls, family: f.mono, color: c.inkFaint };
    const fw = kit.drawTracked(g, `${gib(Math.max(0, total - used))} ${ctx.t(TEXT.free)}`, r.x + r.w, by + bh + ls * 1.25, { ...small, align: 'right' });
    lines.forEach((l, k) => kit.drawClipped(g, l, r.x, by + bh + ls * (1.25 + 1.45 * k), Math.max(0, r.w - (k ? 0 : fw + 12)), small));
  }
}

/* ---------- gpu/history ---------- */


export function drawHistory(g: Graphics, ctx: Ctx, s: GpuSnapshot | undefined, th: Thresholds, windowMs: number): void {
  if (drawEmpty(g, ctx, s)) return;
  const { box, kit, theme, now } = ctx;
  const c = theme.colors;
  const f = theme.fonts;
  const top = drawLabel(g, ctx, s!, clamp(box.h / 300, 0.6, 1.4));
  for (const [i, r] of slots(box.x, box.y + top, box.w, box.h - top, s!.gpus.length, 300).entries()) {
    const d = s!.gpus[i]!;
    const sc = clamp(Math.min(r.h / 220, r.w / 360), 0.5, 2.2);
    const level = gpuTempLevel(d, th);
    const titleY = r.y + Math.round(15 * sc);
    const nowTxt = `${d.temp !== undefined ? `${Math.round(d.temp)}°` : '–'}  ${d.util !== undefined ? `${Math.round(d.util)}%` : '–'}`;
    const vw = kit.drawTracked(g, nowTxt, r.x + r.w, titleY, { size: Math.max(10, Math.round(17 * sc)), family: f.monoBold, color: levelColor(level, c), align: 'right' });
    kit.drawClipped(g, gpuTitle(d), r.x, titleY, Math.max(0, r.w - vw - 10), { size: Math.max(10, Math.round(15 * sc)), family: f.sansBold, tracking: 1.5 * sc, color: c.inkDim });
    const footH = r.h > 110 ? 18 * sc : 0;
    const cy = titleY + 10 * sc;
    const ch = r.y + r.h - cy - footH;
    if (ch < 16) continue;
    g.fillStyle = c.bg;
    g.fillRect(r.x, cy, r.w, ch);
    const pts = (s!.history[d.uuid] ?? []).filter((p) => p[0] >= now - windowMs);
    const px = (t: number) => r.x + ((t - (now - windowMs)) / windowMs) * r.w;
    // Temperature scale 20..max(100, alert+5) °C; the red line, faint and dashed.
    const tMin = 20;
    const tMax = Math.max(100, th.tempAlert + 5);
    const ty = (v: number) => cy + ch - ((clamp(v, tMin, tMax) - tMin) / (tMax - tMin)) * ch;
    g.strokeStyle = c.surfaceEdge;
    g.setLineDash([4, 4]);
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(r.x, Math.round(ty(th.tempAlert)) + 0.5);
    g.lineTo(r.x + r.w, Math.round(ty(th.tempAlert)) + 0.5);
    g.stroke();
    g.setLineDash([]);
    if (pts.length < 2) {
      kit.drawClipped(g, ctx.t(TEXT.collecting), r.x + 6, cy + ch / 2, r.w - 12, { size: Math.max(9, Math.round(13 * sc)), family: f.mono, color: c.inkFaint });
    } else {
      // Load as a faint filled area (0..100 %), temperature as a line on top, both
      // kept inside the chart: a thick line at 20 °C or at either end would spill half its width out.
      g.save();
      g.beginPath();
      g.rect(r.x, cy, r.w, ch);
      g.clip();
      area(g, pts, px, (p) => (p[2] === null ? null : cy + ch - (clamp(p[2], 0, 100) / 100) * ch), cy + ch, c.inkFaint);
      line(g, pts, px, (p) => (p[1] === null ? null : ty(p[1])), (p) => levelColor(tempLevel(p[1] ?? undefined, th), c), Math.max(1.5, 2.5 * sc));
      g.restore();
    }
    g.strokeStyle = c.surfaceEdge;
    g.strokeRect(r.x + 0.5, cy + 0.5, r.w - 1, ch - 1);
    if (footH) {
      const lbl = { size: Math.max(9, Math.round(11 * sc)), family: f.sansBold, tracking: 2 * sc, smallCaps: true, color: c.inkFaint };
      // Baseline high enough for the descent of "▒" to stay in the box.
      const fy = Math.min(cy + ch + 14 * sc, r.y + r.h - Math.ceil(lbl.size * 0.32));
      kit.drawClipped(g, `${ctx.t(TEXT.temp)} — ${ctx.t(TEXT.util)} ▒`, r.x, fy, r.w / 2, lbl);
      kit.drawTracked(g, fill(ctx.t(TEXT.last), { span: ctx.fmt.duration(windowMs, { round: 'nearest', compact: true }) }), r.x + r.w, fy, { ...lbl, align: 'right' });
    }
  }
}

function area(g: Graphics, pts: HistoryPoint[], px: (t: number) => number, py: (p: HistoryPoint) => number | null, base: number, color: string): void {
  g.fillStyle = color;
  g.globalAlpha = 0.6;
  let open = false;
  let lastX = 0;
  g.beginPath();
  for (const p of pts) {
    const y = py(p);
    const x = px(p[0]);
    if (y === null) {
      if (open) g.lineTo(lastX, base);
      open = false;
      continue;
    }
    if (!open) {
      g.moveTo(x, base);
      open = true;
    }
    g.lineTo(x, y);
    lastX = x;
  }
  if (open) g.lineTo(lastX, base);
  g.closePath();
  g.fill();
  g.globalAlpha = 1;
}

function line(g: Graphics, pts: HistoryPoint[], px: (t: number) => number, py: (p: HistoryPoint) => number | null, color: (p: HistoryPoint) => string, width: number): void {
  g.lineWidth = width;
  g.lineJoin = 'round';
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1]!;
    const b = pts[i]!;
    const ya = py(a);
    const yb = py(b);
    if (ya === null || yb === null) continue;
    g.strokeStyle = color(b);
    g.beginPath();
    g.moveTo(px(a[0]), ya);
    g.lineTo(px(b[0]), yb);
    g.stroke();
  }
}
