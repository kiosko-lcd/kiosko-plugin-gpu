import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as kit from '@loksly/lcd-canvas-kit';
import { DEFAULT_WORKDAY, THEMES, createBaseContext, localize, type RenderContext } from '@kiosko/sdk';
import { createCanvas, loadImage } from '@napi-rs/canvas';
import { anyAlert, anyBusy, DEFAULT_THRESHOLDS as T, filterGpus, gib, gpuTitle, gpuTempLevel, pushHistory, shortName, vramLevel } from './gpu.ts';
import plugin, { cards, DEMO_GPUS, demoSnapshot, deps, devices, historyWidget, readDevices, vram } from './index.ts';
import { DEVICES_SOURCE, type GpuSnapshot, type HistoryPoint } from './types.ts';

test('names: GPU index · short model', () => {
  assert.equal(gpuTitle({ index: 0, name: 'NVIDIA GeForce RTX 4090' }), 'GPU 0 · RTX 4090');
  assert.equal(shortName('NVIDIA RTX A6000'), 'RTX A6000');
  assert.equal(shortName('Radeon RX 7900 XTX'), 'RX 7900 XTX');
  assert.equal(shortName('Intel(R) Arc(TM) A770 Graphics'), 'Arc A770');
  assert.equal(shortName('NVIDIA'), 'NVIDIA');
});

test('levels: the core temperature counts; VRAM in %', () => {
  assert.equal(gpuTempLevel({ index: 0, uuid: 'a', name: 'x', temp: 70 }, T), 'normal');
  assert.equal(gpuTempLevel({ index: 0, uuid: 'a', name: 'x', temp: 70, memTemp: 92 }, T), 'normal', 'GDDR6X at 92 °C is normal life');
  assert.equal(gpuTempLevel({ index: 0, uuid: 'a', name: 'x', hotspot: 93 }, T), 'alert', 'no core sensor: the hotspot counts');
  assert.equal(gpuTempLevel({ index: 0, uuid: 'a', name: 'x', temp: 83 }, T), 'warn');
  assert.equal(vramLevel(DEMO_GPUS[0]!, T), 'warn', '93 % of 24 GB');
  assert.equal(vramLevel({ index: 0, uuid: 'a', name: 'x', memUsed: 97, memTotal: 100 }, T), 'alert', 'red from vramAlert on');
  assert.equal(vramLevel({ index: 0, uuid: 'a', name: 'x', memUsed: 89, memTotal: 100 }, T), 'normal');
  assert.equal(vramLevel({ index: 0, uuid: 'a', name: 'x' }, T), 'normal');
  assert.equal(gpuTempLevel({ index: 0, uuid: 'a', name: 'x', temp: 90 }, T), 'alert', 'red from tempAlert on');
  assert.equal(gib(22874), '22.3G');
  assert.equal(gib(512), '512M');
});

test('urgent only past the red temperature; idle when the GPUs rest', () => {
  const calm: GpuSnapshot = { available: true, gpus: [{ index: 0, uuid: 'a', name: 'x', temp: 40, util: 0, processes: [] }], history: {}, at: 0 };
  assert.equal(anyAlert(calm, T), false);
  assert.equal(anyBusy(calm, T), false);
  assert.equal(anyBusy({ ...calm, gpus: [{ ...calm.gpus[0]!, processes: [{ pid: 1, name: 'ollama', mib: 9000 }] }] }, T), true, 'a model loaded is worth seeing');
  const hot = { ...calm, gpus: [{ ...calm.gpus[0]!, temp: 93 }] };
  assert.equal(anyAlert(hot, T), true);
  const st = (s: GpuSnapshot, gpus: string[] = []) => ({ options: { ...T, gpus, maxProcesses: 4, historyMs: 1_800_000 }, data: undefined, sources: { [DEVICES_SOURCE]: s }, now: 0, working: true, workday: DEFAULT_WORKDAY });
  assert.equal(cards.urgent!(st(hot)), true);
  assert.equal(cards.urgent!(st(hot, ['1'])), false, 'only the GPUs it shows count');
  assert.equal(cards.urgent!(st(calm)), false);
  for (const w of plugin.widgets!) {
    assert.equal('takeOver' in (w.options as { props: object }).props, false, `${w.id}: takeOver is the instance switch`);
    assert.notEqual(w.takeOver, false, `${w.id}: keeps the tile by default`);
  }
  assert.equal(cards.idle!(st(calm)), true);
  assert.equal(vram.idle!(st(demoSnapshot(0))), false);
  assert.equal(cards.urgent!(st({ available: false, reason: 'x', gpus: [], history: {}, at: 0 })), false);
});

test('empty: no GPU found, or none through the filter; never while loading', () => {
  const calm: GpuSnapshot = { available: true, gpus: [{ index: 0, uuid: 'a', name: 'x', temp: 40, util: 0, processes: [] }], history: {}, at: 0 };
  const st = (s: unknown, gpus: string[] = []) => ({ options: { ...T, gpus, maxProcesses: 4, historyMs: 1_800_000 }, data: undefined, sources: s === undefined ? {} : { [DEVICES_SOURCE]: s }, now: 0, working: true, workday: DEFAULT_WORKDAY });
  for (const w of [cards, vram, historyWidget]) {
    assert.equal(w.empty!(st(undefined)), false, `${w.id}: loading is not empty`);
    assert.equal(w.empty!(st(calm)), false, `${w.id}: an idle GPU is worth seeing`);
    assert.equal(w.empty!(st(demoSnapshot(0))), false, `${w.id}: real data`);
    assert.equal(w.empty!(st({ available: false, reason: 'no nvidia-smi', gpus: [], history: {}, at: 0 })), true, `${w.id}: no GPU found`);
    assert.equal(w.empty!(st({ available: true, gpus: [], history: {}, at: 0 })), true, `${w.id}: the devices source returns an empty list`);
    assert.equal(w.empty!(st(calm, ['1'])), true, `${w.id}: the filter matches nothing`);
    assert.equal(w.empty!(st({})), true, `${w.id}: an unreadable snapshot`);
  }
});

test('history ring buffer: spaced samples, trimmed window, vanished GPUs dropped', () => {
  const h: Record<string, HistoryPoint[]> = {};
  const g = [{ index: 0, uuid: 'a', name: 'x', temp: 50, util: 10 }];
  pushHistory(h, g, 0, 60_000);
  pushHistory(h, g, 2_000, 60_000);
  assert.equal(h.a!.length, 1, 'closer than 4 s is skipped');
  for (let t = 5_000; t <= 120_000; t += 5_000) pushHistory(h, g, t, 60_000);
  assert.equal(h.a![0]![0], 60_000);
  assert.deepEqual(h.a!.at(-1), [120_000, 50, 10]);
  pushHistory(h, [], 300_000, 60_000);
  assert.equal(h.a, undefined);
});

test('gpus filter: by index, uuid or model; ! leaves out', () => {
  const s = demoSnapshot(0);
  const names = (f: string[] | string) => filterGpus(s, f).gpus.map((g) => g.index);
  assert.equal(filterGpus(s, []), s, 'empty filter: the same snapshot');
  assert.deepEqual(names(['1']), [1]);
  assert.deepEqual(names(['*3090*']), [0]);
  assert.deepEqual(names(['RTX A6000']), [1], 'short model name');
  assert.deepEqual(names(['!*A6000*']), [0]);
  assert.deepEqual(names('GPU-3a9e*'), [0], 'uuid');
  assert.deepEqual(names(['7']), []);
  assert.equal(filterGpus(undefined, ['0']), undefined);
});

test('source: Kiosko owns the cadence; every read carries the history', async () => {
  const csv = '0, GPU-x, NVIDIA GeForce RTX 4090, 60, N/A, 50, 1000, 24564, 200, 450, 40, 2000, 10000, 0x1\n';
  let runs = 0;
  const saved = { ...deps };
  Object.assign(deps, { run: async (argv: string[]) => (runs++, argv.some((a) => a.includes('compute-apps')) ? '' : csv), sysRoot: '/nonexistent' });
  try {
    const o = { backend: 'nvidia' as const, ssh: '', url: '', token: '', label: '', processes: true, historyMs: 1_800_000 };
    await readDevices(o, undefined, 1_000_000);
    assert.equal(runs, 2, 'the GPUs and their processes');
    await readDevices(o, undefined, 1_002_000);
    assert.equal(runs, 4, 'no cache of its own: Kiosko decides when to read');
    const c = await readDevices(o, undefined, 1_005_000);
    assert.equal(c.history['GPU-x']!.length, 2, 'samples closer than 4 s are merged');
    const props = (devices.options as { props: Record<string, unknown> }).props;
    assert.equal('intervalMs' in props, false);
    assert.equal(devices.intervalMs, 5_000);
    assert.equal(devices.minIntervalMs, 1_000);
  } finally {
    Object.assign(deps, saved);
  }
});

test('plugin shape: one source, three widgets, all with demo; secrets masked', () => {
  assert.equal(plugin.id, 'gpu');
  assert.deepEqual(plugin.widgets!.map((w) => w.id), ['cards', 'vram', 'history']);
  assert.deepEqual(plugin.sources!.map((s) => s.id), ['devices']);
  for (const w of plugin.widgets!) assert.ok(w.demo, w.id);
  const props = (plugin.sources![0]!.options as { props: Record<string, { secret?: boolean }> }).props;
  assert.equal(props.token!.secret, true);
  assert.equal(props.url!.secret, true);
  for (const w of plugin.widgets!) assert.equal(typeof localize(w.name, 'es'), 'string');
});

/* ---------- Every widget paints, on every panel size, with data and without ---------- */

const SIZES: [number, number][] = [
  [1920, 462],
  [960, 230],
  [480, 480],
  [320, 240],
  [150, 120],
];

test('render smoke: demo, unavailable and missing source, on strip and small panels', () => {
  const theme = THEMES[0]!;
  const now = 1_762_700_000_000;
  const snaps: Record<string, unknown>[] = [
    { [DEVICES_SOURCE]: demoSnapshot(now) },
    { [DEVICES_SOURCE]: { available: false, reason: 'no GPU found', gpus: [], history: {}, at: now } },
    {},
    { [DEVICES_SOURCE]: { ...demoSnapshot(now), history: {}, label: undefined } },
    { [DEVICES_SOURCE]: { ...demoSnapshot(now), gpus: [] } },
  ];
  for (const w of [cards, vram, historyWidget]) {
    for (const [W, H] of SIZES) {
      for (const sources of snaps) {
        const canvas = createCanvas(W, H);
        const g = canvas.getContext('2d');
        const ctx = {
          ...createBaseContext({ now, locale: 'es' }),
          options: { ...T, gpus: [], maxProcesses: 4, historyMs: 1_800_000 },
          data: undefined,
          sources,
          working: true,
          box: { x: 10, y: 10, w: W - 20, h: H - 20 },
          theme,
          fonts: theme.fonts,
          kit,
          canvas: { createCanvas, loadImage },
          preview: false,
        } as unknown as RenderContext<never, never>;
        w.render(g, ctx);
      }
    }
  }
});

/** Paints `w` in a bare box and says which rows and columns of it carry ink. */
function inkOf(w: typeof cards | typeof vram, W: number, H: number): { bottom: number; right: number } {
  const theme = THEMES[0]!;
  const now = 1_762_700_000_000;
  const canvas = createCanvas(W, H);
  const g = canvas.getContext('2d');
  w.render(g, {
    ...createBaseContext({ now, locale: 'en' }),
    options: { ...T, gpus: [], maxProcesses: 4 }, data: undefined, sources: { [DEVICES_SOURCE]: demoSnapshot(now) }, working: true,
    box: { x: 0, y: 0, w: W, h: H }, theme, fonts: theme.fonts, kit, canvas: { createCanvas, loadImage }, preview: false,
  } as unknown as RenderContext<never, never>);
  const px = g.getImageData(0, 0, W, H).data;
  let bottom = 0;
  let right = 0;
  for (let i = 3; i < px.length; i += 4) {
    if (!px[i]) continue;
    bottom = Math.max(bottom, Math.floor(i / 4 / W));
    right = Math.max(right, (i >> 2) % W);
  }
  return { bottom, right };
}

test('cards and bars use the height of any shape; at the minimum each GPU keeps its figures', () => {
  for (const [W, H] of [[612, 400], [1880, 390], [950, 490], [440, 410]] as const) {
    for (const w of [cards, vram]) assert.ok(inkOf(w, W, H).bottom > H * 0.8, `${w.id} ${W}x${H}`);
  }
  // Two GPUs in the box the smallest tile leaves: a line each, figures at the right edge.
  for (const w of [cards, vram]) {
    const { bottom, right } = inkOf(w, 180, 42);
    assert.ok(right >= 175 && bottom > 28 && bottom < 41, `${w.id}: ${right} ${bottom}`);
  }
});
