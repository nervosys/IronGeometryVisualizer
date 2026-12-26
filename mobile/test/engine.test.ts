import assert from 'node:assert/strict';
import { test } from 'node:test';
import { count, distance, Engine, EngineError, length, pathOf, summary, unwrap, type Port, type Stats } from '../src/engine.ts';
import { knot } from '../src/sample.ts';

const stats: Stats = {
  name: 'a', triangles: 1234567, vertices: 3, points: 0, splats: 0, line_segments: 0, meshes: 1, materials: 0,
  textures: 0, bounds: null, units: 'mm', load_ms: 1840,
};

function port(answers: Record<string, unknown>) {
  const calls: { name: string; params: unknown }[] = [];
  const p: Port = {
    open: async (path) => (calls.push({ name: 'open', params: path }), JSON.stringify({ ok: answers.open })),
    call: async (request) => {
      const r = JSON.parse(request) as { name: string; params: unknown };
      calls.push(r);
      return JSON.stringify({ ok: answers[r.name] ?? null });
    },
    status: async () => null,
  };
  return { calls, engine: new Engine(p) };
}

test('answers are unwrapped, and errors thrown with their code', () => {
  assert.equal(unwrap('{"ok":3}'), 3);
  assert.throws(() => unwrap('{"error":{"code":"io","message":"gone"}}'), (e) => e instanceof EngineError && e.code === 'io');
  assert.throws(() => unwrap(null), EngineError);
});

test('paths keep spaces and other characters', () => {
  assert.equal(pathOf('file:///data/my%20part%231.stl'), '/data/my part#1.stl');
  assert.equal(pathOf('/data/100%.stl'), '/data/100%.stl');
});

test('volumes are drawn as volumes, and the next surface is not', async () => {
  const v = port({ open: { ...stats, image_volumes: 1 } });
  await v.engine.open('file:///a.vti');
  assert.deepEqual(v.calls[1], { name: 'set_options', params: { options: { volume: true } } });
  const s = port({ open: stats });
  await s.engine.open('file:///a.stl');
  assert.deepEqual(s.calls[1], { name: 'set_options', params: { options: { volume: false } } });
});

test('a closed viewer has an empty status', async () => {
  assert.deepEqual(await port({}).engine.status(), {});
});

test('numbers read well', () => {
  assert.equal(count(999), '999');
  assert.equal(count(1500), '1.5 k');
  assert.equal(length(distance([0, 0, 0], [3, 4, 0]), 'mm'), '5 mm');
  assert.equal(length(0.123456, null), '0.1235');
  assert.equal(summary(stats), '1.23 M triangles · loaded in 1.8 s');
});

test('the sample is a closed mesh with valid indices', () => {
  const lines = knot(20, 6).trim().split('\n');
  const vertices = lines.filter((l) => l.startsWith('v ')).length;
  const edges = new Map<string, number>();
  for (const l of lines.filter((x) => x.startsWith('f '))) {
    const f = l.slice(2).split(' ').map((x) => Number(x.split('/')[0]));
    for (let i = 0; i < 3; i++) {
      assert.ok(f[i] >= 1 && f[i] <= vertices);
      const key = [f[i], f[(i + 1) % 3]].sort((a, b) => a - b).join();
      edges.set(key, (edges.get(key) ?? 0) + 1);
    }
  }
  assert.ok([...edges.values()].every((n) => n === 2));
  assert.ok(!lines.some((l) => l.includes('NaN')));
});
