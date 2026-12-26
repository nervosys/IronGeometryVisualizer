/** Typed access to the Rust engine, and the pure functions the screens use. No React here, so Node can test it. */

export type Vec3 = [number, number, number];

export interface Stats {
  name: string;
  triangles: number;
  vertices: number;
  points: number;
  splats: number;
  line_segments: number;
  meshes: number;
  materials: number;
  textures: number;
  bounds: { min: Vec3; max: Vec3 } | null;
  units: string | null;
  load_ms?: number;
  image_volumes?: number;
  animations?: { index: number; name: string; duration: number }[];
}

export type Pick = { hit: false } | { hit: true; name: string; position: Vec3; normal: Vec3; distance: number };

export interface Status {
  fps?: number;
  scale?: number;
  gpu?: string;
  backend?: string;
  error?: string | null;
}

export interface Bench {
  frames: number;
  width: number;
  height: number;
  median_ms: number;
  p95_ms: number;
}

export type ViewName = 'front' | 'back' | 'left' | 'right' | 'top' | 'bottom' | 'isometric';

/** The engine's own names (`igv --describe`). */
export interface Options {
  edges?: boolean;
  grid?: boolean;
  axes_grid?: boolean;
  ambient_occlusion?: boolean;
  shadows?: boolean;
  volume?: boolean;
  scalar_bar?: boolean;
  scalar_coloring?: string | null;
  up?: string;
}

export class EngineError extends Error {
  readonly code: string;
  constructor(code: string, message: string) {
    super(message);
    this.name = 'EngineError';
    this.code = code;
  }
}

/** Unwraps `{"ok": …}` and throws `{"error": …}`. */
export function unwrap<T>(answer: string | null | undefined): T {
  if (!answer) throw new EngineError('closed', 'The viewer is closed.');
  const parsed = JSON.parse(answer) as { ok?: T; error?: { code: string; message: string } };
  if (parsed.error) throw new EngineError(parsed.error.code, parsed.error.message);
  return parsed.ok as T;
}

/** The native view, as far as the engine needs it. */
export interface Port {
  open(path: string): Promise<string | null>;
  call(request: string): Promise<string | null>;
  status(): Promise<string | null>;
}

export class Engine {
  private readonly port: Port;
  constructor(port: Port) {
    this.port = port;
  }

  private async run<T>(name: string, params: object = {}): Promise<T> {
    return unwrap<T>(await this.port.call(JSON.stringify({ name, params })));
  }

  async open(uri: string): Promise<Stats> {
    const stats = unwrap<Stats>(await this.port.open(pathOf(uri)));
    // A volume has no surface worth seeing, so draw its inside.
    await this.setOptions({ volume: (stats.image_volumes ?? 0) > 0 });
    return stats;
  }

  async status(): Promise<Status> {
    return JSON.parse((await this.port.status()) ?? '{}') as Status;
  }

  setOptions = (options: Options) => this.run<unknown>('set_options', { options });
  view = (view: ViewName) => this.run<unknown>('camera_view', { view });
  resetCamera = () => this.run<unknown>('reset_camera');
  pick = (u: number, v: number) => this.run<Pick>('pick', { u, v });
  cycleColoring = () => this.run<{ text?: string }>('cycle_coloring', { target: 'array' });
  play = (playing: boolean) => this.run<unknown>('set_animation', { playing });
  screenshot = (uri: string) => this.run<{ path: string }>('screenshot', { path: pathOf(uri) });
  bench = (frames = 120) => this.run<Bench>('bench', { frames });
}

/** The file path in a `file://` URI. */
export function pathOf(uri: string): string {
  return uri.startsWith('file://') ? decodeURIComponent(uri.slice('file://'.length)) : uri;
}

export function distance(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

/** 1234567 → "1.23 M". */
export function count(n: number): string {
  for (const [size, unit] of [[1e9, 'B'], [1e6, 'M'], [1e3, 'k']] as const) {
    if (n >= size) return `${Number((n / size).toPrecision(3))} ${unit}`;
  }
  return String(n);
}

export function length(value: number, units: string | null | undefined): string {
  return `${Number(value.toPrecision(4))}${units ? ` ${units}` : ''}`;
}

/** What a scene is made of, in one line. */
export function summary(s: Stats): string {
  const parts = ([[s.triangles, 'triangles'], [s.points, 'points'], [s.splats, 'splats'], [s.line_segments, 'lines']] as const)
    .filter(([n]) => n > 0)
    .map(([n, what]) => `${count(n)} ${what}`);
  if (s.load_ms !== undefined) parts.push(`loaded in ${seconds(s.load_ms)}`);
  return parts.join(' · ');
}

function seconds(ms: number): string {
  return ms < 1000 ? `${Math.max(1, Math.round(ms))} ms` : `${(ms / 1000).toFixed(1)} s`;
}
