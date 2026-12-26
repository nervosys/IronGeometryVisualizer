import * as DocumentPicker from 'expo-document-picker';
import { Directory, File, Paths } from 'expo-file-system';
import * as Sharing from 'expo-sharing';
import { StatusBar } from 'expo-status-bar';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ActivityIndicator, StyleSheet, Text, View } from 'react-native';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
import { IgvView, type IgvViewHandle, type Tap } from './modules/igv';
import {
  distance, Engine, length, summary, type Options, type Port, type Stats, type Status, type Vec3, type ViewName,
} from './src/engine';
import { mainFile, safeName } from './src/files';
import { knot } from './src/sample';
import { Button, colors, Panel } from './src/ui';

type Sheet = 'view' | 'display' | 'info' | null;

const VIEWS: [ViewName, string][] = [
  ['front', 'Front'], ['back', 'Back'], ['left', 'Left'], ['right', 'Right'], ['top', 'Top'], ['bottom', 'Bottom'],
  ['isometric', 'Isometric'],
];
const SWITCHES: [keyof Options, string][] = [
  ['edges', 'Edges'], ['grid', 'Grid'], ['axes_grid', 'Dimensions'], ['ambient_occlusion', 'Contact shading'],
  ['shadows', 'Shadows'],
];

export default function App() {
  return (
    <SafeAreaProvider>
      <Viewer />
    </SafeAreaProvider>
  );
}

function Viewer() {
  const view = useRef<IgvViewHandle>(null);
  const engine = useMemo(() => {
    const need = () => view.current ?? Promise.reject(new Error('The viewer is not ready yet.'));
    const port: Port = {
      open: async (path) => (await need()).open(path),
      call: async (request) => (await need()).call(request),
      status: async () => (await need()).status(),
    };
    return new Engine(port);
  }, []);

  const [title, setTitle] = useState('');
  const [stats, setStats] = useState<Stats | null>(null);
  const [options, setOptions] = useState<Options>({});
  const [sheet, setSheet] = useState<Sheet>(null);
  const [message, setMessage] = useState<{ text: string; error?: boolean } | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [measuring, setMeasuring] = useState(false);
  const from = useRef<Vec3 | null>(null);

  /** Runs something the user asked for, and shows why if it fails. */
  const attempt = useCallback(async (work: () => Promise<void>, doing?: string) => {
    if (doing) setBusy(doing);
    try {
      await work();
    } catch (e) {
      setMessage({ text: e instanceof Error ? e.message : String(e), error: true });
    } finally {
      if (doing) setBusy(null);
    }
  }, []);

  const show = useCallback(async (uri: string, name: string) => {
    const s = await engine.open(uri);
    setStats(s);
    setTitle(name);
    setMessage(null);
    setMeasuring(false);
    const moves = (s.animations?.length ?? 0) > 0;
    setPlaying(moves);
    if (moves) await engine.play(true);
  }, [engine]);

  useEffect(() => {
    void attempt(async () => {
      const file = new File(Paths.cache, 'trefoil-knot.obj');
      if (!file.exists) file.write(knot());
      await show(file.uri, 'Trefoil knot (sample)');
    }, 'Starting');
  }, [attempt, show]);

  const open = () => attempt(async () => {
    const chosen = await DocumentPicker.getDocumentAsync({ copyToCacheDirectory: true, multiple: true });
    if (chosen.canceled) return;
    const names = chosen.assets.map((a) => safeName(a.name));
    const name = names[mainFile(names)];
    setBusy(`Opening ${name}`);
    // The picker copies each file under a name of its own; a model finds its materials and textures by theirs.
    const folder = new Directory(Paths.cache, 'opened');
    try {
      if (folder.exists) folder.delete();
      folder.create();
      for (const [i, asset] of chosen.assets.entries()) {
        await new File(asset.uri).move(new File(folder, names[i]), { overwrite: true });
      }
      await show(new File(folder, name).uri, name);
    } finally {
      setBusy(null);
      // The scene is in memory now.
      if (folder.exists) folder.delete();
    }
  });

  const flip = (key: keyof Options) => attempt(async () => {
    const next = { [key]: !options[key] };
    await engine.setOptions(next);
    setOptions((o) => ({ ...o, ...next }));
  });

  const share = () => attempt(async () => {
    const file = new File(Paths.cache, 'igv-picture.png');
    await engine.screenshot(file.uri);
    await Sharing.shareAsync(file.uri, { mimeType: 'image/png' });
  }, 'Drawing the picture');

  const measure = () => {
    from.current = null;
    setSheet(null);
    setMeasuring(!measuring);
    setMessage(measuring ? null : { text: 'Tap the first point.' });
  };

  const tapped = ({ u, v }: Tap) => {
    if (!measuring) {
      setSheet(null);
      setMessage(null);
      return;
    }
    void attempt(async () => {
      const hit = await engine.pick(u, v);
      if (!hit.hit) {
        setMessage({ text: 'Nothing there. Tap a point on the surface.' });
      } else if (!from.current) {
        from.current = hit.position;
        setMessage({ text: 'Tap the second point.' });
      } else {
        setMessage({ text: `Distance: ${length(distance(from.current, hit.position), stats?.units)}. Tap to measure again.` });
        from.current = null;
      }
    });
  };

  const toggleSheet = (s: Sheet) => setSheet(sheet === s ? null : s);

  return (
    <View style={styles.screen}>
      <StatusBar style="light" />
      <IgvView
        ref={view}
        style={StyleSheet.absoluteFill}
        onTap={(e) => tapped(e.nativeEvent)}
        accessibilityLabel={stats ? `3D view of ${title}` : '3D view'}
      />
      <SafeAreaView style={styles.overlay} pointerEvents="box-none">
        <View style={styles.top} pointerEvents="none">
          <Text style={styles.title} numberOfLines={1}>{title}</Text>
          {stats && <Text style={styles.dim}>{summary(stats)}</Text>}
        </View>

        <View style={styles.bottom} pointerEvents="box-none">
          {busy && (
            <View style={styles.message} accessibilityLiveRegion="polite">
              <ActivityIndicator color={colors.accent} />
              <Text style={styles.text}>{busy}…</Text>
            </View>
          )}
          {!busy && message && (
            <View style={styles.message} accessibilityLiveRegion="polite">
              <Text style={[styles.text, message.error && styles.error]}>{message.text}</Text>
            </View>
          )}
          {sheet === 'view' && (
            <Panel title="Look from">
              {VIEWS.map(([name, label]) => (
                <Button key={name} label={label} onPress={() => attempt(async () => void (await engine.view(name)))} />
              ))}
              <Button label="Reset" onPress={() => attempt(async () => void (await engine.resetCamera()))} />
            </Panel>
          )}
          {sheet === 'display' && (
            <Panel title="Show">
              {SWITCHES.map(([key, label]) => (
                <Button key={key} label={label} on={!!options[key]} onPress={() => flip(key)} />
              ))}
              <Button
                label="Colour by data"
                onPress={() => attempt(async () => {
                  const { text } = await engine.cycleColoring();
                  if (text) setMessage({ text });
                })}
              />
            </Panel>
          )}
          {sheet === 'info' && stats && <Info engine={engine} stats={stats} />}
          <View style={styles.bar}>
            <Button label="Open" primary onPress={open} disabled={!!busy} />
            <Button label="View" on={sheet === 'view'} onPress={() => toggleSheet('view')} />
            <Button label="Display" on={sheet === 'display'} onPress={() => toggleSheet('display')} />
            <Button label="Measure" on={measuring} onPress={measure} />
            {(stats?.animations?.length ?? 0) > 0 && (
              <Button
                label={playing ? 'Pause' : 'Play'}
                onPress={() => attempt(async () => {
                  await engine.play(!playing);
                  setPlaying(!playing);
                })}
              />
            )}
            <Button label="Share" onPress={share} disabled={!!busy} />
            <Button label="Info" on={sheet === 'info'} onPress={() => toggleSheet('info')} />
          </View>
        </View>
      </SafeAreaView>
    </View>
  );
}

function Info({ engine, stats }: { engine: Engine; stats: Stats }) {
  const [status, setStatus] = useState<Status>({});
  const [speed, setSpeed] = useState('');
  useEffect(() => {
    const read = () => void engine.status().then(setStatus, () => {});
    read();
    const timer = setInterval(read, 500);
    return () => clearInterval(timer);
  }, [engine]);

  const time = async () => {
    setSpeed('Measuring…');
    try {
      const b = await engine.bench();
      setSpeed(`${b.median_ms.toFixed(1)} ms per frame (slowest 5%: over ${b.p95_ms.toFixed(1)} ms) at ${b.width} × ${b.height}`);
    } catch (e) {
      setSpeed(e instanceof Error ? e.message : String(e));
    }
  };

  const size = stats.bounds?.max.map((x, i) => length(x - stats.bounds!.min[i], null)).join(' × ');
  const rows: [string, string | undefined | null][] = [
    ['Size', size && `${size}${stats.units ? ` ${stats.units}` : ''}`],
    ['Meshes', String(stats.meshes)],
    ['Materials', String(stats.materials)],
    ['GPU', status.gpu && `${status.gpu} (${status.backend})`],
    ['Problem', status.error],
    ['Frame time', speed],
  ];
  return (
    <Panel title="About this scene">
      <View style={styles.info}>
        {rows.filter(([, value]) => value).map(([name, value]) => (
          <Text key={name} style={styles.text}><Text style={styles.dim}>{name}  </Text>{value}</Text>
        ))}
      </View>
      <Button label="Measure frame time" onPress={() => void time()} />
    </Panel>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: colors.background },
  overlay: { flex: 1, justifyContent: 'space-between', padding: 12 },
  top: { gap: 2 },
  bottom: { gap: 10 },
  bar: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, padding: 8, borderRadius: 14, backgroundColor: colors.panel },
  message: {
    flexDirection: 'row', alignItems: 'center', gap: 10, alignSelf: 'flex-start', padding: 12, borderRadius: 10,
    backgroundColor: colors.panel,
  },
  info: { width: '100%', gap: 4 },
  title: { color: colors.text, fontSize: 17, fontWeight: '700' },
  text: { color: colors.text, fontSize: 15, flexShrink: 1 },
  dim: { color: colors.dim, fontSize: 13 },
  error: { color: colors.error },
});
