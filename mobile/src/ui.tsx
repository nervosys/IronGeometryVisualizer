import type { ReactNode } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';

export const colors = {
  background: '#33373d',
  panel: '#17191cee',
  line: '#ffffff1f',
  text: '#f2f4f6',
  dim: '#a9b0b8',
  accent: '#ffb454',
  onAccent: '#1b1300',
  error: '#ff8f85',
};

/** A button of at least 48 points each way. `on` marks a switch, and says so to a screen reader. */
export function Button(props: { label: string; onPress: () => void; on?: boolean; disabled?: boolean; primary?: boolean }) {
  const { label, onPress, on, disabled, primary } = props;
  const lit = on || primary;
  return (
    <Pressable
      accessibilityRole={on === undefined ? 'button' : 'switch'}
      accessibilityState={on === undefined ? { disabled } : { disabled, checked: on }}
      disabled={disabled}
      onPress={onPress}
      style={({ pressed }) => [styles.button, lit && styles.lit, (pressed || disabled) && styles.faded]}
    >
      <Text style={[styles.label, lit && styles.litLabel]}>{label}</Text>
    </Pressable>
  );
}

export function Panel(props: { title: string; children: ReactNode }) {
  return (
    <View style={styles.panel}>
      <Text accessibilityRole="header" style={styles.title}>{props.title}</Text>
      <View style={styles.row}>{props.children}</View>
    </View>
  );
}

const styles = StyleSheet.create({
  button: {
    minHeight: 48, minWidth: 48, paddingHorizontal: 14, borderRadius: 10, alignItems: 'center', justifyContent: 'center',
    backgroundColor: colors.line,
  },
  lit: { backgroundColor: colors.accent },
  faded: { opacity: 0.55 },
  label: { color: colors.text, fontSize: 15, fontWeight: '600' },
  litLabel: { color: colors.onAccent },
  panel: { padding: 12, gap: 10, borderRadius: 14, backgroundColor: colors.panel },
  title: { color: colors.dim, fontSize: 13 },
  row: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
});
