import { requireNativeView } from 'expo';
import type { ComponentType, Ref } from 'react';
import type { NativeSyntheticEvent, ViewProps } from 'react-native';

/** Where a tap was, from 0 to 1 across and down the view. */
export interface Tap {
  u: number;
  v: number;
}

/** Every answer is JSON text; `src/engine.ts` reads it. */
export interface IgvViewHandle {
  open(path: string): Promise<string | null>;
  call(request: string): Promise<string | null>;
  status(): Promise<string | null>;
}

export interface IgvViewProps extends ViewProps {
  ref?: Ref<IgvViewHandle>;
  onTap?: (event: NativeSyntheticEvent<Tap>) => void;
}

export const IgvView: ComponentType<IgvViewProps> = requireNativeView('Igv');
