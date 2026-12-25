/** Which of the files chosen together to open; the others are what it refers to. No React here, so Node can test it. */

/** Files a model points at: materials, buffers and pictures. */
const COMPANIONS = new Set([
  'mtl', 'bin', 'png', 'jpg', 'jpeg', 'webp', 'bmp', 'tga', 'gif', 'tif', 'tiff', 'hdr', 'exr', 'ktx', 'ktx2', 'dds',
]);

/** The name alone: a file provider may give anything, and it becomes a path in our cache. */
export function safeName(name: string): string {
  const last = name.split(/[/\\]/).at(-1)!.replaceAll('\0', '');
  return last === '' || last === '.' || last === '..' ? 'model' : last;
}

/** The index of the file to open: the first that is not a companion, or else the first. */
export function mainFile(names: string[]): number {
  const at = names.findIndex((n) => !COMPANIONS.has(n.slice(n.lastIndexOf('.') + 1).toLowerCase()));
  return Math.max(0, at);
}
