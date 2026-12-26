/** A trefoil knot as an OBJ file, so there is something to look at before the first file is opened. */
export function knot(around = 400, sides = 32): string {
  const out: string[] = ['o Trefoil knot'];
  const at = (t: number) => [Math.sin(t) + 2 * Math.sin(2 * t), Math.cos(t) - 2 * Math.cos(2 * t), -Math.sin(3 * t)];
  const norm = (v: number[]) => {
    const l = Math.hypot(...v);
    return v.map((x) => x / l);
  };
  const cross = (a: number[], b: number[]) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const normals: string[] = [];
  for (let i = 0; i < around; i++) {
    const t = (i / around) * 2 * Math.PI;
    const [p, q] = [at(t), at(t + 1e-3)];
    const tangent = norm(q.map((x, k) => x - p[k]));
    const side = norm(cross(tangent, p));
    const up = cross(tangent, side);
    for (let j = 0; j < sides; j++) {
      const a = (j / sides) * 2 * Math.PI;
      const n = side.map((x, k) => x * Math.cos(a) + up[k] * Math.sin(a));
      out.push(`v ${p.map((x, k) => (x + 0.45 * n[k]).toFixed(5)).join(' ')}`);
      normals.push(`vn ${n.map((x) => x.toFixed(4)).join(' ')}`);
    }
  }
  out.push(...normals);
  const id = (i: number, j: number) => {
    const k = (i % around) * sides + (j % sides) + 1;
    return `${k}//${k}`;
  };
  for (let i = 0; i < around; i++) {
    for (let j = 0; j < sides; j++) {
      const [a, b, c, d] = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
      out.push(`f ${a} ${b} ${c}`, `f ${a} ${c} ${d}`);
    }
  }
  return `${out.join('\n')}\n`;
}
