use igv_scene::{Aabb, Geometry, MeshData, ScalarArray, ScalarLocation, Scene, VolumeMesh};
use iron_formats::vtk::{VtkArray, VtkGrid};
use std::collections::HashMap;

const VTK_LINE: u8 = 3;
const VTK_POLY_LINE: u8 = 4;

/// VTK's 3D cell types (linear, quadratic, Lagrange, Bezier and polyhedron), so the cells the volume cannot take are
/// counted, unlike 0D to 2D cells, which belong to the boundary surface.
fn is_3d(kind: u8) -> bool {
    matches!(kind, 10..=16 | 24..=27 | 29 | 31..=33 | 37 | 42 | 71..=74 | 78..=81)
}

/// The volume, connected lines, and how many 3D cells were left out of the volume (unsupported types).
pub(crate) fn geometry(grid: VtkGrid<'_>, name: String) -> (Option<VolumeMesh>, Option<LineMesh>, usize) {
    let mut volume = VolumeMesh { name: name.clone(), ..Default::default() };
    let mut source_cells = Vec::new();
    let mut line_indices = Vec::new();
    let mut only_lines = true;
    let mut skipped = 0;
    for (index, (kind, points)) in grid.cells().enumerate() {
        match (kind, points.len()) {
            (VTK_LINE, 2) | (VTK_POLY_LINE, 2..) => {
                for pair in points.windows(2).filter(|pair| pair[0] != pair[1]) {
                    line_indices.extend_from_slice(pair);
                }
                continue;
            }
            (VTK_LINE | VTK_POLY_LINE, _) => continue,
            _ => only_lines = false,
        }
        let count = match (kind, points.len()) {
            (11, 8) => volume.add_cell(12, &[0, 1, 3, 2, 4, 5, 7, 6].map(|i| points[i])),
            // Higher-order cells keep their corner nodes, which VTK lists first.
            (24, 10) => volume.add_cell(10, &points[..4]),
            (25, 20) | (29, 27) | (33, 24) => volume.add_cell(12, &points[..8]),
            (26, 15) | (31, 12) | (32, 18) => volume.add_cell(13, &points[..6]),
            (27, 13) | (37, 19) => volume.add_cell(14, &points[..5]),
            _ => volume.add_cell(kind, points),
        };
        match count {
            Some(count) => source_cells.extend(std::iter::repeat_n(index, count)),
            None if is_3d(kind) => skipped += 1,
            None => {}
        }
    }
    let volume = finish_volume(&grid, volume, &source_cells);
    let lines = line_mesh(&grid, name, line_indices, only_lines);
    (volume, lines, skipped)
}

fn finish_volume(grid: &VtkGrid<'_>, mut volume: VolumeMesh, source_cells: &[usize]) -> Option<VolumeMesh> {
    if volume.is_empty() {
        return None;
    }
    (volume.origin, volume.positions) = centered_positions(grid.points().iter().copied());
    volume.scalars.extend(grid.point_data().iter().filter_map(|a| array(a, ScalarLocation::Point, None)));
    volume.scalars.extend(grid.cell_data().iter().filter_map(|a| array(a, ScalarLocation::Cell, Some(source_cells))));
    Some(volume)
}

pub(crate) struct LineMesh {
    mesh: MeshData,
    replaces_points: bool,
}

impl LineMesh {
    pub(crate) fn add_to(self, scene: &mut Scene) {
        let count = self.mesh.lines.len() / 2;
        if self.replaces_points
            && scene.points.len() == 1
            && let [instance] = scene.instances.as_mut_slice()
            && instance.geometry == Geometry::Points(0)
        {
            // The surface importer represents a line-only dataset as one fallback point set.
            instance.geometry = Geometry::Mesh(scene.meshes.len());
            scene.meshes.push(self.mesh.into());
            scene.points.clear();
        } else {
            scene.add_mesh(self.mesh, None);
        }
        scene.provenance.push(format!("IGV retained {count} VTK line segments from the source grid"));
    }
}

fn line_mesh(grid: &VtkGrid<'_>, name: String, mut lines: Vec<u32>, only_lines: bool) -> Option<LineMesh> {
    if lines.is_empty() {
        return None;
    }
    let mut source_points = Vec::new();
    let mut local_indices = HashMap::new();
    for id in &mut lines {
        let source = *id as usize;
        *id = *local_indices.entry(source).or_insert_with(|| {
            let local = source_points.len() as u32;
            source_points.push(source);
            local
        });
    }
    let (origin, positions) = centered_positions(source_points.iter().map(|&id| grid.points()[id]));
    let scalars =
        grid.point_data().iter().filter_map(|a| array(a, ScalarLocation::Point, Some(&source_points))).collect();
    let mesh = MeshData {
        name: if only_lines { name } else { format!("{name} lines") },
        origin,
        positions,
        lines,
        scalars,
        line_color: Some([0.0; 3]),
        ..Default::default()
    };
    Some(LineMesh { mesh, replaces_points: only_lines })
}

fn centered_positions(points: impl Iterator<Item = [f64; 3]> + Clone) -> ([f64; 3], Vec<[f32; 3]>) {
    let mut bounds = Aabb::EMPTY;
    for p in points.clone() {
        bounds.grow(p);
    }
    let origin = bounds.center().to_array();
    let positions = points.map(|p| std::array::from_fn(|a| (p[a] - origin[a]) as f32)).collect();
    (origin, positions)
}

fn array(a: &VtkArray, location: ScalarLocation, rows: Option<&[usize]>) -> Option<ScalarArray> {
    let components = u32::try_from(a.comps).ok()?;
    let values = match rows {
        Some(rows) => {
            rows.iter().flat_map(|&i| a.data[i * a.comps..(i + 1) * a.comps].iter().map(|&v| v as f32)).collect()
        }
        None => a.data.iter().map(|&v| v as f32).collect(),
    };
    Some(ScalarArray { name: a.name.clone(), location, components, values, units: None })
}
