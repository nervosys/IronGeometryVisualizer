//! Arc-length profiles on indexed line meshes.

use crate::probe::sample_scalar;
use crate::scene::{MeshData, ScalarLocation};
use glam::DVec3;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub struct BoundarySample {
    pub distance: f64,
    pub point: [f64; 3],
    pub value: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BoundaryPlot {
    pub path_count: usize,
    pub closed: bool,
    pub length: f64,
    pub units: Option<String>,
    pub samples: Vec<BoundarySample>,
}

struct Edge {
    ends: [u32; 2],
    length: f64,
}

struct PathPoint {
    vertex: u32,
    distance: f64,
}

fn position(p: &[f32; 3]) -> DVec3 {
    DVec3::from(p.map(f64::from))
}

fn trace(
    edges: &[Edge],
    adjacent: &HashMap<u32, Vec<usize>>,
    used: &mut [bool],
    start: u32,
    first: usize,
) -> Vec<PathPoint> {
    let (mut vertex, mut edge, mut distance) = (start, first, 0.0);
    let mut points = vec![PathPoint { vertex, distance }];
    loop {
        used[edge] = true;
        let [a, b] = edges[edge].ends;
        vertex = if vertex == a { b } else { a };
        distance += edges[edge].length;
        points.push(PathPoint { vertex, distance });
        let [a, b] = adjacent[&vertex].as_slice() else { break };
        let next = if *a == edge { *b } else { *a };
        if used[next] {
            break;
        }
        edge = next;
    }
    points
}

fn connected_paths(mesh: &MeshData) -> Vec<Vec<PathPoint>> {
    let mut edges = Vec::new();
    let mut adjacent: HashMap<u32, Vec<usize>> = HashMap::new();
    for pair in mesh.lines.as_chunks::<2>().0 {
        let ends = [pair[0], pair[1]];
        let (Some(a), Some(b)) = (mesh.positions.get(ends[0] as usize), mesh.positions.get(ends[1] as usize)) else {
            continue;
        };
        let length = position(a).distance(position(b));
        if ends[0] != ends[1] && length.is_finite() {
            for end in ends {
                adjacent.entry(end).or_default().push(edges.len());
            }
            edges.push(Edge { ends, length });
        }
    }

    let mut paths = Vec::new();
    let mut used = vec![false; edges.len()];
    // Start at an endpoint or junction before visiting cycles made only of degree-two vertices.
    for (i, edge) in edges.iter().enumerate() {
        if !used[i]
            && let Some(start) = edge.ends.into_iter().find(|v| adjacent[v].len() != 2)
        {
            paths.push(trace(&edges, &adjacent, &mut used, start, i));
        }
    }
    for (i, edge) in edges.iter().enumerate() {
        if !used[i] {
            paths.push(trace(&edges, &adjacent, &mut used, edge.ends[0], i));
        }
    }
    paths.retain(|path| path.last().is_some_and(|p| p.distance > 0.0));
    paths
}

/// Sample one path at equal arc-length intervals. Path indices are zero-based and follow segment order,
/// with paths ending at endpoints or junctions before the remaining cycles.
pub fn boundary_plot(mesh: &MeshData, path: usize, samples: usize, field: &str) -> Result<BoundaryPlot, String> {
    if samples < 2 {
        return Err("samples must be at least 2".into());
    }
    let n_points = mesh.positions.len();
    let array = mesh
        .scalars
        .iter()
        .find(|a| a.name == field && a.location == ScalarLocation::Point)
        .ok_or_else(|| format!("mesh '{}' has no point array '{field}'", mesh.name))?;
    if n_points.checked_mul(array.components.max(1) as usize) != Some(array.values.len()) {
        return Err(format!("point array '{field}' does not match mesh '{}'", mesh.name));
    }
    let paths = connected_paths(mesh);
    let points =
        paths.get(path).ok_or_else(|| format!("boundary path {path} does not exist ({} paths)", paths.len()))?;
    let first = &points[0];
    let last = &points[points.len() - 1];
    let length = last.distance;
    let origin = DVec3::from(mesh.origin);
    let mut upper = 1;
    let mut plot = Vec::with_capacity(samples);
    for i in 0..samples {
        let distance = length * (i as f64 / (samples - 1) as f64);
        let (ids, fraction) = if i == 0 {
            ([first.vertex; 2], 0.0)
        } else if i == samples - 1 {
            ([last.vertex; 2], 0.0)
        } else {
            while upper < points.len() - 1 && points[upper].distance <= distance {
                upper += 1;
            }
            let (a, b) = (&points[upper - 1], &points[upper]);
            ([a.vertex, b.vertex], (distance - a.distance) / (b.distance - a.distance))
        };
        let [a, b] = ids.map(|v| position(&mesh.positions[v as usize]));
        let point = (a.lerp(b, fraction) + origin).to_array();
        // An exact vertex sample uses its own value, even if a neighbouring vertex has missing data.
        let weights = [1.0 - fraction, fraction];
        let (corners, active_weights) = if fraction == 0.0 {
            (&ids[..1], &weights[..1])
        } else if fraction == 1.0 {
            (&ids[1..], &weights[1..])
        } else {
            (&ids[..], &weights[..])
        };
        let value = sample_scalar(array, corners, active_weights, n_points, None).filter(|value| value.is_finite());
        plot.push(BoundarySample { distance, point, value });
    }
    Ok(BoundaryPlot {
        path_count: paths.len(),
        closed: first.vertex == last.vertex,
        length,
        units: array.units.clone(),
        samples: plot,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ScalarArray;

    #[test]
    fn reversed_segments_are_sampled_at_equal_arc_lengths() {
        let mesh = MeshData {
            origin: [10.0, 20.0, 30.0],
            positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
            lines: vec![1, 2, 1, 0],
            scalars: vec![ScalarArray {
                name: "p".into(),
                location: ScalarLocation::Point,
                components: 1,
                values: vec![0.0, 20.0, 30.0],
                units: Some("Pa".into()),
            }],
            ..Default::default()
        };
        let plot = boundary_plot(&mesh, 0, 4, "p").unwrap();
        assert_eq!(plot.path_count, 1);
        assert!(!plot.closed);
        assert_eq!(plot.length, 3.0);
        assert_eq!(plot.units.as_deref(), Some("Pa"));
        assert_eq!(plot.samples[2], BoundarySample { distance: 2.0, point: [11.0, 20.0, 30.0], value: Some(10.0) });
        assert_eq!(plot.samples[3].value, Some(0.0));
    }

    #[test]
    fn junctions_split_paths_and_disconnected_cycles_close() {
        let mesh = MeshData {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [4.0, 1.0, 0.0],
                [3.0, 1.0, 0.0],
            ],
            lines: vec![4, 5, 6, 5, 7, 6, 4, 7, 1, 0, 0, 2, 0, 3, 99, 0],
            scalars: vec![ScalarArray {
                name: "p".into(),
                location: ScalarLocation::Point,
                components: 1,
                values: vec![0.0, 1.0, 2.0, 3.0, 4.0, f32::NAN, 6.0, 7.0],
                units: None,
            }],
            ..Default::default()
        };
        let arm = boundary_plot(&mesh, 0, 2, "p").unwrap();
        assert!(!arm.closed);
        assert_eq!(arm.length, 1.0);
        let cycle = boundary_plot(&mesh, 3, 9, "p").unwrap();
        assert_eq!(cycle.path_count, 4);
        assert!(cycle.closed);
        assert_eq!(cycle.length, 4.0);
        assert_eq!(cycle.samples[0].point, cycle.samples[8].point);
        assert_eq!(cycle.samples[8].value, Some(4.0));
        assert_eq!(cycle.samples[1].value, None);
        assert_eq!(cycle.samples[4].value, Some(6.0));
        assert!(boundary_plot(&mesh, 4, 2, "p").unwrap_err().contains("4 paths"));
    }
}
