use super::*;
use igv_scene::{Plane, ScalarLocation, patch_report, probe_volume, slice_volume};
use std::fs;

struct CaseDir(std::path::PathBuf);

impl CaseDir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("igv-cfd-{name}-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, bytes: impl AsRef<[u8]>) -> std::path::PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for CaseDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn fluidx3d_velocity_loads_as_a_spatial_field() {
    let case = CaseDir::new("fluidx3d");
    let mut bytes = b"# vtk DataFile Version 3.0\nFluidX3D u-000000012.vtk\nBINARY\nDATASET STRUCTURED_POINTS\n\
        DIMENSIONS 2 2 2\nORIGIN 10 20 30\nSPACING 1 1 1\nPOINT_DATA 8\n\
        SCALARS data float 3\nLOOKUP_TABLE default\n"
        .to_vec();
    for point in 0..8 {
        let u = ((point % 2) * 2) as f32;
        bytes.extend([u, 3.0, 0.0].into_iter().flat_map(f32::to_be_bytes));
    }
    let path = case.write("renamed.vtk", &bytes);
    let loader = ConverterLoader::new();
    let scene = loader.load(&path).unwrap();
    assert_eq!(scene.metadata["solver_step"], "12");
    assert_eq!(scene.meshes.len(), 6);
    let volume = &scene.volumes[0];
    assert_eq!(volume.tets.len(), 6);
    let at = [10.5, 20.5, 30.5];
    let probe = probe_volume(volume, at).unwrap();
    assert_eq!(probe.fields[0].name, "u");
    assert_eq!(probe.fields[0].values, [1.0, 3.0, 0.0]);
    let slice = slice_volume(volume, &Plane::new(at, [1.0, 0.0, 0.0]).unwrap());
    assert!(slice.triangle_count() > 0);
    let max = &scene.meshes[1];
    let report = patch_report("x-max", &[max], &["u".into()]).unwrap();
    assert_eq!(report.fields[0].flux, Some(2.0));

    bytes.pop();
    let path = case.write("truncated.vtk", &bytes);
    assert!(loader.load(&path).unwrap_err().to_string().contains("truncated FluidX3D"));
}

const HEX: &str = r#"<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">
<UnstructuredGrid><Piece NumberOfPoints="8" NumberOfCells="1">
  <PointData><DataArray Name="U" type="Float32" NumberOfComponents="3" format="ascii">
    1 0 0 1 0 0 1 0 0 1 0 0 1 0 0 1 0 0 1 0 0 1 0 0
  </DataArray></PointData>
  <CellData><DataArray Name="p" type="Float32" format="ascii">7</DataArray></CellData>
  <Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">
    0 0 0 1 0 0 1 1 0 0 1 0 0 0 1 1 0 1 1 1 1 0 1 1
  </DataArray></Points>
  <Cells>
    <DataArray Name="connectivity" type="Int32" format="ascii">0 1 2 3 4 5 6 7</DataArray>
    <DataArray Name="offsets" type="Int32" format="ascii">8</DataArray>
    <DataArray Name="types" type="UInt8" format="ascii">12</DataArray>
  </Cells>
</Piece></UnstructuredGrid>
</VTKFile>"#;

#[test]
fn multiblock_keeps_patch_names_and_volume_fields() {
    let case = CaseDir::new("multiblock");
    case.write("inside.vtu", HEX);
    case.write(
        "wall.vtk",
        "# vtk DataFile Version 3.0\npatch\nASCII\nDATASET POLYDATA\n\
        POINTS 3 float\n0 0 0 1 0 0 0 1 0\nPOLYGONS 1 4\n3 0 1 2\n",
    );
    case.write(
        "boundary.vtm",
        r#"<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>
          <DataSet index="0" name="inlet" file="wall.vtk"/>
        </vtkMultiBlockDataSet></VTKFile>"#,
    );
    let manifest = case.write(
        "results.vtm",
        r#"<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>
          <DataSet index="0" name="internalMesh" file="inside.vtu"/>
          <DataSet index="1" name="boundary" file="boundary.vtm"/>
        </vtkMultiBlockDataSet></VTKFile>"#,
    );
    let scene = ConverterLoader::new().load(&manifest).unwrap();
    assert_eq!(scene.meshes.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["internalMesh", "inlet"]);
    let volume = &scene.volumes[0];
    assert_eq!(volume.name, "internalMesh");
    assert_eq!(volume.tets.len(), 6);
    assert_eq!(volume.scalars[1].location, ScalarLocation::Cell);
    assert_eq!(volume.scalars[1].values, [7.0; 6]);
    assert_eq!(volume.scalars[0].components, 3);
    assert_eq!(volume.scalars[0].values.len(), 24);

    case.write(
        "boundary.vtm",
        r#"<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>
          <DataSet index="0" file="results.vtm"/>
        </vtkMultiBlockDataSet></VTKFile>"#,
    );
    assert!(ConverterLoader::new().load(&manifest).unwrap_err().to_string().contains("cyclic multiblock"));
}

#[test]
fn planar_vtk_patch_keeps_lines_and_their_point_fields() {
    let case = CaseDir::new("line-patch");
    case.write("internal.vtu", HEX);
    case.write(
        "patch.vtu",
        r#"<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">
<UnstructuredGrid><Piece NumberOfPoints="4" NumberOfCells="2">
  <PointData><DataArray Name="Pressure" type="Float32" format="ascii">10 20 30 40</DataArray></PointData>
  <Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">
    10 20 30 11 20 30 12 21 30 100 100 0
  </DataArray></Points>
  <Cells>
    <DataArray Name="connectivity" type="Int32" format="ascii">2 0 0 1 2</DataArray>
    <DataArray Name="offsets" type="Int32" format="ascii">2 5</DataArray>
    <DataArray Name="types" type="UInt8" format="ascii">3 4</DataArray>
  </Cells>
</Piece></UnstructuredGrid></VTKFile>"#,
    );
    let manifest = case.write(
        "flow.vtm",
        r#"<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>
          <DataSet index="0" name="internal" file="internal.vtu"/>
          <DataSet index="1" name="airfoil" file="patch.vtu"/>
        </vtkMultiBlockDataSet></VTKFile>"#,
    );
    let scene = ConverterLoader::new().load(&manifest).unwrap();
    assert_eq!(scene.volumes.len(), 1);
    assert!(scene.points.is_empty());
    assert_eq!(scene.meshes.len(), 2);
    let patch = &scene.meshes[1];
    assert_eq!(patch.name, "airfoil");
    assert_eq!(patch.origin, [11.0, 20.5, 30.0]);
    assert_eq!(patch.positions.len(), 3);
    assert!(patch.indices.is_empty());
    assert_eq!(patch.lines, [0, 1, 1, 2, 2, 0]);
    assert_eq!(patch.scalars[0].name, "Pressure");
    assert_eq!(patch.scalars[0].values, [30.0, 10.0, 20.0]);
    assert_eq!(scene.stats()["line_segments"], 3);
}

#[test]
fn vtk_polydata_keeps_lines_alongside_faces() {
    let case = CaseDir::new("mixed-vtk");
    let legacy = "# vtk DataFile Version 3.0\nface and polyline\nASCII\nDATASET POLYDATA\n\
        POINTS 3 float\n0 0 0 1 0 0 0 1 0\nLINES 1 4\n3 2 1 0\nPOLYGONS 1 4\n3 0 1 2\n";
    let xml = r#"<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">
<PolyData><Piece NumberOfPoints="3" NumberOfVerts="0" NumberOfLines="1" NumberOfStrips="0" NumberOfPolys="1">
  <Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">0 0 0 1 0 0 0 1 0</DataArray></Points>
  <Lines>
    <DataArray Name="connectivity" type="Int32" format="ascii">2 1 0</DataArray>
    <DataArray Name="offsets" type="Int32" format="ascii">3</DataArray>
  </Lines>
  <Polys>
    <DataArray Name="connectivity" type="Int32" format="ascii">0 1 2</DataArray>
    <DataArray Name="offsets" type="Int32" format="ascii">3</DataArray>
  </Polys>
</Piece></PolyData></VTKFile>"#;

    let loader = ConverterLoader::new();
    for (file, data) in [("mixed.vtk", legacy), ("mixed.vtp", xml)] {
        case.write(file, data);
        let manifest = case.write(
            "walls.vtm",
            format!(
                r#"<VTKFile type="vtkMultiBlockDataSet"><vtkMultiBlockDataSet>
              <DataSet index="0" name="wall" file="{file}"/>
            </vtkMultiBlockDataSet></VTKFile>"#
            ),
        );
        let scene = loader.load(&manifest).unwrap();
        assert_eq!(scene.meshes.len(), 2, "{file}");
        assert_eq!(scene.meshes[0].name, "wall");
        assert_eq!(scene.meshes[0].triangle_count(), 1);
        assert_eq!(scene.meshes[1].name, "wall lines");
        assert_eq!(scene.meshes[1].lines, [0, 1, 1, 2]);
        assert!(scene.points.is_empty());
    }
}
