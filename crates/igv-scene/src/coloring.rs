//! Scalar-colouring selection and cycling, following F3D (`04-INTERACTIONS.md` "Cycling Coloring",
//! `03-OPTIONS.md` scientific visualisation options). Pure logic: no GPU types, no I/O.
//!
//! The state lives in three [`RenderOptions`] fields: `scalar_coloring` (`None` = off, `""` = the default array,
//! otherwise an array name), `coloring_by_cells` (point data or cell data) and `scalar_component`.
//! The arrays of a field are listed in alphabetical order, as F3D does; field data is not supported.

use crate::options::RenderOptions;
use crate::scene::{ScalarLocation, Scene};

/// A colouring array available in a scene: name, components per tuple and the field it lives on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColorArray {
    pub name: String,
    pub components: u32,
    /// `true` for cell data, `false` for point data.
    pub cells: bool,
}

/// Which component of the array to colour with (F3D `--coloring-component`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorComponent {
    /// F3D -1: the vector magnitude (the value itself for a one-component array).
    Magnitude,
    /// A component index, 0-based.
    Index(u32),
    /// F3D -2: the values are colours (L, LA, RGB or RGBA for 1 to 4 components).
    Direct,
}

impl ColorComponent {
    /// Read the option value: `None` and -1 are the magnitude, -2 is direct, `n >= 0` is a component. Anything
    /// below -2 is not a mode F3D has; it counts as the magnitude.
    pub fn from_option(c: Option<i32>) -> Self {
        match c {
            Some(-2) => Self::Direct,
            Some(n) if n >= 0 => Self::Index(n as u32),
            _ => Self::Magnitude,
        }
    }

    /// The option value: `None` for the magnitude.
    pub fn to_option(self) -> Option<i32> {
        match self {
            Self::Magnitude => None,
            Self::Index(i) => Some(i as i32),
            Self::Direct => Some(-2),
        }
    }

    /// The component index, if one is selected.
    pub fn index(self) -> Option<u32> {
        match self {
            Self::Index(i) => Some(i),
            _ => None,
        }
    }

    /// Whether this choice means something for an array of `n` components. Direct needs 1 to 4 (L, LA, RGB, RGBA).
    pub fn is_valid(self, n: u32) -> bool {
        match self {
            Self::Magnitude => true,
            Self::Index(i) => i < n.max(1),
            Self::Direct => (1..=4).contains(&n),
        }
    }

    /// F3D's component cycle: magnitude, 0 .. n-1, direct, then back to the magnitude. A one-component array skips
    /// index 0 (it equals the magnitude); an array of more than four components skips direct.
    pub fn next(self, n: u32) -> Self {
        let n = n.max(1);
        let mut seq = vec![Self::Magnitude];
        if n > 1 {
            seq.extend((0..n).map(Self::Index));
        }
        if Self::Direct.is_valid(n) {
            seq.push(Self::Direct);
        }
        let at = match self {
            Self::Index(0) if n == 1 => Some(0),
            c => seq.iter().position(|&s| s == c),
        };
        seq[at.map_or(0, |i| (i + 1) % seq.len())]
    }

    /// A short label for messages: `Magnitude`, `Component 1`, `Direct Scalars`.
    pub fn label(self) -> String {
        match self {
            Self::Magnitude => "Magnitude".into(),
            Self::Index(i) => format!("Component {i}"),
            Self::Direct => "Direct Scalars".into(),
        }
    }
}

/// Which setting a cycle command or key changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColoringTarget {
    /// Point data or cell data (key C, `cycle_coloring field`).
    Field,
    /// The array within the field, ending in "no colouring" (key S, `cycle_coloring array`).
    Array,
    /// The component of the array (key Y, `cycle_coloring component`).
    Component,
}

impl ColoringTarget {
    /// Parse the F3D argument: `field`, `array` or `component`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "field" => Some(Self::Field),
            "array" => Some(Self::Array),
            "component" => Some(Self::Component),
            _ => None,
        }
    }
}

/// The three option fields that select what is coloured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColoringState {
    /// `None` = off, `Some("")` = the default array, otherwise a name.
    pub array: Option<String>,
    pub by_cells: bool,
    pub component: Option<i32>,
}

impl ColoringState {
    pub fn from_options(o: &RenderOptions) -> Self {
        Self { array: o.scalar_coloring.clone(), by_cells: o.coloring_by_cells, component: o.scalar_component }
    }

    pub fn apply_to(&self, o: &mut RenderOptions) {
        o.scalar_coloring = self.array.clone();
        o.coloring_by_cells = self.by_cells;
        o.scalar_component = self.component;
    }
}

/// Every colouring array of the scene, sorted by name (point arrays before cell arrays of the same name), one entry
/// per name and field. The component count is that of the first array seen.
pub fn collect_arrays(scene: &Scene) -> Vec<ColorArray> {
    collect_arrays_with(scene, false)
}

/// [`collect_arrays`], with the arrays of the volumes too when `volumes` is set (volume rendering colours them).
pub fn collect_arrays_with(scene: &Scene, volumes: bool) -> Vec<ColorArray> {
    let mut v: Vec<ColorArray> = Vec::new();
    let volume_arrays = scene.volumes.iter().filter(|_| volumes).flat_map(|m| m.scalars.iter());
    let image_volume_arrays = scene.image_volumes.iter().filter(|_| volumes).flat_map(|m| m.scalars.iter());
    let arrays = scene
        .meshes
        .iter()
        .flat_map(|m| m.scalars.iter())
        .chain(scene.points.iter().flat_map(|p| p.scalars.iter()))
        .chain(volume_arrays)
        .chain(image_volume_arrays);
    for s in arrays {
        let cells = s.location == ScalarLocation::Cell;
        if !v.iter().any(|a| a.name == s.name && a.cells == cells) {
            v.push(ColorArray { name: s.name.clone(), components: s.components, cells });
        }
    }
    v.sort_by(|a, b| a.name.cmp(&b.name).then(a.cells.cmp(&b.cells)));
    v
}

/// The arrays of one field, in alphabetical order.
pub fn arrays_at(all: &[ColorArray], cells: bool) -> Vec<&ColorArray> {
    all.iter().filter(|a| a.cells == cells).collect()
}

/// The array a state colours with. An empty name is the first array of the field; without `by_cells` and with no
/// point array it falls back to the first cell array (the behaviour igv has always had; F3D picks the first array
/// of the requested field). A name is looked up on the requested field first, then on the other one.
pub fn resolve<'a>(all: &'a [ColorArray], name: &str, by_cells: bool) -> Option<&'a ColorArray> {
    let first = |cells: bool| all.iter().find(|a| a.cells == cells);
    if name.is_empty() {
        return first(by_cells).or_else(|| if by_cells { None } else { first(true) });
    }
    all.iter().find(|a| a.name == name && a.cells == by_cells).or_else(|| all.iter().find(|a| a.name == name))
}

/// Keep the component when the array supports it, otherwise cycle until one is valid.
fn fix_component(component: Option<i32>, array: &ColorArray) -> Option<i32> {
    let mut c = ColorComponent::from_option(component);
    for _ in 0..16 {
        if c.is_valid(array.components) {
            break;
        }
        c = c.next(array.components);
    }
    if !c.is_valid(array.components) {
        c = ColorComponent::Magnitude;
    }
    c.to_option()
}

/// Apply one cycle step (F3D keys C, S, Y and `cycle_coloring`). The result names the array explicitly.
///
/// - `Field` flips point/cell. The array keeps its index within the field if there is one, else the first array is
///   used; a field without arrays turns colouring off. The component is then checked.
/// - `Array` goes to the next array of the field, from the last one to off and from off to the first. The
///   component is kept when valid, else cycled.
/// - `Component` cycles the component of the current array; it does nothing without one.
pub fn cycle(all: &[ColorArray], st: &ColoringState, target: ColoringTarget) -> ColoringState {
    let mut out = st.clone();
    let list = arrays_at(all, st.by_cells);
    let current = st.array.as_deref().and_then(|n| resolve(all, n, st.by_cells));
    let index = current.and_then(|c| list.iter().position(|a| a.name == c.name));
    match target {
        ColoringTarget::Field => {
            out.by_cells = !st.by_cells;
            if st.array.is_some() {
                let new_list = arrays_at(all, out.by_cells);
                match index.and_then(|i| new_list.get(i)).or(new_list.first()) {
                    Some(a) => {
                        out.array = Some(a.name.clone());
                        out.component = fix_component(st.component, a);
                    }
                    None => out.array = None,
                }
            }
        }
        ColoringTarget::Array => {
            let next = match (&st.array, index) {
                (None, _) => list.first().copied(),
                (Some(_), None) => list.first().copied(),
                (Some(_), Some(i)) => list.get(i + 1).copied(),
            };
            match next {
                Some(a) => {
                    out.array = Some(a.name.clone());
                    out.component = fix_component(st.component, a);
                }
                None => out.array = None,
            }
        }
        ColoringTarget::Component => {
            if let Some(a) = current.filter(|_| st.array.is_some()) {
                out.component = ColorComponent::from_option(st.component).next(a.components).to_option();
            }
        }
    }
    out
}

/// What `print_coloring_info` says about the state, in F3D's wording.
pub fn describe(all: &[ColorArray], st: &ColoringState) -> String {
    let Some(name) = st.array.as_deref() else {
        return "Not coloring".into();
    };
    match resolve(all, name, st.by_cells) {
        None => {
            let what = if name.is_empty() { "no array".to_string() } else { format!("array '{name}'") };
            format!(
                "Coloring requested, but {what} is available on the {}",
                if st.by_cells { "cells" } else { "points" }
            )
        }
        Some(a) => format!(
            "Coloring using {} array named {}, {}",
            if a.cells { "cell" } else { "point" },
            a.name,
            ColorComponent::from_option(st.component).label()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{MeshData, ScalarArray};

    fn arr(name: &str, components: u32, cells: bool) -> ColorArray {
        ColorArray { name: name.into(), components, cells }
    }

    fn sample() -> Vec<ColorArray> {
        // Sorted: point a(3), point b(1), cell c(1), cell d(4)
        vec![arr("a", 3, false), arr("b", 1, false), arr("c", 1, true), arr("d", 4, true)]
    }

    fn st(array: Option<&str>, by_cells: bool, component: Option<i32>) -> ColoringState {
        ColoringState { array: array.map(Into::into), by_cells, component }
    }

    #[test]
    fn component_option_round_trip() {
        assert_eq!(ColorComponent::from_option(None), ColorComponent::Magnitude);
        assert_eq!(ColorComponent::from_option(Some(-1)), ColorComponent::Magnitude);
        assert_eq!(ColorComponent::from_option(Some(-2)), ColorComponent::Direct);
        assert_eq!(ColorComponent::from_option(Some(-7)), ColorComponent::Magnitude);
        assert_eq!(ColorComponent::from_option(Some(2)), ColorComponent::Index(2));
        assert_eq!(ColorComponent::Direct.to_option(), Some(-2));
        assert_eq!(ColorComponent::Magnitude.to_option(), None);
        assert_eq!(ColorComponent::Index(1).index(), Some(1));
        assert_eq!(ColorComponent::Direct.index(), None);
    }

    #[test]
    fn component_validity() {
        assert!(ColorComponent::Magnitude.is_valid(1));
        assert!(ColorComponent::Index(2).is_valid(3));
        assert!(!ColorComponent::Index(3).is_valid(3));
        assert!(ColorComponent::Direct.is_valid(1));
        assert!(ColorComponent::Direct.is_valid(4));
        assert!(!ColorComponent::Direct.is_valid(5));
        assert!(!ColorComponent::Direct.is_valid(0));
    }

    #[test]
    fn component_cycle_visits_magnitude_components_then_direct() {
        use ColorComponent::*;
        let mut c = Magnitude;
        let mut seen = vec![c];
        for _ in 0..4 {
            c = c.next(3);
            seen.push(c);
        }
        assert_eq!(seen, [Magnitude, Index(0), Index(1), Index(2), Direct]);
        assert_eq!(Direct.next(3), Magnitude, "direct loops back to the magnitude");
        // One component: magnitude, direct.
        assert_eq!(Magnitude.next(1), Direct);
        assert_eq!(Direct.next(1), Magnitude);
        assert_eq!(Index(0).next(1), Direct, "index 0 of a scalar is the magnitude");
        // More than four components has no direct mode.
        assert_eq!(Index(5).next(6), Magnitude);
        // An out-of-range index restarts the cycle.
        assert_eq!(Index(9).next(3), Magnitude);
    }

    #[test]
    fn arrays_sort_and_deduplicate() {
        let mut sc = Scene::new("t");
        let mut m = MeshData::default();
        let mk = |n: &str, c: u32, loc| ScalarArray {
            name: n.into(),
            location: loc,
            components: c,
            values: vec![],
            units: None,
        };
        m.scalars = vec![
            mk("z", 1, ScalarLocation::Point),
            mk("b", 3, ScalarLocation::Cell),
            mk("b", 1, ScalarLocation::Point),
            mk("z", 2, ScalarLocation::Point),
        ];
        sc.meshes.push(m.into());
        let all = collect_arrays(&sc);
        let names: Vec<_> = all.iter().map(|a| (a.name.as_str(), a.cells, a.components)).collect();
        assert_eq!(names, [("b", false, 1), ("b", true, 3), ("z", false, 1)]);
    }

    #[test]
    fn resolve_default_and_named() {
        let all = sample();
        assert_eq!(resolve(&all, "", false).unwrap().name, "a");
        assert_eq!(resolve(&all, "", true).unwrap().name, "c");
        assert_eq!(resolve(&all, "b", false).unwrap().name, "b");
        // A name on the other field is still found.
        assert_eq!(resolve(&all, "d", false).unwrap().name, "d");
        assert!(resolve(&all, "nope", false).is_none());
        // No point arrays: the default falls back to cells unless cells were asked for explicitly... which is the same.
        let cells_only = vec![arr("c", 1, true)];
        assert_eq!(resolve(&cells_only, "", false).unwrap().name, "c");
        // No cell arrays and cells requested: nothing (no fallback to points).
        let points_only = vec![arr("a", 1, false)];
        assert!(resolve(&points_only, "", true).is_none());
    }

    #[test]
    fn array_cycle_walks_the_field_then_turns_off() {
        let all = sample();
        let s0 = st(None, false, None);
        let s1 = cycle(&all, &s0, ColoringTarget::Array);
        assert_eq!(s1.array.as_deref(), Some("a"));
        let s2 = cycle(&all, &s1, ColoringTarget::Array);
        assert_eq!(s2.array.as_deref(), Some("b"));
        let s3 = cycle(&all, &s2, ColoringTarget::Array);
        assert_eq!(s3.array, None, "past the last array colouring turns off");
        let s4 = cycle(&all, &s3, ColoringTarget::Array);
        assert_eq!(s4.array.as_deref(), Some("a"));
        // The default array ("") counts as the first one.
        let d = cycle(&all, &st(Some(""), false, None), ColoringTarget::Array);
        assert_eq!(d.array.as_deref(), Some("b"));
        // Cells walk the cell list.
        let c = cycle(&all, &st(Some("c"), true, None), ColoringTarget::Array);
        assert_eq!(c.array.as_deref(), Some("d"));
        // No arrays: stays off.
        assert_eq!(cycle(&[], &s0, ColoringTarget::Array).array, None);
    }

    #[test]
    fn array_cycle_keeps_a_valid_component_and_fixes_an_invalid_one() {
        let all = sample();
        // a (3 comps) with component 2 -> b (1 comp): index 2 is invalid, cycles from it to the magnitude.
        let s = cycle(&all, &st(Some("a"), false, Some(2)), ColoringTarget::Array);
        assert_eq!(s.array.as_deref(), Some("b"));
        assert_eq!(s.component, None);
        // Direct on a (3 comps) stays direct on b (1 comp, still valid).
        let s = cycle(&all, &st(Some("a"), false, Some(-2)), ColoringTarget::Array);
        assert_eq!(s.component, Some(-2));
        // Component 1 on a stays at 1 when the next array is wide enough.
        let wide = vec![arr("a", 3, false), arr("b", 3, false)];
        assert_eq!(cycle(&wide, &st(Some("a"), false, Some(1)), ColoringTarget::Array).component, Some(1));
    }

    #[test]
    fn field_cycle_keeps_the_array_index() {
        let all = sample();
        // Point array b is index 1; the cell list has c, d: index 1 is d (4 comps, component 0 stays valid).
        let s = cycle(&all, &st(Some("b"), false, Some(0)), ColoringTarget::Field);
        assert!(s.by_cells);
        assert_eq!(s.array.as_deref(), Some("d"));
        assert_eq!(s.component, Some(0));
        // Back: cell d is index 1 -> point b (1 comp): component 0 is still valid.
        let s = cycle(&all, &s, ColoringTarget::Field);
        assert!(!s.by_cells);
        assert_eq!(s.array.as_deref(), Some("b"));
        // Index beyond the new list: the first array. Point list has 2, so use a 3-array cell list.
        let more = vec![arr("a", 1, false), arr("x", 1, true), arr("y", 1, true), arr("z", 1, true)];
        let s = cycle(&more, &st(Some("z"), true, None), ColoringTarget::Field);
        assert_eq!(s.array.as_deref(), Some("a"));
        // Invalid component after the switch: direct on d (4 comps) is invalid for a 5-component point array.
        let five = vec![arr("p", 5, false), arr("q", 4, true)];
        let s = cycle(&five, &st(Some("q"), true, Some(-2)), ColoringTarget::Field);
        assert_eq!(s.array.as_deref(), Some("p"));
        assert_eq!(s.component, None);
    }

    #[test]
    fn field_cycle_without_arrays_in_the_target_field() {
        let points_only = vec![arr("a", 1, false)];
        let s = cycle(&points_only, &st(Some("a"), false, None), ColoringTarget::Field);
        assert!(s.by_cells);
        assert_eq!(s.array, None, "no cell arrays: colouring off");
        // Colouring off: only the field flips.
        let s = cycle(&points_only, &st(None, false, Some(1)), ColoringTarget::Field);
        assert!(s.by_cells);
        assert_eq!(s.array, None);
        assert_eq!(s.component, Some(1));
    }

    #[test]
    fn component_cycle_needs_an_array() {
        let all = sample();
        let s = cycle(&all, &st(Some("a"), false, None), ColoringTarget::Component);
        assert_eq!(s.component, Some(0));
        let s = cycle(&all, &st(Some("a"), false, Some(2)), ColoringTarget::Component);
        assert_eq!(s.component, Some(-2));
        let s = cycle(&all, &st(Some("a"), false, Some(-2)), ColoringTarget::Component);
        assert_eq!(s.component, None);
        // Off or unknown array: unchanged.
        assert_eq!(cycle(&all, &st(None, false, None), ColoringTarget::Component).component, None);
        assert_eq!(cycle(&all, &st(Some("zz"), false, None), ColoringTarget::Component).component, None);
        // The default array resolves.
        assert_eq!(cycle(&all, &st(Some(""), false, None), ColoringTarget::Component).component, Some(0));
    }

    #[test]
    fn targets_parse() {
        assert_eq!(ColoringTarget::parse("field"), Some(ColoringTarget::Field));
        assert_eq!(ColoringTarget::parse("array"), Some(ColoringTarget::Array));
        assert_eq!(ColoringTarget::parse("component"), Some(ColoringTarget::Component));
        assert_eq!(ColoringTarget::parse("nope"), None);
    }

    #[test]
    fn describe_matches_f3d_wording() {
        let all = sample();
        assert_eq!(describe(&all, &st(None, false, None)), "Not coloring");
        assert_eq!(describe(&all, &st(Some(""), false, None)), "Coloring using point array named a, Magnitude");
        assert_eq!(describe(&all, &st(Some("d"), true, Some(2))), "Coloring using cell array named d, Component 2");
        assert_eq!(
            describe(&all, &st(Some("b"), false, Some(-2))),
            "Coloring using point array named b, Direct Scalars"
        );
        assert!(describe(&all, &st(Some("zz"), false, None)).contains("'zz'"));
        assert!(describe(&[], &st(Some(""), true, None)).contains("no array"));
    }

    #[test]
    fn state_round_trips_through_options() {
        let mut o = RenderOptions::default();
        let s = st(Some("x"), true, Some(-2));
        s.apply_to(&mut o);
        assert_eq!(o.scalar_coloring.as_deref(), Some("x"));
        assert!(o.coloring_by_cells);
        assert_eq!(o.scalar_component, Some(-2));
        assert_eq!(ColoringState::from_options(&o), s);
    }
}
