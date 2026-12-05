//! A decomposition ends with at most `max_convex_hulls` parts.

use parry3d::math::Vector;
use parry3d::transformation::vhacd::{VHACDParameters, VHACD};

/// A torus about the y axis: `rings` steps around the axis, `sides` around the tube.
fn torus(radius: f32, tube: f32, rings: u32, sides: u32) -> (Vec<Vector>, Vec<[u32; 3]>) {
    let mut points = Vec::new();
    let mut triangles = Vec::new();
    for i in 0..rings {
        let u = i as f32 / rings as f32 * core::f32::consts::TAU;
        for j in 0..sides {
            let v = j as f32 / sides as f32 * core::f32::consts::TAU;
            let r = radius + tube * v.cos();
            points.push(Vector::new(r * u.cos(), tube * v.sin(), r * u.sin()));
        }
    }
    for i in 0..rings {
        for j in 0..sides {
            let a = i * sides + j;
            let b = ((i + 1) % rings) * sides + j;
            let c = ((i + 1) % rings) * sides + (j + 1) % sides;
            let d = i * sides + (j + 1) % sides;
            triangles.push([a, d, b]);
            triangles.push([b, d, c]);
        }
    }
    (points, triangles)
}

#[test]
fn a_decomposition_holds_at_most_the_parts_it_was_asked_for() {
    let (points, triangles) = torus(1.0, 0.3, 32, 16);
    for max in [1, 3, 4, 8, 32] {
        let params = VHACDParameters {
            max_convex_hulls: max,
            ..VHACDParameters::default()
        };
        let decomposition = VHACD::decompose(&params, &points, &triangles, true);
        let parts = decomposition.voxel_parts().len();
        assert!(
            parts >= 1 && parts <= max as usize,
            "{parts} parts for max_convex_hulls = {max}"
        );
        let hulls = decomposition.compute_exact_convex_hulls(&points, &triangles);
        assert_eq!(hulls.len(), parts);
    }
}

#[test]
fn merging_leaves_the_parts_covering_every_voxel() {
    let (points, triangles) = torus(1.0, 0.3, 32, 16);
    let many = VHACD::decompose(
        &VHACDParameters {
            max_convex_hulls: 1024,
            ..VHACDParameters::default()
        },
        &points,
        &triangles,
        true,
    );
    let few = VHACD::decompose(
        &VHACDParameters {
            max_convex_hulls: 4,
            ..VHACDParameters::default()
        },
        &points,
        &triangles,
        true,
    );
    let count = |d: &VHACD| d.voxel_parts().iter().map(|p| p.len()).sum::<usize>();
    assert!(
        many.voxel_parts().len() > 4,
        "the torus splits into more than four parts unbounded"
    );
    assert_eq!(count(&many), count(&few));
}
