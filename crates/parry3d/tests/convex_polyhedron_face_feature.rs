//! The support feature of a convex polyhedron's face of more than four vertices spans the face.

use parry3d::math::Vector;
use parry3d::shape::{ConvexPolyhedron, PolygonalFeature, PolygonalFeatureMap};

/// A prism whose caps are regular `sides`-gons of radius `radius`, `height` tall.
fn prism(sides: usize, radius: f32, height: f32) -> ConvexPolyhedron {
    let mut points = Vec::new();
    for y in [0.0, height] {
        for k in 0..sides {
            let a = k as f32 / sides as f32 * core::f32::consts::TAU;
            points.push(Vector::new(radius * a.cos(), y, radius * a.sin()));
        }
    }
    ConvexPolyhedron::from_convex_hull(&points).expect("a prism")
}

/// Twice the area of the polygon a feature spans, about the y axis.
fn spanned_area(feature: &PolygonalFeature) -> f32 {
    let n = feature.num_vertices;
    let mut area = 0.0;
    for i in 0..n {
        let a = feature.vertices[i];
        let b = feature.vertices[(i + 1) % n];
        area += a.x * b.z - b.x * a.z;
    }
    area.abs()
}

#[test]
fn a_face_of_many_vertices_is_stood_for_by_the_largest_quad_of_them() {
    for (sides, radius) in [(24, 0.06), (24, 1.0), (40, 0.3), (7, 0.05)] {
        let prism = prism(sides, radius, radius * 0.25);
        let mut feature = PolygonalFeature::default();
        prism.local_support_feature(-Vector::Y, &mut feature);
        assert_eq!(feature.num_vertices, 4, "{sides}-gon cap");
        // The largest quad inscribed in a circle is its square, of area 2 r^2, which the
        // regular polygon's best four corners reach within a few percent.
        let area = spanned_area(&feature) / 2.0;
        let square = 2.0 * radius * radius;
        assert!(area > 0.9 * square, "{sides}-gon cap of radius {radius}: the feature spans {area}, the inscribed square {square}");
    }
}

#[test]
fn a_face_of_four_or_fewer_vertices_is_its_whole_self() {
    let prism = prism(4, 0.5, 0.2);
    let mut feature = PolygonalFeature::default();
    prism.local_support_feature(Vector::Y, &mut feature);
    assert_eq!(feature.num_vertices, 4);
    assert!((spanned_area(&feature) / 2.0 - 0.5).abs() < 1.0e-5);
}
