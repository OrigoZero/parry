//! A hull sunk a little into a wide box touches it at the vertex that is deepest in it, however
//! wide the box is, and a hull sunk in across an edge stands on both faces of it.

use parry3d::math::{Pose, Rotation, Vector};
use parry3d::query::details::contact_manifold_pfm_pfm_shapes;
use parry3d::query::ContactManifold;
use parry3d::shape::{Cuboid, SharedShape};

/// A stream of numbers in `[0, 1)`, the same in every run.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn within(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }
}

/// A shard of a broken wall: a prism of `sides` uneven sides, 0.3 thick.
fn shard(draw: &mut Draw, sides: usize) -> SharedShape {
    let radius = draw.within(0.1, 0.4);
    let mut points = Vec::new();
    for i in 0..sides {
        let angle = (i as f32 + draw.within(-0.3, 0.3)) / sides as f32 * core::f32::consts::TAU;
        let out = radius * draw.within(0.7, 1.0);
        for z in [-0.15, 0.15] {
            points.push(Vector::new(angle.cos() * out, angle.sin() * out, z));
        }
    }
    SharedShape::convex_hull(&points).expect("a prism")
}

#[test]
fn a_shard_sunk_into_a_wide_floor_touches_it_at_its_deepest_vertex() {
    let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
    for half in [2.0_f32, 10.0, 50.0] {
        let floor = Cuboid::new(Vector::new(half, 0.5, half));
        for case in 0..4000 {
            let sides = 4 + (draw.next() * 4.0) as usize;
            let hull = shard(&mut draw, sides);
            // Lying on a face of it or standing on a side, up to two degrees off.
            let base = if draw.next() < 0.5 {
                Rotation::from_rotation_x(core::f32::consts::FRAC_PI_2)
            } else {
                Rotation::from_rotation_z(draw.within(0.0, 6.28))
            };
            let tilt = Rotation::from_scaled_axis(Vector::new(
                draw.within(-0.03, 0.03),
                0.0,
                draw.within(-0.03, 0.03),
            ));
            let rotation = Rotation::from_rotation_y(draw.within(0.0, 6.28)) * tilt * base;
            let lowest = hull
                .as_convex_polyhedron()
                .expect("a polyhedron")
                .points()
                .iter()
                .map(|v| (rotation * *v).y)
                .fold(f32::INFINITY, f32::min);
            let sunk = draw.within(0.0005, 0.02);
            let reach = half - 0.75;
            let at = Vector::new(
                draw.within(-reach, reach),
                0.5 - lowest - sunk,
                draw.within(-reach, reach),
            );

            let mut manifold: ContactManifold<(), ()> = ContactManifold::new();
            contact_manifold_pfm_pfm_shapes(
                &Pose::from_parts(at, rotation),
                &floor,
                &*hull,
                None,
                None,
                0.02,
                &mut manifold,
            );
            let deepest = manifold.points.iter().map(|p| -p.dist).fold(0.0, f32::max);
            assert!(
                (deepest - sunk).abs() < 1.0e-3,
                "case {case} on a floor {} wide: a shard of {sides} sides sunk {sunk} in touches {deepest} deep",
                half * 2.0
            );
        }
    }
}

#[test]
fn a_keel_sunk_into_a_floor_goes_on_standing_on_both_its_sides() {
    // Two faces four degrees off level meet in a keel along z, and both sides of it are sunk in.
    let points: Vec<Vector> = [-0.1, 0.1]
        .into_iter()
        .flat_map(|z| {
            [
                Vector::new(0.0, 0.0, z),
                Vector::new(-0.15, 0.01, z),
                Vector::new(0.15, 0.01, z),
                Vector::new(0.0, 0.2, z),
            ]
        })
        .collect();
    let keel = SharedShape::convex_hull(&points).expect("a keel");
    let floor = Cuboid::new(Vector::new(2.0, 0.5, 2.0));
    let mut from_above: ContactManifold<(), ()> = ContactManifold::new();
    let mut from_below: ContactManifold<(), ()> = ContactManifold::new();
    for (step, tilt) in [0.01_f32, -0.01, 0.01, -0.01].into_iter().enumerate() {
        let pose = Pose::from_parts(
            Vector::new(0.0, 0.485, 0.0),
            Rotation::from_rotation_z(tilt),
        );
        contact_manifold_pfm_pfm_shapes(&pose, &floor, &*keel, None, None, 0.02, &mut from_above);
        contact_manifold_pfm_pfm_shapes(
            &pose.inverse(),
            &*keel,
            &floor,
            None,
            None,
            0.02,
            &mut from_below,
        );
        if step == 0 {
            continue;
        }
        let held: [Vec<Vector>; 2] = [
            from_above
                .points
                .iter()
                .filter(|p| p.dist < 0.0)
                .map(|p| p.local_p2)
                .collect(),
            from_below
                .points
                .iter()
                .filter(|p| p.dist < 0.0)
                .map(|p| p.local_p1)
                .collect(),
        ];
        for (named, held) in ["the floor and the keel", "the keel and the floor"]
            .iter()
            .zip(held)
        {
            assert!(
                held.iter().any(|p| p.x < -0.1) && held.iter().any(|p| p.x > 0.1),
                "{named}, step {step}: held at {held:?}"
            );
        }
    }
    // Lifted out, it is held nowhere.
    let clear = Pose::from_parts(Vector::new(0.0, 0.6, 0.0), Rotation::IDENTITY);
    contact_manifold_pfm_pfm_shapes(&clear, &floor, &*keel, None, None, 0.02, &mut from_above);
    assert!(from_above.points.iter().all(|p| p.dist >= 0.0));
}

#[test]
fn a_hull_sliding_off_a_table_is_held_by_nothing_past_its_edge() {
    let half = 1.0_f32;
    let prediction = 0.02;
    let table = Cuboid::new(Vector::new(half, 0.5, half));
    let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
    for case in 0..400 {
        // A kite lying flat, sunk 2 mm in, its corner over the edge first.
        let corner = draw.within(0.03, 0.25);
        let points: Vec<Vector> = [-0.05_f32, 0.05]
            .into_iter()
            .flat_map(|y| {
                [
                    Vector::new(corner, y, 0.0),
                    Vector::new(0.0, y, 0.25),
                    Vector::new(-0.25, y, 0.0),
                    Vector::new(0.0, y, -0.25),
                ]
            })
            .collect();
        let kite = SharedShape::convex_hull(&points).expect("a kite");
        let speed = draw.within(0.05, 1.5);
        let mut x = half - corner - draw.within(0.1, 0.15);
        let mut from_above: ContactManifold<(), ()> = ContactManifold::new();
        let mut from_below: ContactManifold<(), ()> = ContactManifold::new();
        while x < half + 0.2 {
            let pose = Pose::from_parts(Vector::new(x, 0.548, 0.0), Rotation::IDENTITY);
            contact_manifold_pfm_pfm_shapes(
                &pose,
                &table,
                &*kite,
                None,
                None,
                prediction,
                &mut from_above,
            );
            contact_manifold_pfm_pfm_shapes(
                &pose.inverse(),
                &*kite,
                &table,
                None,
                None,
                prediction,
                &mut from_below,
            );
            let held = from_above
                .points
                .iter()
                .map(|p| (p.dist, p.local_p2))
                .chain(from_below.points.iter().map(|p| (p.dist, p.local_p1)));
            for (dist, on_kite) in held {
                let past = (pose * on_kite).x - half;
                assert!(
                    dist >= 0.0 || past < 1.0e-3,
                    "case {case}, at {speed} m/s: held {past} m past the edge"
                );
            }
            x += speed / 60.0;
        }
    }
}
