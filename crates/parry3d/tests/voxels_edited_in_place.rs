//! A voxels shape edited a storage chunk at a time is the shape built from its voxels, and what
//! touches it keeps its contacts across the edit.

use parry3d::mass_properties::MassProperties;
use parry3d::math::{IVector, Pose, Vector};
use parry3d::query::sweep_toi::{
    sweep_time_of_impact_composite, Sweep, SweepCompositeFastShape, SweepToiOutput, ToiProxy,
};
use parry3d::query::{self, ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};
use parry3d::shape::{Ball, Cuboid, Shape, Voxels, VoxelsChunkCells};
use std::collections::BTreeSet;

const DIM: i32 = VoxelsChunkCells::DIM as i32;

struct Rng(u32);

impl Rng {
    fn next(&mut self, below: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 % below
    }
}

fn cells_of(filled: &BTreeSet<[i32; 3]>, key: IVector) -> VoxelsChunkCells {
    let mut cells = VoxelsChunkCells::EMPTY;
    for i in 0..DIM * DIM * DIM {
        let at = [
            key.x * DIM + i % DIM,
            key.y * DIM + i / DIM % DIM,
            key.z * DIM + i / (DIM * DIM),
        ];
        if filled.contains(&at) {
            cells.0[i as usize / 64] |= 1 << (i % 64);
        }
    }
    cells
}

fn states(voxels: &Voxels) -> Vec<([i32; 3], parry3d::shape::VoxelState)> {
    let mut out: Vec<_> = voxels
        .voxels()
        .map(|v| (v.grid_coords.into(), v.state))
        .collect();
    out.sort_by_key(|(at, _)| *at);
    out
}

#[test]
fn chunk_edits_leave_the_shape_its_voxels_build() {
    let mut rng = Rng(0x9e37_79b9);
    let mut filled = BTreeSet::new();
    let mut edited = Voxels::new(Vector::splat(0.5), &[]);
    for round in 0..60 {
        let key = IVector::new(
            rng.next(3) as i32 - 1,
            rng.next(3) as i32 - 1,
            rng.next(3) as i32 - 1,
        );
        let mode = rng.next(4);
        for i in 0..DIM * DIM * DIM {
            let at = [
                key.x * DIM + i % DIM,
                key.y * DIM + i / DIM % DIM,
                key.z * DIM + i / (DIM * DIM),
            ];
            let fill = match mode {
                0 => rng.next(2) == 0,
                1 => true,
                2 => false,
                _ => filled.contains(&at) ^ (rng.next(40) == 0),
            };
            if fill {
                filled.insert(at);
            } else {
                filled.remove(&at);
            }
        }
        let cells = cells_of(&filled, key);
        let was = edited.chunk_cells(key);
        let before = edited.clone();
        let before_states = states(&before);
        assert_eq!(
            edited.set_chunk_cells(key, cells),
            was != cells,
            "round {round}"
        );
        assert_eq!(edited.chunk_cells(key), cells, "round {round}");

        let coords: Vec<IVector> = filled.iter().map(|at| IVector::from(*at)).collect();
        let built = Voxels::new(Vector::splat(0.5), &coords);
        assert_eq!(states(&edited), states(&built), "round {round}");
        if !filled.is_empty() {
            assert_eq!(edited.domain(), built.domain(), "round {round}");
            let on = |k: usize| filled.iter().map(move |at| at[k]);
            let low = [0, 1, 2].map(|k| on(k).min().unwrap() as f32 * 0.5);
            let high = [0, 1, 2].map(|k| (on(k).max().unwrap() + 1) as f32 * 0.5);
            let bounds = edited.local_aabb();
            assert_eq!(bounds.mins, Vector::from(low), "round {round}");
            assert_eq!(bounds.maxs, Vector::from(high), "round {round}");
        }
        assert_eq!(edited.num_voxels(), filled.len(), "round {round}");
        let chunks = |voxels: &Voxels| -> BTreeSet<[i32; 3]> {
            let keys = voxels
                .chunk_keys()
                .map(<[i32; 3]>::from)
                .collect::<Vec<_>>();
            let once: BTreeSet<_> = keys.iter().copied().collect();
            assert_eq!(once.len(), keys.len(), "each chunk once, round {round}");
            once
        };
        let holding = filled
            .iter()
            .map(|at| Voxels::chunk_key(IVector::from(*at)).into());
        assert_eq!(chunks(&edited), holding.collect(), "round {round}");
        assert_eq!(chunks(&edited), chunks(&built), "round {round}");
        assert_eq!(
            edited.mass_properties(2.0),
            built.mass_properties(2.0),
            "round {round}"
        );
        assert_eq!(
            states(&before),
            before_states,
            "a copy made before the edit, round {round}"
        );
    }
    assert!(!filled.is_empty());
}

#[test]
fn a_voxel_set_after_chunk_edits_agrees_with_the_chunks() {
    let mut voxels = Voxels::from_chunks(
        Vector::splat(1.0),
        [(IVector::ZERO, VoxelsChunkCells([u64::MAX; 8]))],
    );
    assert!(!voxels.set_voxel(IVector::new(3, 3, 3), false).is_empty());
    let cells = voxels.chunk_cells(IVector::ZERO);
    assert_eq!(cells.count(), 511);
    assert!(!voxels.set_chunk_cells(IVector::ZERO, cells));
    assert!(voxels.set_chunk_cells(IVector::ZERO, VoxelsChunkCells::EMPTY));
    assert_eq!(voxels.voxels().count(), 0);
    assert_eq!(voxels.local_aabb().mins, Vector::ZERO);
    assert_eq!(voxels.local_aabb().maxs, Vector::ZERO);
    voxels.set_voxel(IVector::new(1, 1, 1), true);
    assert_eq!(voxels.voxels().count(), 1);
    voxels.set_voxel(IVector::new(2, 1, 6), true);
    assert_eq!(voxels.local_aabb().mins, Vector::ONE);
    assert_eq!(voxels.local_aabb().maxs, Vector::new(3.0, 2.0, 7.0));
    voxels.set_voxel(IVector::new(1, 1, 1), false);
    assert_eq!(voxels.local_aabb().mins, Vector::new(2.0, 1.0, 6.0));
}

#[test]
fn chunks_buried_on_every_side_share_their_storage() {
    let cube = |n: i32| {
        let keys = (0..n * n * n).map(move |i| IVector::new(i % n, i / n % n, i / (n * n)));
        Voxels::from_chunks(
            Vector::splat(1.0),
            keys.map(|k| (k, VoxelsChunkCells([u64::MAX; 8]))),
        )
    };
    // 1000 chunks of which 8^3 are buried: the other 488 keep 512 states each.
    let held = cube(10).heap_memory_size();
    assert!(
        held > 488 * 512 && held < 489 * 512 + 1000 * 200,
        "{held} bytes"
    );
}

/// A ball's manifolds after one query against `voxels`, in the order `flipped` asks for.
fn touch(
    voxels: &Voxels,
    ball: &Ball,
    at: Vector,
    flipped: bool,
    manifolds: &mut Vec<ContactManifold<u32, f32>>,
) {
    let mut workspace = None;
    let (shape1, shape2, pos12): (&dyn Shape, &dyn Shape, Pose) = if flipped {
        (ball, voxels, Pose::from_translation(-at))
    } else {
        (voxels, ball, Pose::from_translation(at))
    };
    DefaultQueryDispatcher
        .contact_manifolds(&pos12, shape1, shape2, 0.02, manifolds, &mut workspace)
        .unwrap();
}

#[test]
fn a_ball_rolling_over_voxels_keeps_its_manifold_and_its_impulse() {
    let floor: Vec<IVector> = (0..400).map(|i| IVector::new(i % 20, 0, i / 20)).collect();
    let voxels = Voxels::new(Vector::splat(1.0), &floor);
    let ball = Ball::new(0.5);
    for flipped in [false, true] {
        let mut manifolds = Vec::new();
        touch(
            &voxels,
            &ball,
            Vector::new(5.33, 1.49, 5.5),
            flipped,
            &mut manifolds,
        );
        assert_eq!(manifolds.len(), 1);
        manifolds[0].data = 7;
        manifolds[0].points[0].data = 3.5;
        let first = manifolds[0].subshape1.max(manifolds[0].subshape2);
        for step in 1..20 {
            let at = Vector::new(5.33 + 0.1 * step as f32, 1.49, 5.5);
            touch(&voxels, &ball, at, flipped, &mut manifolds);
            assert_eq!(manifolds.len(), 1, "step {step}");
            assert_eq!(manifolds[0].data, 7, "step {step}");
            assert_eq!(manifolds[0].points[0].data, 3.5, "step {step}");
            let up = if flipped {
                manifolds[0].local_n2
            } else {
                manifolds[0].local_n1
            };
            assert!(up.abs_diff_eq(Vector::Y, 1.0e-6), "step {step}: {up}");
        }
        let last = manifolds[0].subshape1.max(manifolds[0].subshape2);
        assert_ne!(first, last, "the manifold names the voxel the ball is over");

        // Against a wall it meets another face, which has carried nothing yet.
        let mut corner = voxels.clone();
        corner.set_voxel(IVector::new(8, 1, 5), true);
        touch(
            &corner,
            &ball,
            Vector::new(7.51, 1.49, 5.5),
            flipped,
            &mut manifolds,
        );
        let mut held: Vec<f32> = manifolds.iter().map(|m| m.points[0].data).collect();
        held.sort_by(f32::total_cmp);
        assert_eq!(held, [0.0, 3.5]);

        touch(
            &voxels,
            &ball,
            Vector::new(7.5, 4.0, 5.5),
            flipped,
            &mut manifolds,
        );
        assert!(manifolds.is_empty());
    }
}

#[test]
fn a_box_keeps_its_contacts_when_voxels_are_added_elsewhere() {
    let floor: Vec<IVector> = (0..400)
        .map(|i| IVector::new(i % 20 - 10, 0, i / 20 - 10))
        .collect();
    let mut voxels = Voxels::new(Vector::splat(1.0), &floor);
    let cuboid = Cuboid::new(Vector::splat(0.4));
    let pos12 = Pose::translation(0.5, 1.39, 0.5);
    let mut manifolds: Vec<ContactManifold<u32, f32>> = Vec::new();
    let mut workspace = None;
    let mut query = |voxels: &Voxels, manifolds: &mut Vec<ContactManifold<u32, f32>>| {
        DefaultQueryDispatcher
            .contact_manifolds(&pos12, voxels, &cuboid, 0.02, manifolds, &mut workspace)
            .unwrap();
    };
    query(&voxels, &mut manifolds);
    let on = manifolds.iter().position(|m| m.points.len() == 4).unwrap();
    for point in &mut manifolds[on].points {
        point.data = 2.0;
    }
    // Voxels at the far ends of the space coordinates stay within widen the domain on all axes.
    voxels.set_voxel(IVector::new(-3000, -3000, -3000), true);
    voxels.set_voxel(IVector::new(3000, 3000, 3000), true);
    query(&voxels, &mut manifolds);
    let data: Vec<f32> = manifolds
        .iter()
        .flat_map(|m| m.points.iter().map(|p| p.data))
        .collect();
    assert_eq!(data, [2.0; 4]);
}

#[test]
fn distance_and_contact_see_the_nearest_voxel() {
    let floor: Vec<IVector> = (0..400)
        .map(|i| IVector::new(i % 20, i % 3, i / 20))
        .collect();
    let voxels = Voxels::new(Vector::splat(1.0), &floor);
    let cuboid = Cuboid::new(Vector::new(0.3, 0.2, 0.4));
    let mut rng = Rng(77);
    let mut touching = 0;
    for _ in 0..80 {
        let mut axis = |span: f32, from: f32| from + span * rng.next(1000) as f32 / 1000.0;
        let at = Pose::new(
            Vector::new(axis(24.0, -2.0), axis(6.0, -1.0), axis(24.0, -2.0)),
            Vector::new(axis(2.0, 0.0), axis(2.0, 0.0), axis(2.0, 0.0)),
        );
        let each = floor.iter().map(|v| {
            let pose = Pose::from_translation(voxels.voxel_center(*v));
            let cell = Cuboid::new(Vector::splat(0.5));
            query::distance(&pose, &cell, &at, &cuboid)
                .unwrap()
                .distance
        });
        let least = each.fold(f32::MAX, f32::min);
        let origin = Pose::IDENTITY;
        let there = query::distance(&origin, &voxels, &at, &cuboid)
            .unwrap()
            .distance;
        let back = query::distance(&at, &cuboid, &origin, &voxels)
            .unwrap()
            .distance;
        assert!((there - least).abs() < 1.0e-3, "{there} of {least}");
        assert!((back - least).abs() < 1.0e-3, "{back} of {least}");
        let contact = query::contact(&origin, &voxels, &at, &cuboid, 0.0).unwrap();
        if least > 1.0e-3 {
            assert!(contact.is_none());
        } else if least == 0.0 {
            touching += 1;
            assert!(contact.is_some_and(|c| c.dist <= 1.0e-3));
        }
    }
    assert!(touching > 5, "{touching}");
}

#[test]
fn voxels_weigh_what_a_cuboid_in_each_of_them_weighs() {
    let mut rng = Rng(5);
    let mut cells = BTreeSet::new();
    for _ in 0..300 {
        let mut along = |below| rng.next(below) as i32 - 9;
        cells.insert([along(20), along(6), along(13)]);
    }
    let coords: Vec<IVector> = cells.iter().map(|at| IVector::from(*at)).collect();
    let size = Vector::new(0.5, 0.25, 1.0);
    let voxels = Voxels::new(size, &coords);
    let found = voxels.mass_properties(3.0);
    let summed: MassProperties = coords
        .iter()
        .map(|at| {
            let pose = Pose::from_translation(voxels.voxel_center(*at));
            MassProperties::from_cuboid(3.0, size / 2.0).transform_by(&pose)
        })
        .sum();
    assert!((found.mass() - summed.mass()).abs() < 1.0e-3);
    assert!(found.local_com.abs_diff_eq(summed.local_com, 1.0e-4));
    let inertia = |props: &MassProperties| props.reconstruct_inertia_matrix();
    assert!(
        inertia(&found).abs_diff_eq(inertia(&summed), 0.5),
        "{} against {}",
        inertia(&found),
        inertia(&summed)
    );
    assert_eq!(Voxels::new(size, &[]).mass_properties(3.0).mass(), 0.0);
}

/// Sweeps a 0.25 ball resting 5.5 mm into the floor from `from` to `to`.
fn sweep_ball(voxels: &Voxels, from: Vector, to: Vector) -> SweepToiOutput {
    let proxy = ToiProxy::point(Vector::ZERO, 0.25);
    let sweep = Sweep::from_poses(
        &Pose::from_translation(from),
        &Pose::from_translation(to),
        Vector::ZERO,
    );
    let fast = SweepCompositeFastShape {
        proxy: &proxy,
        sweep: &sweep,
        local_centroid: Vector::ZERO,
        min_extent: 0.25,
    };
    let at = Pose::IDENTITY;
    sweep_time_of_impact_composite(voxels, &at, fast, false, false, 1.0, 0.005).unwrap()
}

#[test]
fn a_fast_ball_slides_over_the_faces_between_voxels_and_stops_at_a_wall() {
    let mut cells: Vec<IVector> = (0..400).map(|i| IVector::new(i % 20, 0, i / 20)).collect();
    let rest = 1.2445;
    for z in [3.3, 3.0, 3.02] {
        let along = |cells: &[IVector], x: f32| {
            let voxels = Voxels::new(Vector::splat(1.0), cells);
            let to = Vector::new(x, rest - 0.0002, z + 0.4);
            sweep_ball(&voxels, Vector::new(2.9, rest, z), to)
        };
        let clear = along(&cells, 6.1);
        assert_eq!(
            clear.fraction, 1.0,
            "z {z}: {:?} {}",
            clear.status, clear.normal
        );
        cells.push(IVector::new(6, 1, 3));
        let wall = along(&cells, 6.9);
        cells.pop();
        let x = 2.9 + 4.0 * wall.fraction;
        assert!(
            (x - 5.755).abs() < 0.002,
            "z {z}: the ball stops at x = {x}"
        );
        assert!(wall.normal.x < -0.99, "{}", wall.normal);

        // Falling aslant onto the edge two voxels share, the floor stops it.
        let voxels = Voxels::new(Vector::splat(1.0), &cells);
        let fall = sweep_ball(&voxels, Vector::new(4.0, 3.0, z), Vector::new(6.0, -1.0, z));
        let y = 3.0 - 4.0 * fall.fraction;
        assert!(
            (y - 1.245).abs() < 0.002,
            "z {z}: the floor stops it at y = {y}"
        );
    }
}
