// A ball sliding across a flat triangle mesh while resting into it meets the edges the
// triangles share. Built with internal-edge correction, the mesh states that those edges
// continue one surface, so the composite sweep passes over a hit on them and goes on to a
// real obstacle later in the sweep.

use parry3d::math::{Pose, Real, Vector};
use parry3d::query::sweep_toi::{
    sweep_time_of_impact_composite, Sweep, SweepCompositeFastShape, SweepToiStatus, ToiProxy,
};
use parry3d::shape::{TriMesh, TriMeshFlags};

const SLOP: Real = 0.005;
const RADIUS: Real = 0.25;
/// The ball rests 5.5 mm into the floor, as a ball rolling under gravity does at a 60 Hz step.
const RESTING_HEIGHT: Real = RADIUS - 0.0055;

/// A flat floor of `cells` x `cells` square cells of side `cell`, centred on the origin at
/// y = 0, each cell carrying its own four corners (split vertices), as a mesh with per-face
/// attributes is authored.
fn floor(cells: u32, cell: Real) -> (Vec<Vector>, Vec<[u32; 3]>) {
    let half = cells as Real * cell * 0.5;
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for j in 0..cells {
        for i in 0..cells {
            let x = i as Real * cell - half;
            let z = j as Real * cell - half;
            let base = vertices.len() as u32;
            vertices.extend([
                Vector::new(x, 0.0, z),
                Vector::new(x + cell, 0.0, z),
                Vector::new(x, 0.0, z + cell),
                Vector::new(x + cell, 0.0, z + cell),
            ]);
            indices.push([base, base + 2, base + 1]);
            indices.push([base + 1, base + 2, base + 3]);
        }
    }
    (vertices, indices)
}

/// The floor with a wall of two triangles standing at x = `at`, facing -x.
fn floor_and_wall(at: Real) -> (Vec<Vector>, Vec<[u32; 3]>) {
    let (mut vertices, mut indices) = floor(4, 0.5);
    let base = vertices.len() as u32;
    vertices.extend([
        Vector::new(at, 0.0, -1.0),
        Vector::new(at, 0.0, 1.0),
        Vector::new(at, 1.0, -1.0),
        Vector::new(at, 1.0, 1.0),
    ]);
    indices.push([base, base + 1, base + 2]);
    indices.push([base + 1, base + 3, base + 2]);
    (vertices, indices)
}

/// Sweeps the resting ball along +x from `from` to `to` (dropping 0.2 mm on the way, as
/// gravity does over one step) against `mesh`.
fn sweep_ball(mesh: &TriMesh, from: Real, to: Real) -> parry3d::query::sweep_toi::SweepToiOutput {
    let proxy = ToiProxy::point(Vector::ZERO, RADIUS);
    let start = Pose::translation(from, RESTING_HEIGHT, 0.3);
    let end = Pose::translation(to, RESTING_HEIGHT - 0.0002, 0.3);
    let sweep = Sweep::from_poses(&start, &end, Vector::ZERO);
    let fast = SweepCompositeFastShape {
        proxy: &proxy,
        sweep: &sweep,
        local_centroid: Vector::ZERO,
        min_extent: RADIUS,
    };
    sweep_time_of_impact_composite(mesh, &Pose::IDENTITY, fast, false, false, 1.0, SLOP)
        .expect("a triangle mesh is a composite the sweep supports")
}

#[test]
fn a_ball_resting_into_a_mesh_floor_slides_over_its_internal_edges() {
    let (vertices, indices) = floor(4, 0.5);
    for _ in 0..2 {
        // Without the correction the edge the ball slides onto at x = 0 stops it.
        let raw = TriMesh::new(vertices.clone(), indices.clone()).unwrap();
        let ghost = sweep_ball(&raw, -0.1, 0.1);
        assert!(
            ghost.fraction > 0.0 && ghost.fraction < 1.0,
            "the uncorrected floor stops the ball at an internal edge: {:?} at {}",
            ghost.status,
            ghost.fraction
        );

        for flags in [TriMeshFlags::FIX_INTERNAL_EDGES, TriMeshFlags::FIX_INTERNAL_EDGES_TWO_SIDED] {
            let mesh = TriMesh::with_flags(vertices.clone(), indices.clone(), flags).unwrap();
            let output = sweep_ball(&mesh, -0.1, 0.1);
            assert_eq!(
                output.status,
                SweepToiStatus::Separated,
                "{flags:?}: the ball stops at {} on the floor's internal edge",
                output.fraction
            );
        }
    }
}

#[test]
fn an_internal_edge_passed_over_leaves_a_wall_further_on_to_stop_the_ball() {
    let (vertices, indices) = floor_and_wall(0.45);
    for _ in 0..2 {
        let mesh =
            TriMesh::with_flags(vertices.clone(), indices.clone(), TriMeshFlags::FIX_INTERNAL_EDGES_TWO_SIDED)
                .unwrap();
        // From x = -0.1 to x = 0.5 the ball crosses the internal edge at x = 0, then its
        // surface reaches the wall a slop deep where its centre stands at 0.45 - 0.25 + 0.005.
        let output = sweep_ball(&mesh, -0.1, 0.5);
        assert!(output.fraction > 0.0 && output.fraction < 1.0, "{:?}", output.status);
        let x_at_hit = -0.1 + 0.6 * output.fraction;
        assert!((x_at_hit - 0.205).abs() < 0.002, "the ball stops with its centre at x = {x_at_hit}");
        assert!(output.normal.x < -0.99, "the wall's normal faces the ball: {:?}", output.normal);
    }
}
