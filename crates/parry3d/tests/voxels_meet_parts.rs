//! A voxels shape touches every shape made of parts: a triangle mesh, a heightfield, a compound and
//! a deformable sheet, in either order, from the prediction distance down to a small overlap.

use parry3d::math::{IVector, Pose, Real, Vector};
use parry3d::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};
use parry3d::shape::{
    Compound, HeightField, HeightFieldFlags, Shape, SharedShape, TriMesh, TriMeshFlags, Voxels,
};
use parry3d::utils::Array2;

const PREDICTION: Real = 0.1;

/// A 3 x 2 x 3 block of unit voxels, its underside at y = 0.
fn block() -> Voxels {
    let mut cells = Vec::new();
    for x in -1..2 {
        for y in 0..2 {
            for z in -1..2 {
                cells.push(IVector::new(x, y, z));
            }
        }
    }
    Voxels::new(Vector::splat(1.0), &cells)
}

/// A level sheet of `cells` x `cells` squares, `size` wide, facing up.
fn sheet(cells: u32, size: Real, flags: TriMeshFlags) -> TriMesh {
    let n = cells + 1;
    let mut vertices = Vec::new();
    for i in 0..n {
        for k in 0..n {
            let at = |c: u32| (c as Real / cells as Real - 0.5) * size;
            vertices.push(Vector::new(at(i), 0.0, at(k)));
        }
    }
    let mut triangles = Vec::new();
    for i in 0..cells {
        for k in 0..cells {
            let a = i * n + k;
            triangles.push([a, a + 1, a + n]);
            triangles.push([a + 1, a + n + 1, a + n]);
        }
    }
    TriMesh::with_flags(vertices, triangles, flags).expect("the sheet builds")
}

/// Level ground at y = 0 in every form made of parts, its parts coarser than a voxel, and finer
/// where the ground fixes its internal edges (a shape's side meets an edge of finer ground that does
/// not, whichever shape it is).
fn grounds() -> Vec<(String, SharedShape)> {
    let mut out: Vec<(String, SharedShape)> = Vec::new();
    for cells in [1, 7, 48] {
        for (name, flags) in [
            ("mesh", TriMeshFlags::empty()),
            ("mesh with fixed edges", TriMeshFlags::FIX_INTERNAL_EDGES),
            ("deformable sheet", TriMeshFlags::DEFORMABLE),
        ] {
            if cells > 16 && flags != TriMeshFlags::FIX_INTERNAL_EDGES {
                continue;
            }
            out.push((
                format!("{name}, {cells} cells"),
                SharedShape::new(sheet(cells, 16.0, flags)),
            ));
        }
        for (name, flags) in [
            ("heightfield", HeightFieldFlags::empty()),
            (
                "heightfield with fixed edges",
                HeightFieldFlags::FIX_INTERNAL_EDGES,
            ),
        ] {
            if cells > 16 && flags != HeightFieldFlags::FIX_INTERNAL_EDGES {
                continue;
            }
            let n = cells as usize + 1;
            out.push((
                format!("{name}, {cells} cells"),
                SharedShape::new(HeightField::with_flags(
                    Array2::repeat(n, n, 0.0),
                    Vector::new(16.0, 1.0, 16.0),
                    flags,
                )),
            ));
        }
    }
    out.push((
        "compound".into(),
        SharedShape::new(Compound::new(vec![
            (
                Pose::translation(-4.0, -0.5, 0.0),
                SharedShape::cuboid(4.0, 0.5, 8.0),
            ),
            (
                Pose::translation(4.0, -0.5, 0.0),
                SharedShape::cuboid(4.0, 0.5, 8.0),
            ),
        ])),
    ));
    out
}

/// The contacts of `block` standing at `pose` in the frame of `ground`: each one's point on the
/// block in the ground's frame, the way the ground pushes the block, and the distance.
fn contacts(
    ground: &dyn Shape,
    block: &Voxels,
    pose: &Pose,
    ground_first: bool,
    manifolds: &mut Vec<ContactManifold<(), ()>>,
    workspace: &mut Option<parry3d::query::ContactManifoldsWorkspace>,
) -> Vec<(Vector, Vector, Real)> {
    let (pos12, shape1, shape2): (Pose, &dyn Shape, &dyn Shape) = if ground_first {
        (*pose, ground, block)
    } else {
        (pose.inverse(), block, ground)
    };
    DefaultQueryDispatcher
        .contact_manifolds(&pos12, shape1, shape2, PREDICTION, manifolds, workspace)
        .expect("the pair is supported");
    let mut out = Vec::new();
    for m in manifolds.iter() {
        let at = |pose: Option<Pose>| pose.unwrap_or(Pose::IDENTITY);
        let (sub1, sub2) = (
            at(m.subshape_pos1().copied()),
            at(m.subshape_pos2().copied()),
        );
        for p in &m.points {
            out.push(if ground_first {
                (
                    *pose * (sub2 * p.local_p2),
                    sub1.rotation * m.local_n1,
                    p.dist,
                )
            } else {
                (
                    *pose * (sub1 * p.local_p1),
                    sub2.rotation * m.local_n2,
                    p.dist,
                )
            });
        }
    }
    out
}

#[test]
fn a_block_of_voxels_rests_on_every_ground_made_of_parts() {
    let block = block();
    for (name, ground) in grounds() {
        for ground_first in [true, false] {
            let (mut manifolds, mut workspace) = (Vec::new(), None);
            // Over the ground within the prediction distance, at it, and a little way into it, each
            // twice, the second from the manifolds of the first.
            for height in [0.06, 0.06, 0.01, -0.03, -0.03, 0.04] {
                let pose = Pose::translation(0.37, height, -0.21);
                let found = contacts(
                    &*ground,
                    &block,
                    &pose,
                    ground_first,
                    &mut manifolds,
                    &mut workspace,
                );
                let case = format!("{name}, ground first {ground_first}, height {height}");
                assert!(!found.is_empty(), "{case}: no contact");
                let (mut low, mut high) = (Vector::splat(Real::MAX), Vector::splat(-Real::MAX));
                for (point, up, dist) in &found {
                    assert!(up.y > 0.999, "{case}: pushed along {up:?}");
                    assert!((dist - height).abs() < 1.0e-3, "{case}: {dist} away");
                    low = low.min(*point);
                    high = high.max(*point);
                }
                // The block stands on its whole underside, 3 m by 3 m.
                assert!(
                    high.x - low.x > 2.9 && high.z - low.z > 2.9,
                    "{case}: held from {low:?} to {high:?}"
                );
            }
            // Lifted off, it touches nothing.
            let pose = Pose::translation(0.37, 0.5, -0.21);
            let found = contacts(
                &*ground,
                &block,
                &pose,
                ground_first,
                &mut manifolds,
                &mut workspace,
            );
            assert!(
                found.is_empty(),
                "{name}: {} contacts in the air",
                found.len()
            );
        }
    }
}

#[test]
fn a_sheet_lies_on_a_floor_of_voxels() {
    let mut cells = Vec::new();
    for x in 0..12 {
        for z in 0..12 {
            cells.push(IVector::new(x, 0, z));
        }
    }
    let floor = Voxels::new(Vector::splat(1.0), &cells);
    let cloth = sheet(6, 1.0, TriMeshFlags::DEFORMABLE);
    for (x, z) in [(4.5, 4.5), (5.0, 5.0), (6.2, 3.9)] {
        for height in [0.08, 0.02, -0.02] {
            let (mut manifolds, mut workspace) = (Vec::<ContactManifold<(), ()>>::new(), None);
            let pose = Pose::translation(x, 1.0 + height, z);
            DefaultQueryDispatcher
                .contact_manifolds(
                    &pose,
                    &floor,
                    &cloth,
                    PREDICTION,
                    &mut manifolds,
                    &mut workspace,
                )
                .expect("the pair is supported");
            // Every corner of the sheet's grid is held up, whichever block it lies over.
            let mut held = vec![false; cloth.vertices().len()];
            for m in &manifolds {
                for p in &m.points {
                    assert!(m.local_n1.y > 0.999, "pushed along {:?}", m.local_n1);
                    assert!((p.dist - height).abs() < 1.0e-3, "{} away", p.dist);
                    for (k, v) in cloth.vertices().iter().enumerate() {
                        held[k] |= (p.local_p2 - *v).length() < 1.0e-3;
                    }
                }
            }
            assert!(
                held.iter().all(|h| *h),
                "at {x}, {z}, {height} over: {held:?}"
            );
        }
    }
}
