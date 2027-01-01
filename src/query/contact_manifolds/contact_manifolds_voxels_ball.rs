use crate::bounding_volume::BoundingVolume;
use crate::math::{Pose, Real, Vector, VectorExt};
use crate::query::{ContactManifold, PointQuery, TrackedContact};
use crate::shape::{
    Ball, Cuboid, OctantPattern, PackedFeatureId, Shape, VoxelState, VoxelType, Voxels,
};
use crate::utils::COS_1_DEGREES;
use alloc::vec::Vec;
use smallvec::SmallVec;

/// Computes the contact manifold between a convex shape and a ball, both represented as a `Shape` trait-object.
pub fn contact_manifolds_voxels_ball_shapes<ManifoldData, ContactData>(
    pos12: &Pose,
    shape1: &dyn Shape,
    shape2: &dyn Shape,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
) where
    ManifoldData: Default,
    ContactData: Default + Copy,
{
    if let (Some(voxels1), Some(ball2)) = (shape1.as_voxels(), shape2.as_ball()) {
        contact_manifolds_voxels_ball(pos12, voxels1, ball2, prediction, manifolds, false);
    } else if let (Some(ball1), Some(voxels2)) = (shape1.as_ball(), shape2.as_voxels()) {
        contact_manifolds_voxels_ball(
            &pos12.inverse(),
            voxels2,
            ball1,
            prediction,
            manifolds,
            true,
        );
    }
}

/// Computes the contact manifold between a convex shape and a ball.
pub fn contact_manifolds_voxels_ball<'a, ManifoldData, ContactData>(
    pos12: &Pose,
    voxels1: &'a Voxels,
    ball2: &'a Ball,
    prediction: Real,
    manifolds: &mut Vec<ContactManifold<ManifoldData, ContactData>>,
    flipped: bool,
) where
    ManifoldData: Default,
    ContactData: Default + Copy,
{
    // TODO: don’t generate one manifold per voxel.
    // The manifolds of the previous call are written over in order, so a ball that touches as
    // many voxels as before keeps its manifolds, with what the caller stored in them.
    let mut old = OldContacts::of(manifolds, flipped);
    let mut found = 0;

    let radius2 = ball2.radius;
    let center2 = Vector::ZERO; // The ball’s center.
    let radius1 = voxels1.voxel_size() / 2.0;

    // FIXME: optimize this.
    let aabb1 = voxels1.local_aabb().loosened(prediction / 2.0);
    let aabb2 = ball2.aabb(pos12).loosened(prediction / 2.0);
    if let Some(aabb_intersection) = aabb1.intersection(&aabb2) {
        for vox1 in voxels1.voxels_intersecting_local_aabb(&aabb_intersection) {
            match vox1.state.voxel_type() {
                #[cfg(feature = "dim2")]
                VoxelType::Vertex | VoxelType::Face => { /* Ok */ }
                #[cfg(feature = "dim3")]
                VoxelType::Vertex | VoxelType::Edge | VoxelType::Face => { /* Ok */ }
                _ => continue,
            }

            let Some((local_n1, local_n2, mut contact)) = detect_hit_voxel_ball(
                *pos12,
                vox1.center,
                radius1,
                vox1.state,
                center2,
                radius2,
                prediction,
            ) else {
                continue;
            };

            let vid = vox1.linear_id.flat_id() as u32;
            contact.data = old.take(vid, local_n1);
            if found == manifolds.len() {
                manifolds.push(ContactManifold::new());
            }
            let manifold = &mut manifolds[found];
            found += 1;

            manifold.points.clear();
            if flipped {
                contact = TrackedContact {
                    local_p1: contact.local_p2,
                    local_p2: contact.local_p1,
                    ..contact
                };
                manifold.local_n1 = local_n2;
                manifold.local_n2 = local_n1;
                (manifold.subshape1, manifold.subshape2) = (0, vid);
            } else {
                manifold.local_n1 = local_n1;
                manifold.local_n2 = local_n2;
                (manifold.subshape1, manifold.subshape2) = (vid, 0);
            }
            manifold.points.push(contact);
        }
    }

    manifolds.truncate(found);
}

/// The data of the contacts a ball had with the voxels at the previous call: for each, the voxel
/// it was with, its normal on the voxels' side and its data, until a new contact takes it.
struct OldContacts<ContactData>(SmallVec<[(u32, Vector, ContactData); 4]>);

impl<ContactData: Default + Copy> OldContacts<ContactData> {
    fn of<ManifoldData>(
        manifolds: &[ContactManifold<ManifoldData, ContactData>],
        flipped: bool,
    ) -> Self {
        let contacts = manifolds.iter().filter_map(|manifold| {
            let data = manifold.points.first()?.data;
            Some(if flipped {
                (manifold.subshape2, manifold.local_n2, data)
            } else {
                (manifold.subshape1, manifold.local_n1, data)
            })
        });
        Self(contacts.collect())
    }

    /// The data a contact with the voxel `vid` along `normal` goes on with: that of the contact
    /// it had with the same voxel, else that of one along the same normal, which is the contact a
    /// ball rolling over a flat run of voxels carries from one to the next.
    fn take(&mut self, vid: u32, normal: Vector) -> ContactData {
        let same_normal = |old: &(u32, Vector, ContactData)| old.1.dot(normal) > COS_1_DEGREES;
        let old = self
            .0
            .iter()
            .position(|old| old.0 == vid)
            .or_else(|| self.0.iter().position(same_normal));
        old.map_or_else(ContactData::default, |i| self.0.swap_remove(i).2)
    }
}

/// The contact of a ball with one voxel, its first point and normal on the voxel's side.
fn detect_hit_voxel_ball<ContactData: Default + Copy>(
    pos12: Pose,
    center1: Vector,
    radius1: Vector,
    data1: VoxelState,
    center2: Vector,
    radius2: Real,
    prediction: Real,
) -> Option<(Vector, Vector, TrackedContact<ContactData>)> {
    let center2_1 = pos12 * center2;
    let (local_n1, dist_to_voxel) =
        project_point_on_pseudo_cube(center1, radius1, data1.octant_mask(), center2_1)?;
    let dist = dist_to_voxel - radius2;
    if dist > prediction {
        return None;
    }

    let local_n2 = pos12.rotation.inverse() * -local_n1;
    let local_p1 = center2_1 - local_n1 * dist_to_voxel;
    let local_p2 = center2 + local_n2 * radius2;
    let contact = TrackedContact::new(
        local_p1,
        local_p2,
        PackedFeatureId::UNKNOWN,
        PackedFeatureId::UNKNOWN,
        dist,
    );
    Some((local_n1, local_n2, contact))
}

pub fn project_point_on_pseudo_cube(
    voxel_center: Vector,
    voxel_radius: Vector,
    voxel_mask: u32,
    point: Vector,
) -> Option<(Vector, Real)> {
    let dpos = point - voxel_center;

    // This maps our easy-to map octant_key, to the vertex key as
    // used by the Aabb::FACES_VERTEX_IDS and Aabb::EDGES_VERTEX_IDS
    // arrays. Could we find a way to avoid this map by computing the
    // correct key right away?
    //
    // NOTE: in 2D the array is [0, 1, 3, 2] which matches the one in 3D.
    const AABB_OCTANT_KEYS: [u32; 8] = [0, 1, 3, 2, 4, 5, 7, 6];
    #[cfg(feature = "dim2")]
    let octant_key = ((dpos.x >= 0.0) as usize) | (((dpos.y >= 0.0) as usize) << 1);
    #[cfg(feature = "dim3")]
    let octant_key = ((dpos.x >= 0.0) as usize)
        | (((dpos.y >= 0.0) as usize) << 1)
        | (((dpos.z >= 0.0) as usize) << 2);
    let aabb_octant_key = AABB_OCTANT_KEYS[octant_key];
    let dpos_signs = dpos.map(|x| x.signum());
    let unit_dpos = dpos.abs() / voxel_radius; // Project the point in "local unit octant space".

    // Extract the feature pattern specific to the selected octant.
    let pattern = (voxel_mask >> (aabb_octant_key * 3)) & 0b0111;

    let unit_result = match pattern {
        OctantPattern::INTERIOR => None,
        OctantPattern::VERTEX => {
            // PERF: inline the projection on cuboid to improve performances further.
            //       In particular we already know on what octant we are to compute the
            //       collision.
            let cuboid = Cuboid::new(Vector::splat(1.0));
            let unit_dpos_pt = unit_dpos;
            let proj = cuboid.project_local_point(unit_dpos_pt, false);
            let normal = unit_dpos_pt - proj.point;
            let (normal, dist) = normal.normalize_and_length();
            (dist != 0.0).then_some((normal, dist))
        }
        #[cfg(feature = "dim3")]
        OctantPattern::EDGE_X | OctantPattern::EDGE_Y | OctantPattern::EDGE_Z => {
            let cuboid = Cuboid::new(Vector::splat(1.0));
            let unit_dpos_pt = unit_dpos;
            let proj = cuboid.project_local_point(unit_dpos_pt, false);
            let normal = unit_dpos_pt - proj.point;
            let (normal, dist) = normal.normalize_and_length();
            (dist != 0.0).then_some((normal, dist))
        }
        #[cfg(feature = "dim2")]
        OctantPattern::FACE_X | OctantPattern::FACE_Y => {
            let i1 = pattern as usize - OctantPattern::FACE_X as usize;
            let i2 = (i1 + 1) % 2;

            if unit_dpos.vget(i2) > 1.0 || unit_dpos.vget(i2) < 0.0 {
                None
            } else {
                let dist = unit_dpos.vget(i1) - 1.0; // Subtract 1 to get the distance wrt. the boundary of the unit voxel.
                Some((Vector::ith(i1, 1.0), dist))
            }
        }
        #[cfg(feature = "dim3")]
        OctantPattern::FACE_X | OctantPattern::FACE_Y | OctantPattern::FACE_Z => {
            let i1 = pattern as usize - OctantPattern::FACE_X as usize;
            let i2 = (i1 + 1) % 3;
            let i3 = (i1 + 2) % 3;

            if unit_dpos.vget(i2) > 1.0
                || unit_dpos.vget(i2) < 0.0
                || unit_dpos.vget(i3) > 1.0
                || unit_dpos.vget(i3) < 0.0
            {
                None
            } else {
                let dist = unit_dpos.vget(i1) - 1.0; // Subtract 1 to get the distance wrt. the boundary of the unit voxel.
                Some((Vector::ith(i1, 1.0), dist))
            }
        }
        _ => unreachable!(),
    };

    unit_result.map(|(n, d)| {
        let scaled_n = n * (dpos_signs) * (voxel_radius);
        let (n, scaled_d) = scaled_n.normalize_and_length();
        (n, d * scaled_d)
    })
}
