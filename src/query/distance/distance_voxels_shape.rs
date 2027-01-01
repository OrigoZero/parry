use crate::bounding_volume::Aabb;
use crate::math::{Pose, Real};
use crate::partitioning::BvhNode;
use crate::query::{QueryDispatcher, ShapeDistance};
use crate::shape::{Cuboid, Shape, VoxelType, Voxels};

/// Smallest distance between a voxels shape and any other shape.
///
/// This is zero where they overlap, including a shape that lies wholly among interior voxels.
pub fn distance_voxels_shape<D: ?Sized + QueryDispatcher>(
    dispatcher: &D,
    pos12: &Pose,
    voxels1: &Voxels,
    shape2: &dyn Shape,
) -> ShapeDistance {
    let aabb2_1 = shape2.compute_aabb(pos12);
    let (shift, margin) = (-aabb2_1.center(), aabb2_1.half_extents());
    let gap = |mins, maxs| {
        Aabb {
            mins: mins + shift - margin,
            maxs: maxs + shift + margin,
        }
        .distance_to_origin()
    };
    let cuboid1 = Cuboid::new(voxels1.voxel_size() / 2.0);

    voxels1
        .chunk_bvh()
        .find_best(
            Real::MAX,
            |node: &BvhNode, _| gap(node.mins(), node.maxs()),
            |chunk_id, best_so_far| {
                let mut best: Option<ShapeDistance> = None;
                for vox1 in voxels1.chunk_ref(chunk_id).voxels() {
                    let limit = best.map_or(best_so_far, |best| best.distance);
                    let aabb1 = voxels1.voxel_aabb(vox1.grid_coords);
                    let lower_bound = gap(aabb1.mins, aabb1.maxs);
                    // An interior voxel is nearest only to what reaches inside it.
                    if lower_bound >= limit
                        || (lower_bound > 0.0 && vox1.state.voxel_type() == VoxelType::Interior)
                    {
                        continue;
                    }
                    let pose = Pose::from_translation(-vox1.center) * pos12;
                    if let Ok(mut found) = dispatcher.distance(&pose, &cuboid1, shape2) {
                        if best.is_none_or(|best| found.distance < best.distance) {
                            found.subshape1 = vox1.linear_id.flat_id() as u32;
                            best = Some(found);
                        }
                    }
                }
                best
            },
        )
        .map_or(ShapeDistance::new(Real::MAX), |(_, found)| found)
}

/// Smallest distance between a shape and a voxels shape.
pub fn distance_shape_voxels<D: ?Sized + QueryDispatcher>(
    dispatcher: &D,
    pos12: &Pose,
    shape1: &dyn Shape,
    voxels2: &Voxels,
) -> ShapeDistance {
    distance_voxels_shape(dispatcher, &pos12.inverse(), voxels2, shape1).swapped()
}
