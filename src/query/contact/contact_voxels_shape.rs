use crate::bounding_volume::BoundingVolume;
use crate::math::{Pose, Real};
use crate::query::{Contact, QueryDispatcher};
use crate::shape::{Cuboid, Shape, Voxels};

/// Best contact between a voxels shape and any other shape: the deepest one any single voxel
/// makes with it.
pub fn contact_voxels_shape<D: ?Sized + QueryDispatcher>(
    dispatcher: &D,
    pos12: &Pose,
    voxels1: &Voxels,
    shape2: &dyn Shape,
    prediction: Real,
) -> Option<Contact> {
    let aabb2_1 = shape2.compute_aabb(pos12).loosened(prediction);
    let within = voxels1.local_aabb().intersection(&aabb2_1)?;
    let cuboid1 = Cuboid::new(voxels1.voxel_size() / 2.0);
    let mut best: Option<Contact> = None;

    for vox1 in voxels1.voxels_intersecting_local_aabb(&within) {
        let at = Pose::from_translation(vox1.center);
        let pose = Pose::from_translation(-vox1.center) * pos12;
        if let Ok(Some(mut contact)) = dispatcher.contact(&pose, &cuboid1, shape2, prediction) {
            if best.is_none_or(|best| contact.dist < best.dist) {
                contact.transform1_by_mut(&at);
                contact.subshape1 = vox1.linear_id.flat_id() as u32;
                best = Some(contact);
            }
        }
    }

    best
}

/// Best contact between a shape and a voxels shape.
pub fn contact_shape_voxels<D: ?Sized + QueryDispatcher>(
    dispatcher: &D,
    pos12: &Pose,
    shape1: &dyn Shape,
    voxels2: &Voxels,
    prediction: Real,
) -> Option<Contact> {
    contact_voxels_shape(dispatcher, &pos12.inverse(), voxels2, shape1, prediction)
        .map(|contact| contact.flipped())
}
