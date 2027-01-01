use crate::bounding_volume::Aabb;
use crate::math::{Pose, Vector};
use crate::shape::Voxels;

impl Voxels {
    /// Computes the world-space Aabb of this set of voxels, transformed by `pos`.
    #[inline]
    pub fn aabb(&self, pos: &Pose) -> Aabb {
        self.local_aabb().transform_by(pos)
    }

    /// Computes the local-space Aabb of this set of voxels: the box of the filled ones, or the
    /// origin where there is none.
    #[inline]
    pub fn local_aabb(&self) -> Aabb {
        if self.chunk_bvh().is_empty() {
            return Aabb::new(Vector::ZERO, Vector::ZERO);
        }
        self.chunk_bvh().root_aabb()
    }
}
