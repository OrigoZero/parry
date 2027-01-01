use super::{VoxelsChunk, VoxelsChunkCells};
use crate::math::{IVector, IVectorExt, Int, Real, Vector, VectorExt, DIM};

/// How many voxels a [`Voxels`](crate::shape::Voxels) shape fills and how they are spread, kept
/// as its voxels are filled and emptied, so its mass properties cost the same whatever its size.
///
/// The sums are over the grid coordinates of the filled voxels, in integers: a voxel filled and
/// emptied again leaves them as they were.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde-serialize", derive(Serialize, Deserialize))]
pub(crate) struct VoxelsMoments {
    count: i64,
    /// The sum of each coordinate.
    first: [i64; DIM],
    /// The sum of the product of each pair of coordinates.
    second: [[i128; DIM]; DIM],
}

impl VoxelsMoments {
    /// Counts the voxel `key` in where `filled`, and out otherwise.
    pub(super) fn add_voxel(&mut self, key: IVector, filled: bool) {
        let sign = if filled { 1 } else { -1 };
        self.count += sign;
        for a in 0..DIM {
            let x = key.ivget(a) as i64 * sign;
            self.first[a] += x;
            for b in 0..DIM {
                self.second[a][b] += x as i128 * key.ivget(b) as i128;
            }
        }
    }

    /// Counts the voxels `cells` of chunk `chunk_key` in where `filled`, and out otherwise.
    pub(super) fn add_cells(&mut self, chunk_key: IVector, cells: VoxelsChunkCells, filled: bool) {
        let mut local = [0i64; DIM];
        let mut products = [[0i64; DIM]; DIM];
        cells.for_each(|i| {
            let at = VoxelsChunk::voxel_key_at_id(IVector::splat(0), i as u32);
            for a in 0..DIM {
                local[a] += at.ivget(a) as i64;
                for b in 0..DIM {
                    products[a][b] += (at.ivget(a) * at.ivget(b)) as i64;
                }
            }
        });

        let sign = if filled { 1 } else { -1 };
        let count = cells.count() as i64;
        let base = chunk_key * VoxelsChunk::VOXELS_PER_CHUNK_DIM as Int;
        self.count += sign * count;
        for a in 0..DIM {
            let base_a = base.ivget(a) as i64;
            self.first[a] += sign * (local[a] + count * base_a);
            for b in 0..DIM {
                let base_b = base.ivget(b) as i64;
                let sum = products[a][b] as i128
                    + base_a as i128 * local[b] as i128
                    + base_b as i128 * local[a] as i128
                    + count as i128 * base_a as i128 * base_b as i128;
                self.second[a][b] += sign as i128 * sum;
            }
        }
    }

    /// The number of filled voxels.
    pub(crate) fn count(&self) -> usize {
        self.count as usize
    }

    /// The mean center of the filled voxels, for voxels of size `voxel_size`.
    pub(crate) fn mean(&self, voxel_size: Vector) -> Vector {
        let mut mean = Vector::ZERO;
        for a in 0..DIM {
            let at = self.first[a] as f64 / self.count as f64 + 0.5;
            mean.vset(a, at as Real * voxel_size.vget(a));
        }
        mean
    }

    /// The sum over the filled voxels of the product of their coordinates `a` and `b` from the
    /// mean center, for voxels of size `voxel_size`.
    pub(crate) fn spread(&self, voxel_size: Vector, a: usize, b: usize) -> Real {
        let scaled =
            self.count as i128 * self.second[a][b] - self.first[a] as i128 * self.first[b] as i128;
        (scaled as f64 / self.count as f64) as Real * voxel_size.vget(a) * voxel_size.vget(b)
    }
}
