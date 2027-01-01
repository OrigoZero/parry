use super::voxels_chunk::{VoxelsChunk, VoxelsChunkHeader};
use super::{VoxelsMoments, INTERIOR_FACE_MASK};
use crate::bounding_volume::Aabb;
use crate::math::{ivect_to_vect, IVector, IVectorExt, Int, Vector, DIM};
use crate::partitioning::{Bvh, BvhBuildStrategy};
use crate::shape::{VoxelState, Voxels};
use crate::utils::hashmap::{Entry, HashMap};
use alloc::{sync::Arc, vec::Vec};

const DIM_LEN: usize = VoxelsChunk::VOXELS_PER_CHUNK_DIM;
const WORDS: usize = VoxelsChunk::VOXELS_PER_CHUNK / 64;
const FULL: VoxelsChunkCells = VoxelsChunkCells([u64::MAX; WORDS]);

/// Which voxels of one storage chunk of a [`Voxels`] shape are filled, one bit per voxel.
///
/// A chunk spans [`Self::DIM`] voxels along every axis, and the chunk of key `k` holds the
/// voxels from `k * DIM` up. The bit of a voxel is its position within the chunk linearized
/// along x, then y, then z, counted from the lowest bit of the first word.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VoxelsChunkCells(pub [u64; WORDS]);

impl Default for VoxelsChunkCells {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// The cells of a chunk whose coordinate along axis `k` is `at`.
const fn layer(k: usize, at: usize) -> VoxelsChunkCells {
    let stride = DIM_LEN.pow(k as u32);
    let mut words = [0; WORDS];
    let mut i = 0;
    while i < VoxelsChunk::VOXELS_PER_CHUNK {
        if (i / stride) % DIM_LEN == at {
            words[i / 64] |= 1 << (i % 64);
        }
        i += 1;
    }
    VoxelsChunkCells(words)
}

const LOW_FACES: [VoxelsChunkCells; 3] = [layer(0, 0), layer(1, 0), layer(2, 0)];

/// The layers of a chunk along each axis, lowest first.
const LAYERS: [[VoxelsChunkCells; DIM_LEN]; DIM] = {
    let mut layers = [[VoxelsChunkCells::EMPTY; DIM_LEN]; DIM];
    let mut i = 0;
    while i < DIM * DIM_LEN {
        layers[i / DIM_LEN][i % DIM_LEN] = layer(i / DIM_LEN, i % DIM_LEN);
        i += 1;
    }
    layers
};

impl VoxelsChunkCells {
    /// The number of voxels a chunk spans along each axis.
    pub const DIM: usize = DIM_LEN;
    /// A chunk with no filled voxel.
    pub const EMPTY: Self = Self([0; WORDS]);

    /// Whether no voxel is filled.
    pub fn is_empty(&self) -> bool {
        *self == Self::EMPTY
    }

    /// The number of filled voxels.
    pub fn count(&self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }

    fn zip(self, other: Self, f: impl Fn(u64, u64) -> u64) -> Self {
        let mut out = self;
        for (a, b) in out.0.iter_mut().zip(other.0) {
            *a = f(*a, b);
        }
        out
    }

    fn and(self, other: Self) -> Self {
        self.zip(other, |a, b| a & b)
    }

    fn or(self, other: Self) -> Self {
        self.zip(other, |a, b| a | b)
    }

    /// Every cell moved `by` places up the linearization.
    fn shifted_up(self, by: usize) -> Self {
        let (words, bits) = (by / 64, by % 64);
        let mut out = Self::EMPTY;
        for i in words..WORDS {
            out.0[i] = self.0[i - words] << bits;
            if bits != 0 && i > words {
                out.0[i] |= self.0[i - words - 1] >> (64 - bits);
            }
        }
        out
    }

    /// Every cell moved `by` places down the linearization.
    fn shifted_down(self, by: usize) -> Self {
        let (words, bits) = (by / 64, by % 64);
        let mut out = Self::EMPTY;
        for i in 0..WORDS - words {
            out.0[i] = self.0[i + words] >> bits;
            if bits != 0 && i + words + 1 < WORDS {
                out.0[i] |= self.0[i + words + 1] << (64 - bits);
            }
        }
        out
    }

    /// The cells whose next voxel along axis `k` is filled, `next` being the chunk that
    /// follows this one along that axis.
    fn with_next(self, k: usize, next: Self) -> Self {
        let stride = DIM_LEN.pow(k as u32);
        let high_face = LOW_FACES[k].shifted_up((DIM_LEN - 1) * stride);
        self.shifted_down(stride)
            .zip(high_face, |a, b| a & !b)
            .or(next.and(LOW_FACES[k]).shifted_up((DIM_LEN - 1) * stride))
    }

    /// The cells whose previous voxel along axis `k` is filled, `prev` being the chunk that
    /// precedes this one along that axis.
    fn with_prev(self, k: usize, prev: Self) -> Self {
        let stride = DIM_LEN.pow(k as u32);
        let high_face = LOW_FACES[k].shifted_up((DIM_LEN - 1) * stride);
        self.shifted_up(stride)
            .zip(LOW_FACES[k], |a, b| a & !b)
            .or(prev.and(high_face).shifted_down((DIM_LEN - 1) * stride))
    }

    pub(super) fn for_each(self, mut f: impl FnMut(usize)) {
        for (i, mut word) in self.0.into_iter().enumerate() {
            while word != 0 {
                f(i * 64 + word.trailing_zeros() as usize);
                word &= word - 1;
            }
        }
    }

    /// The box of the filled voxels of the chunk `chunk_key`, which fills at least one.
    fn aabb(self, chunk_key: IVector, voxel_size: Vector) -> Aabb {
        let [mut mins, mut maxs] = VoxelsChunk::keys_bounds(&chunk_key);
        for (k, layers) in LAYERS.iter().enumerate() {
            let filled = |layer: &VoxelsChunkCells| !self.and(*layer).is_empty();
            let low = layers.iter().position(filled).unwrap_or(0);
            let high = layers.iter().rposition(filled).unwrap_or(DIM_LEN - 1);
            maxs.ivset(k, mins.ivget(k) + high as Int + 1);
            mins.ivset(k, mins.ivget(k) + low as Int);
        }
        Aabb::new(
            ivect_to_vect(mins) * voxel_size,
            ivect_to_vect(maxs) * voxel_size,
        )
    }

    /// The cells `states` holds filled.
    pub(super) fn of_states(states: &[VoxelState; VoxelsChunk::VOXELS_PER_CHUNK]) -> Self {
        let mut out = Self::EMPTY;
        for (word, states) in out.0.iter_mut().zip(states.chunks_exact(64)) {
            for (i, state) in states.iter().enumerate() {
                *word |= (!state.is_empty() as u64) << i;
            }
        }
        out
    }

    /// The state of every voxel of the chunk, `around[k]` being the chunks that precede and
    /// follow it along axis `k`.
    fn states(self, around: [[Self; 2]; DIM]) -> [VoxelState; VoxelsChunk::VOXELS_PER_CHUNK] {
        let mut faces = [Self::EMPTY; 2 * DIM];
        for (k, [prev, next]) in around.into_iter().enumerate() {
            faces[k * 2] = self.with_next(k, next);
            faces[k * 2 + 1] = self.with_prev(k, prev);
        }
        let mut states = [VoxelState::EMPTY; VoxelsChunk::VOXELS_PER_CHUNK];
        self.for_each(|i| {
            let mut bits = 0;
            for (face, cells) in faces.iter().enumerate() {
                bits |= ((cells.0[i / 64] >> (i % 64)) as u8 & 1) << face;
            }
            states[i] = VoxelState::new(bits);
        });
        states
    }
}

fn beside(key: IVector, k: usize, by: Int) -> IVector {
    let mut key = key;
    key.ivset(k, key.ivget(k) + by);
    key
}

impl Voxels {
    /// The key of the storage chunk that holds the voxel `voxel` (see [`VoxelsChunkCells`]).
    pub fn chunk_key(voxel: IVector) -> IVector {
        Self::chunk_key_and_id_in_chunk(voxel).0
    }

    /// Builds a voxel shape from whole storage chunks, each with the cells it fills.
    ///
    /// Cells of a chunk named more than once are all filled. This costs one pass over the
    /// chunks given, and no work per voxel for the chunks filled on every side.
    pub fn from_chunks(
        voxel_size: Vector,
        chunks: impl IntoIterator<Item = (IVector, VoxelsChunkCells)>,
    ) -> Self {
        let mut ids: HashMap<IVector, VoxelsChunkHeader> = HashMap::default();
        let mut keys = Vec::new();
        let mut cells: Vec<VoxelsChunkCells> = Vec::new();
        for (key, filled) in chunks {
            if filled.is_empty() {
                continue;
            }
            let id = ids
                .entry(key)
                .or_insert_with(|| {
                    keys.push(key);
                    cells.push(VoxelsChunkCells::EMPTY);
                    VoxelsChunkHeader {
                        id: cells.len() - 1,
                        len: 0,
                    }
                })
                .id;
            cells[id] = cells[id].or(filled);
        }

        let cells_of = |ids: &HashMap<IVector, VoxelsChunkHeader>, key: IVector| {
            ids.get(&key)
                .map_or(VoxelsChunkCells::EMPTY, |h| cells[h.id])
        };
        let mut full_chunk = None;
        let mut states = Vec::with_capacity(cells.len());
        for (key, filled) in keys.iter().zip(&cells) {
            let around =
                core::array::from_fn(|k| [-1, 1].map(|by| cells_of(&ids, beside(*key, k, by))));
            states.push(Self::chunk_of(&mut full_chunk, *filled, around));
        }
        let mut moments = VoxelsMoments::default();
        for (key, filled) in keys.iter().zip(&cells) {
            moments.add_cells(*key, *filled, true);
            if let Some(header) = ids.get_mut(key) {
                header.len = filled.count();
            }
        }

        let chunk_bvh = Bvh::from_iter(
            BvhBuildStrategy::Ploc,
            keys.iter()
                .enumerate()
                .map(|(id, key)| (id, cells[id].aabb(*key, voxel_size))),
        );
        Self {
            chunk_bvh,
            chunk_headers: ids,
            chunk_keys: keys,
            chunks: states,
            free_chunks: Vec::new(),
            full_chunk,
            moments,
            voxel_size,
        }
    }

    /// The keys of the storage chunks that hold this shape's voxels, each once, in no set order.
    ///
    /// With [`Self::chunk_cells`], the whole shape is read a chunk at a time.
    pub fn chunk_keys(&self) -> impl Iterator<Item = IVector> + '_ {
        self.chunk_headers.keys().copied()
    }

    /// The cells of the storage chunk `chunk_key` this shape fills.
    pub fn chunk_cells(&self, chunk_key: IVector) -> VoxelsChunkCells {
        self.chunk_headers
            .get(&chunk_key)
            .map_or(VoxelsChunkCells::EMPTY, |header| {
                VoxelsChunkCells::of_states(&self.chunks[header.id].states)
            })
    }

    /// Replaces the cells the storage chunk `chunk_key` fills, in place, and brings the
    /// neighborhood of every voxel in it and around it in line.
    ///
    /// Returns whether any voxel changed. The cost is that of one chunk, whatever the size of
    /// the shape and however many of the chunk's voxels change.
    pub fn set_chunk_cells(&mut self, chunk_key: IVector, filled: VoxelsChunkCells) -> bool {
        let before = self.chunk_cells(chunk_key);
        if before == filled {
            return false;
        }

        let around =
            core::array::from_fn(|k| [-1, 1].map(|by| self.chunk_cells(beside(chunk_key, k, by))));
        let changed = before.zip(filled, |a, b| a ^ b);
        self.moments.add_cells(chunk_key, changed.and(filled), true);
        self.moments
            .add_cells(chunk_key, changed.and(before), false);
        for k in 0..DIM {
            let stride = DIM_LEN.pow(k as u32);
            let across = (DIM_LEN - 1) * stride;
            // The voxels of the previous chunk see this one's low face as their next voxel, and
            // the voxels of the next chunk see its high face as their previous one.
            let from_prev = |cells: VoxelsChunkCells| cells.and(LOW_FACES[k]).shifted_up(across);
            let from_next = |cells: VoxelsChunkCells| cells.shifted_down(across).and(LOW_FACES[k]);
            self.set_neighbor_bit(
                beside(chunk_key, k, -1),
                1 << (k * 2),
                from_prev(changed),
                from_prev(filled),
            );
            self.set_neighbor_bit(
                beside(chunk_key, k, 1),
                1 << (k * 2 + 1),
                from_next(changed),
                from_next(filled),
            );
        }

        if filled.is_empty() {
            self.remove_chunk(chunk_key);
            return true;
        }

        let chunk = Self::chunk_of(&mut self.full_chunk, filled, around);
        let len = filled.count();
        let chunk_id;
        match self.chunk_headers.entry(chunk_key) {
            Entry::Occupied(mut entry) => {
                let header = entry.get_mut();
                header.len = len;
                self.chunks[header.id] = chunk;
                chunk_id = header.id;
            }
            Entry::Vacant(entry) => {
                let id = self.free_chunks.pop().unwrap_or(self.chunks.len());
                if id == self.chunks.len() {
                    self.chunks.push(chunk);
                    self.chunk_keys.push(chunk_key);
                } else {
                    self.chunks[id] = chunk;
                    self.chunk_keys[id] = chunk_key;
                }
                let _ = entry.insert(VoxelsChunkHeader { id, len });
                chunk_id = id;
            }
        }
        self.bound_chunk(chunk_key, chunk_id, filled);
        true
    }

    /// Brings the bounds the hierarchy of storage chunks holds of the chunk `chunk_key`, stored
    /// at `id`, to those of the cells `filled` it fills.
    pub(super) fn bound_chunk(&mut self, chunk_key: IVector, id: usize, filled: VoxelsChunkCells) {
        let aabb = filled.aabb(chunk_key, self.voxel_size);
        let held = self.chunk_bvh.leaf_node(id as u32).map(|leaf| leaf.aabb());
        if held != Some(aabb) {
            self.chunk_bvh.insert(aabb, id as u32);
        }
    }

    /// The storage of a chunk that fills `filled`: the one chunk every chunk buried on all
    /// sides shares, or one of its own.
    fn chunk_of(
        full_chunk: &mut Option<Arc<VoxelsChunk>>,
        filled: VoxelsChunkCells,
        around: [[VoxelsChunkCells; 2]; DIM],
    ) -> Arc<VoxelsChunk> {
        let buried = filled == FULL
            && around.iter().enumerate().all(|(k, [prev, next])| {
                let across = (DIM_LEN - 1) * DIM_LEN.pow(k as u32);
                let low = LOW_FACES[k];
                prev.shifted_down(across).and(low) == low && next.and(low) == low
            });
        if buried {
            return full_chunk
                .get_or_insert_with(|| {
                    Arc::new(VoxelsChunk {
                        states: [VoxelState::new(INTERIOR_FACE_MASK);
                            VoxelsChunk::VOXELS_PER_CHUNK],
                    })
                })
                .clone();
        }
        Arc::new(VoxelsChunk {
            states: filled.states(around),
        })
    }

    /// Sets the neighbor bit `face` of the filled voxels of chunk `chunk_key` among `cells` to
    /// what `on` holds for them.
    fn set_neighbor_bit(
        &mut self,
        chunk_key: IVector,
        face: u8,
        cells: VoxelsChunkCells,
        on: VoxelsChunkCells,
    ) {
        if cells.is_empty() {
            return;
        }
        let Some(header) = self.chunk_headers.get(&chunk_key) else {
            return;
        };
        let chunk = &mut self.chunks[header.id];
        let filled = cells.and(VoxelsChunkCells::of_states(&chunk.states));
        if filled.is_empty() {
            return;
        }
        let states = &mut Arc::make_mut(chunk).states;
        filled.for_each(|i| {
            if on.0[i / 64] >> (i % 64) & 1 != 0 {
                states[i].0 |= face;
            } else {
                states[i].0 &= !face;
            }
        });
    }

    /// Frees the storage chunk `chunk_key`.
    pub(super) fn remove_chunk(&mut self, chunk_key: IVector) {
        #[cfg(feature = "enhanced-determinism")]
        let removed = self.chunk_headers.swap_remove(&chunk_key);
        #[cfg(not(feature = "enhanced-determinism"))]
        let removed = self.chunk_headers.remove(&chunk_key);

        if let Some(header) = removed {
            self.chunk_bvh.remove(header.id as u32);
            self.free_chunks.push(header.id);
            self.chunk_keys[header.id] = VoxelsChunk::INVALID_CHUNK_KEY;
            self.chunks[header.id] = Arc::default();
        }
    }
}
