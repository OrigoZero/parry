use super::{Voxels, VoxelsChunk, VoxelsChunkHeader};
use crate::math::IVector;
use alloc::sync::Arc;

impl Voxels {
    // TODO: support a crate like get_size2 (will require support on nalgebra too)?
    /// An approximation of the memory usage (in bytes) for this struct plus
    /// the memory it allocates dynamically.
    pub fn total_memory_size(&self) -> usize {
        size_of::<Self>() + self.heap_memory_size()
    }

    /// An approximation of the memory dynamically-allocated by this struct.
    pub fn heap_memory_size(&self) -> usize {
        // NOTE: if a new field is added to `Self`, adjust this function result.
        let Self {
            chunk_bvh,
            chunk_headers,
            chunks,
            free_chunks,
            chunk_keys,
            full_chunk,
            moments: _,
            voxel_size: _,
        } = self;
        // The chunks filled and surrounded on all sides share one storage, and an unused slot
        // holds an empty one.
        let shared = |chunk: &&Arc<VoxelsChunk>| {
            full_chunk
                .as_ref()
                .is_some_and(|full| Arc::ptr_eq(full, chunk))
        };
        let own = chunks.iter().filter(|chunk| !shared(chunk)).count();
        chunks.capacity() * size_of::<Arc<VoxelsChunk>>()
            + (own + full_chunk.is_some() as usize) * size_of::<VoxelsChunk>()
            + free_chunks.capacity() * size_of::<usize>()
            + chunk_keys.capacity() * size_of::<IVector>()
            + chunk_headers.capacity() * (size_of::<VoxelsChunkHeader>() + size_of::<IVector>())
            + chunk_bvh.heap_memory_size()
    }
}
