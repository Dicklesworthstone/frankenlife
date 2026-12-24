//! Host-side shard indexing and staging limits for parallel controller placement.

/// A topology's arena shard keys, mapped to contiguous indices in the batch's
/// shard list. Ordinary arena slots get a direct lookup. Sparse 64-bit keys use
/// sorted pairs so memory depends on resident shards, even for very high slots.
pub(super) struct ShardIndex {
    dense: Vec<usize>,
    sparse: Vec<(u64, usize)>,
}

impl ShardIndex {
    pub(super) fn new(
        topology: usize,
        dense: impl Iterator<Item = bool>,
        sparse: impl Iterator<Item = u64>,
        active: &mut Vec<(usize, u64)>,
    ) -> Self {
        let dense = dense
            .enumerate()
            .map(|(key, occupied)| {
                if occupied {
                    let id = active.len();
                    active.push((topology, key as u64));
                    id
                } else {
                    usize::MAX
                }
            })
            .collect();
        let mut sparse: Vec<_> = sparse.map(|key| (key, 0)).collect();
        sparse.sort_unstable_by_key(|&(key, _)| key);
        for (key, id) in &mut sparse {
            *id = active.len();
            active.push((topology, *key));
        }
        Self { dense, sparse }
    }

    #[inline]
    pub(super) fn get(&self, key: u64) -> Option<usize> {
        if let Ok(index) = usize::try_from(key)
            && let Some(&id) = self.dense.get(index)
        {
            return (id != usize::MAX).then_some(id);
        }
        self.sparse
            .binary_search_by_key(&key, |&(shard, _)| shard)
            .ok()
            .map(|index| self.sparse[index].1)
    }
}

/// Bound chunk-by-shard working storage while allowing wider banks to keep
/// using the world's worker pool. A matrix entry comprises one count
/// and one mutable word slice. A single useful chunk uses the existing
/// serial placement path.
pub(super) fn parallel_chunks(
    jobs: usize,
    workers: usize,
    shards: usize,
    directory_bytes: usize,
    fixed_bytes: usize,
    task_bytes: usize,
    headroom: u64,
) -> usize {
    const DIRECTORY_LIMIT: usize = 4 << 20;
    const MATRIX_LIMIT: usize = 4 << 20;
    if shards == 0 || directory_bytes > DIRECTORY_LIMIT {
        return 0;
    }
    let remaining = usize::try_from(headroom)
        .unwrap_or(usize::MAX)
        .saturating_sub(directory_bytes)
        .saturating_sub(fixed_bytes);
    let bytes_per_chunk = shards
        .saturating_mul(size_of::<usize>() + size_of::<&mut [u32]>())
        .saturating_add(task_bytes);
    workers
        .saturating_mul(4)
        .min(128)
        .min(jobs.div_ceil(512))
        .min(remaining.min(MATRIX_LIMIT) / bytes_per_chunk)
}

/// Assign each worker its disjoint part of one shard's staged words, in row
/// order. The verified counts must match the entire buffer exactly.
pub(super) fn split_rows<'a>(
    mut words: &'a mut [u32],
    words_per_row: usize,
    counts: impl Iterator<Item = usize>,
    mut assign: impl FnMut(usize, &'a mut [u32]),
) -> bool {
    for (chunk, count) in counts.enumerate() {
        let Some(len) = count.checked_mul(words_per_row) else {
            return false;
        };
        let Some((part, tail)) = words.split_at_mut_checked(len) else {
            return false;
        };
        words = tail;
        assign(chunk, part);
    }
    words.is_empty()
}

#[cfg(test)]
mod tests {
    use super::{ShardIndex, parallel_chunks, split_rows};

    #[test]
    fn indexes_wide_mixed_banks_without_allocating_by_maximum_arena_slot() {
        let mut active = Vec::new();
        let first = ShardIndex::new(
            1,
            (0..130).map(|key| key != 64),
            [u64::MAX, 400].into_iter(),
            &mut active,
        );
        let second = ShardIndex::new(
            19,
            [false, true].into_iter(),
            [1 << 40].into_iter(),
            &mut active,
        );
        assert_eq!(active.len(), 133);
        assert_eq!(first.get(64), None);
        assert_eq!(first.get(131), None);
        assert_eq!(first.get(401), None);
        assert_eq!(first.get(65), Some(64));
        assert_eq!(first.get(400), Some(129));
        assert_eq!(first.get(u64::MAX), Some(130));
        assert_eq!(second.get(0), None);
        assert_eq!(second.get(1), Some(131));
        assert_eq!(second.get(1 << 40), Some(132));
        for (expected, &(topology, key)) in active.iter().enumerate() {
            let directory = if topology == 1 { &first } else { &second };
            assert_eq!(directory.get(key), Some(expected));
        }
    }

    #[test]
    fn split_rows_keeps_exact_row_order_for_uneven_and_empty_worker_ranges() {
        let mut staged = [0_u32; 12];
        let mut parts: [&mut [u32]; 4] = std::array::from_fn(|_| <&mut [u32]>::default());
        assert!(split_rows(
            &mut staged,
            3,
            [2, 0, 1, 1].into_iter(),
            |i, part| parts[i] = part
        ));
        for (chunk, rows) in parts.into_iter().enumerate() {
            rows.fill(u32::try_from(chunk + 1).expect("small chunk"));
        }
        assert_eq!(staged, [1, 1, 1, 1, 1, 1, 3, 3, 3, 4, 4, 4]);
        for bad_counts in [[5, 0], [2, 1], [0, usize::MAX]] {
            assert!(!split_rows(
                &mut staged,
                3,
                bad_counts.into_iter(),
                |_, _| {}
            ));
        }
    }

    #[test]
    fn tight_budget_counts_metadata_and_worker_records_before_placing_jobs() {
        let row_bytes = 80 * (size_of::<usize>() + size_of::<&mut [u32]>());
        let per_chunk = row_bytes + 2160;
        let required = 4096 + 2048 + 2 * per_chunk;
        let plan = |free: usize| parallel_chunks(4096, 8, 80, 4096, 2048, 2160, free as u64);
        assert_eq!(plan(0), 0);
        assert_eq!(plan(required - 1), 1);
        assert_eq!(plan(required), 2);
        assert_eq!(plan(required + per_chunk), 3);
        assert_eq!(
            parallel_chunks(4096, 8, 80, (4 << 20) + 1, 0, 0, u64::MAX),
            0
        );
    }

    #[test]
    fn worker_partition_follows_jobs_and_actual_shard_count_with_a_memory_ceiling() {
        assert_eq!(parallel_chunks(4096, 8, 80, 0, 0, 0, u64::MAX), 8);
        assert_eq!(parallel_chunks(400_000, 8, 200, 0, 0, 0, u64::MAX), 32);
        assert_eq!(parallel_chunks(400_000, 8, 0, 0, 0, 0, u64::MAX), 0);
        assert_eq!(
            parallel_chunks(400_000, 8, usize::MAX, 0, 0, 0, u64::MAX),
            0
        );
        let shards = 20_000;
        let chunks = parallel_chunks(400_000, 32, shards, 0, 0, 0, u64::MAX);
        assert!(chunks > 1 && chunks < 128);
        assert!(chunks * shards * (size_of::<usize>() + size_of::<&mut [u32]>()) <= 4 << 20);
    }
}
