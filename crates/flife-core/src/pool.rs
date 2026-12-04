//! Cached private worker pools enforcing FrankenLife's single worker budget
//! (plan §3.4, §12.5).
//!
//! Replacing per-phase `std::thread::scope` calls with cached private
//! [`rayon::ThreadPool`] instances eliminates hundreds of OS pthread spawns
//! (`bsdthread_create` / `mmap` / `munmap`) per tick while preserving
//! bit-exact deterministic work partitioning:
//!
//! - **Exact worker budget:** A call requesting `workers` total threads runs
//!   the caller inline via [`rayon::ThreadPool::in_place_scope`] and caches a
//!   private pool of `workers - 1` background threads (`0` threads when
//!   `workers <= 1`), so active OS threads never exceed `workers`.
//! - **Private pools only:** Never initializes or touches Rayon's global
//!   thread pool, avoiding nested pool contention with upstream libraries.
//! - **Lock-free fast path:** Worker counts `2..=64` resolve through a static
//!   [`OnceLock`] table with a single atomic acquire load (zero mutex, zero
//!   `Arc` refcount traffic per tick); larger counts fall back to a cached
//!   `BTreeMap`.
//! - **Non-nesting inline fallback:** Accidental nested calls from inside a
//!   `flife_core::pool` scope or worker thread immediately fall back to serial
//!   inline execution (never deadlocking or oversubscribing the worker budget).
//! - **Panic isolation:** Panics in either the calling thread or any spawned
//!   worker are caught at the scope boundary and mapped cleanly to
//!   [`CoreError::StateConflict`], leaving the cached pool healthy for
//!   subsequent calls.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::ops::Deref;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::error::CoreError;

thread_local! {
    /// Set once at startup on every cached private pool worker thread so
    /// accidental nested pool dispatch always falls back inline.
    static ON_POOL_THREAD: Cell<bool> = const { Cell::new(false) };
    /// Set on the calling thread while inside an active [`scope_workers`]
    /// parallel fanout, preventing nested fanout from the caller side too.
    static IN_SCOPE_DISPATCH: Cell<bool> = const { Cell::new(false) };
    /// Non-zero on the calling thread while inside [`overlap_off_cpu`] or
    /// [`overlap_tasks_and_cpu`]: names the outer pool's worker budget so
    /// inner parallel phases reuse that exact pool instead of allocating a
    /// second pool.
    static OVERLAP_POOL_WORKERS: Cell<usize> = const { Cell::new(0) };
    /// Number of background pool threads reserved for active off-CPU tasks
    /// while inside [`overlap_off_cpu`] or [`overlap_tasks_and_cpu`].
    static OVERLAP_RESERVED: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn in_worker_dispatch() -> bool {
    ON_POOL_THREAD.get() || IN_SCOPE_DISPATCH.get()
}

/// RAII guard marking the calling thread as inside an active parallel scope
/// and restoring the previous flag on normal exit or panic unwind.
struct DispatchGuard {
    prev: bool,
}

impl DispatchGuard {
    #[inline]
    fn enter() -> Self {
        let prev = IN_SCOPE_DISPATCH.replace(true);
        Self { prev }
    }
}

impl Drop for DispatchGuard {
    #[inline]
    fn drop(&mut self) {
        IN_SCOPE_DISPATCH.set(self.prev);
    }
}

/// RAII guard recording the outer pool size and reserved off-CPU thread count
/// during [`overlap_off_cpu`] or [`overlap_tasks_and_cpu`] and restoring the
/// previous values on normal exit or panic unwind.
struct OverlapGuard {
    prev_workers: usize,
    prev_reserved: usize,
}

impl OverlapGuard {
    #[inline]
    fn enter(workers: usize) -> Self {
        Self::enter_reserved(workers, 1)
    }

    #[inline]
    fn enter_reserved(workers: usize, reserved: usize) -> Self {
        let prev_workers = OVERLAP_POOL_WORKERS.replace(workers);
        let prev_reserved = OVERLAP_RESERVED.replace(reserved);
        Self {
            prev_workers,
            prev_reserved,
        }
    }
}

impl Drop for OverlapGuard {
    #[inline]
    fn drop(&mut self) {
        OVERLAP_POOL_WORKERS.set(self.prev_workers);
        OVERLAP_RESERVED.set(self.prev_reserved);
    }
}

/// Highest worker count served from the lock-free [`OnceLock`] fast table.
const MAX_FAST_WORKERS: usize = 64;

/// Lock-free cache for private pools serving `workers = 2..=MAX_FAST_WORKERS`
/// (index `workers - 2` holds a pool with `workers - 1` background threads).
static FAST_POOLS: [OnceLock<Arc<rayon::ThreadPool>>; MAX_FAST_WORKERS - 1] =
    [const { OnceLock::new() }; MAX_FAST_WORKERS - 1];

/// Cold mutex serializing first-time creation of a [`FAST_POOLS`] slot so
/// concurrent callers never build duplicate pools for the same worker count.
static FAST_INIT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

/// Fallback cache for rare worker budgets above [`MAX_FAST_WORKERS`].
static OVERFLOW_POOLS: OnceLock<Mutex<BTreeMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

/// Number of background pool threads backing a `workers` total-thread budget:
/// `0` when `workers <= 1`, and `workers - 1` when `workers >= 2` (since the
/// calling thread executes the head chunk inline via `in_place_scope`).
#[must_use]
pub const fn pool_thread_count(workers: usize) -> usize {
    workers.saturating_sub(1)
}

/// Scoped task spawner provided to [`scope_workers`] and [`try_scope_workers`].
pub struct WorkerScope<'scope, 'pool> {
    inner: Option<&'pool rayon::Scope<'scope>>,
    /// Invariant marker matching [`rayon::Scope<'scope>`].
    _scope: PhantomData<fn(&'scope ()) -> &'scope ()>,
}

impl<'scope> WorkerScope<'scope, '_> {
    /// Spawn a scoped task onto the cached private worker pool, or execute it
    /// inline immediately when running on the `workers <= 1` serial path.
    pub fn spawn<F>(&self, task: F)
    where
        F: FnOnce() + Send + 'scope,
    {
        match self.inner {
            Some(scope) => scope.spawn(move |_| task()),
            None => task(),
        }
    }

    /// Spawn one indexed task per item in `items` via O(log P) binary-tree fanout.
    pub(crate) fn spawn_indexed<T, F>(
        &self,
        start_index: usize,
        items: &'scope mut [T],
        f: &'scope F,
    ) where
        T: Send,
        F: Fn(usize, &mut T) + Sync,
    {
        match self.inner {
            Some(scope) => spawn_indexed_rayon(scope, start_index, items, f),
            None => {
                for (offset, item) in items.iter_mut().enumerate() {
                    f(start_index + offset, item);
                }
            }
        }
    }

    /// Whether this scope is backed by a multi-thread private pool (`workers >= 2`).
    #[must_use]
    pub const fn is_parallel(&self) -> bool {
        self.inner.is_some()
    }
}

fn spawn_indexed_rayon<'scope, T, F>(
    scope: &rayon::Scope<'scope>,
    start_index: usize,
    items: &'scope mut [T],
    f: &'scope F,
) where
    T: Send,
    F: Fn(usize, &mut T) + Sync,
{
    match items.len() {
        0 => {}
        1 => {
            if let Some(only) = items.first_mut() {
                scope.spawn(move |_| f(start_index, only));
            }
        }
        len => {
            let mid = len / 2;
            let (left, right) = items.split_at_mut(mid);
            let right_start = start_index + mid;
            scope.spawn(move |s| {
                if let Some((head, tail)) = left.split_first_mut() {
                    spawn_indexed_rayon(s, start_index + 1, tail, f);
                    f(start_index, head);
                }
            });
            scope.spawn(move |s| {
                if let Some((head, tail)) = right.split_first_mut() {
                    spawn_indexed_rayon(s, right_start + 1, tail, f);
                    f(right_start, head);
                }
            });
        }
    }
}

/// Execute `body` inside a private scoped worker budget of `workers` total
/// threads (calling thread plus `workers - 1` cached background pool threads).
///
/// When `workers <= 1`, executes directly on the calling thread without
/// creating or touching any pool; calls to [`WorkerScope::spawn`] run inline.
///
/// # Errors
/// [`CoreError::StateConflict`] if building the cached pool fails or if any
/// task (or `body` itself) panics.
pub fn scope_workers<'scope, F, R>(
    workers: usize,
    operation: &'static str,
    body: F,
) -> Result<R, CoreError>
where
    F: FnOnce(&WorkerScope<'scope, '_>) -> R,
{
    match pool_for(workers, operation)? {
        None => {
            let scope = WorkerScope {
                inner: None,
                _scope: PhantomData,
            };
            catch_unwind(AssertUnwindSafe(|| body(&scope))).map_err(|_| worker_panicked(operation))
        }
        Some(pool) => catch_unwind(AssertUnwindSafe(|| {
            pool.in_place_scope(|rayon_scope| {
                let _guard = DispatchGuard::enter();
                let scope = WorkerScope {
                    inner: Some(rayon_scope),
                    _scope: PhantomData,
                };
                body(&scope)
            })
        }))
        .map_err(|_| worker_panicked(operation)),
    }
}

/// Fallible counterpart to [`scope_workers`], flattening `Result<R, CoreError>`.
///
/// # Errors
/// Returns `body`'s error, or [`CoreError::StateConflict`] if pool creation
/// fails or any task panics.
pub fn try_scope_workers<'scope, F, R>(
    workers: usize,
    operation: &'static str,
    body: F,
) -> Result<R, CoreError>
where
    F: FnOnce(&WorkerScope<'scope, '_>) -> Result<R, CoreError>,
{
    scope_workers(workers, operation, body)?
}

/// Overlap one blocking off-CPU operation (such as a Metal GPU submission and
/// wait) with independent CPU work inside the single `workers` budget.
///
/// When `workers >= 2` and not already inside a pool dispatch, spawns
/// `off_cpu` onto one background thread of the cached `workers` pool while
/// `on_cpu` runs on the calling thread with an inner worker budget of
/// `workers - 1` (reusing the same `workers` pool for its `workers - 2`
/// remaining background threads, so total OS threads never exceed `workers`
/// and no second pool is created). When `workers <= 1` or nested, runs
/// `off_cpu` then `on_cpu(1)` sequentially inline.
///
/// # Errors
/// [`CoreError::StateConflict`] if pool creation fails or either closure
/// panics.
pub fn overlap_off_cpu<A, B, RA, RB>(
    workers: usize,
    operation: &'static str,
    off_cpu: A,
    on_cpu: B,
) -> Result<(RA, RB), CoreError>
where
    A: FnOnce() -> RA + Send,
    B: FnOnce(usize) -> RB,
    RA: Send,
{
    if workers <= 1 || in_worker_dispatch() || OVERLAP_POOL_WORKERS.get() != 0 {
        return catch_unwind(AssertUnwindSafe(|| {
            let a = off_cpu();
            let b = on_cpu(1);
            (a, b)
        }))
        .map_err(|_| worker_panicked(operation));
    }
    let Some(pool) = pool_for(workers, operation)? else {
        return catch_unwind(AssertUnwindSafe(|| {
            let a = off_cpu();
            let b = on_cpu(1);
            (a, b)
        }))
        .map_err(|_| worker_panicked(operation));
    };
    let cpu_workers = workers - 1;
    let mut off_result: Option<RA> = None;
    let on_result = catch_unwind(AssertUnwindSafe(|| {
        let slot = &mut off_result;
        pool.in_place_scope(|scope| {
            scope.spawn(move |_| {
                *slot = Some(off_cpu());
            });
            let _guard = OverlapGuard::enter(workers);
            on_cpu(cpu_workers)
        })
    }))
    .map_err(|_| worker_panicked(operation))?;
    let off_value = off_result.ok_or_else(|| worker_panicked(operation))?;
    Ok((off_value, on_result))
}

/// Overlap up to `max_off_workers` parallel off-CPU tasks (such as disjoint
/// host->device buffer copies) with independent CPU work inside the single
/// `workers` thread budget (zero nested pools).
///
/// Spawns `off_threads = max_off_workers.clamp(1, (workers - 1).min(off_tasks.len()))`
/// dynamic background workers on the cached `workers` pool to drain `off_tasks`
/// while `on_cpu` runs on the calling thread with an inner worker budget of
/// `workers - off_threads` on the exact same pool. When `workers <= 1`,
/// nested, or `off_tasks.is_empty()`, falls back cleanly inline.
///
/// # Errors
/// [`CoreError::StateConflict`] if pool creation fails or any closure panics;
/// the first element of the returned tuple holds the lowest-index error from
/// `run_off_task` (if any).
pub fn overlap_tasks_and_cpu<T, FA, FB, RB>(
    workers: usize,
    operation: &'static str,
    off_tasks: &mut [T],
    max_off_workers: usize,
    run_off_task: FA,
    on_cpu: FB,
) -> Result<(Result<(), CoreError>, RB), CoreError>
where
    T: Send,
    FA: Fn(usize, &mut T) -> Result<(), CoreError> + Sync,
    FB: FnOnce(usize) -> RB,
{
    if off_tasks.is_empty() {
        let cpu_w = if in_worker_dispatch() || OVERLAP_POOL_WORKERS.get() != 0 {
            1
        } else {
            workers.max(1)
        };
        let res = catch_unwind(AssertUnwindSafe(|| on_cpu(cpu_w)))
            .map_err(|_| worker_panicked(operation))?;
        return Ok((Ok(()), res));
    }
    if workers <= 1 || in_worker_dispatch() || OVERLAP_POOL_WORKERS.get() != 0 {
        return catch_unwind(AssertUnwindSafe(|| {
            let mut off_err: Option<CoreError> = None;
            for (index, item) in off_tasks.iter_mut().enumerate() {
                if let Err(err) = run_off_task(index, item)
                    && off_err.is_none()
                {
                    off_err = Some(err);
                }
            }
            let cpu_res = on_cpu(1);
            (off_err.map_or(Ok(()), Err), cpu_res)
        }))
        .map_err(|_| worker_panicked(operation));
    }
    let Some(pool) = pool_for(workers, operation)? else {
        return catch_unwind(AssertUnwindSafe(|| {
            let mut off_err: Option<CoreError> = None;
            for (index, item) in off_tasks.iter_mut().enumerate() {
                if let Err(err) = run_off_task(index, item)
                    && off_err.is_none()
                {
                    off_err = Some(err);
                }
            }
            let cpu_res = on_cpu(1);
            (off_err.map_or(Ok(()), Err), cpu_res)
        }))
        .map_err(|_| worker_panicked(operation));
    };
    let off_threads = max_off_workers.clamp(1, (workers - 1).min(off_tasks.len()));
    let cpu_workers = workers.saturating_sub(off_threads).max(1);
    let queue = TaskQueue::new(0, off_tasks, off_threads);
    let first_err = FirstError::new();
    let worker = || {
        while let Some((start, chunk)) = queue.pop_chunk() {
            for (offset, item) in chunk.iter_mut().enumerate() {
                if let Err(err) = run_off_task(start + offset, item) {
                    first_err.record(start + offset, err);
                }
            }
        }
    };
    let on_result = catch_unwind(AssertUnwindSafe(|| {
        pool.in_place_scope(|scope| {
            spawn_bg_workers(scope, off_threads, &worker);
            let _guard = OverlapGuard::enter_reserved(workers, off_threads);
            on_cpu(cpu_workers)
        })
    }))
    .map_err(|_| worker_panicked(operation))?;
    Ok((first_err.into_result(), on_result))
}

/// Apply `f(index, item)` across every element of `items` using lock-free
/// Rayon work-stealing across the cached private `workers` pool.
///
/// When `workers <= 1` or `items.len() <= 1`, runs serially inline with zero
/// pool lookup.
///
/// # Errors
/// [`CoreError::StateConflict`] if pool creation fails or any worker panics.
pub fn parallel_for_each_mut<T, F>(
    workers: usize,
    operation: &'static str,
    items: &mut [T],
    f: F,
) -> Result<(), CoreError>
where
    T: Send,
    F: Fn(usize, &mut T) + Sync,
{
    parallel_tasks(workers, operation, items, f)
}

/// Zero-allocation deterministic lowest-index error accumulator across parallel
/// workers: zero atomic or mutex traffic when every task succeeds, and exact
/// ascending-index error priority identical to serial execution on failure.
struct FirstError {
    min_index: AtomicUsize,
    slot: Mutex<Option<(usize, CoreError)>>,
}

impl FirstError {
    #[inline]
    const fn new() -> Self {
        Self {
            min_index: AtomicUsize::new(usize::MAX),
            slot: Mutex::new(None),
        }
    }

    #[cold]
    #[inline(never)]
    fn record(&self, index: usize, error: CoreError) {
        if self.min_index.load(Ordering::Acquire) <= index {
            return;
        }
        let mut guard = lock_or_recover(&self.slot);
        if guard.as_ref().is_none_or(|(current, _)| index < *current) {
            *guard = Some((index, error));
            self.min_index.store(index, Ordering::Release);
        }
    }

    #[inline]
    fn into_result(self) -> Result<(), CoreError> {
        // Fast path: when no task failed, skip touching `self.slot` (avoiding
        // even `Mutex::into_inner` overhead on the steady-state success path).
        if self.min_index.load(Ordering::Relaxed) == usize::MAX {
            return Ok(());
        }
        match self
            .slot
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Some((_, error)) => Err(error),
            None => Ok(()),
        }
    }
}

/// Available background threads in `pool` for a new parallel fanout: reserves
/// the active off-CPU thread count while inside [`overlap_off_cpu`] or
/// [`overlap_tasks_and_cpu`].
#[inline]
fn free_pool_threads(pool: &rayon::ThreadPool) -> usize {
    let total = pool.current_num_threads();
    if OVERLAP_POOL_WORKERS.get() != 0 {
        total.saturating_sub(OVERLAP_RESERVED.get())
    } else {
        total
    }
}

/// Safe dynamic work-stealing queue shared between the calling thread and
/// spawned pool workers (`#![forbid(unsafe_code)]`).
///
/// Sharing one queue across the calling P-core and all `bg` pool workers lets
/// the caller keep draining unstarted tasks after task `0` instead of parking
/// on `LockLatch::wait` behind slower or OS-preempted workers, and keeps
/// `overlap_off_cpu` inner phases dynamically balanced without static tree
/// leaves or `LanePool` heap allocations.
struct TaskQueue<'a, T> {
    state: Mutex<(usize, &'a mut [T])>,
    active: usize,
}

impl<'a, T> TaskQueue<'a, T> {
    #[inline]
    fn new(start_index: usize, tasks: &'a mut [T], active: usize) -> Self {
        Self {
            state: Mutex::new((start_index, tasks)),
            active: active.max(1),
        }
    }

    #[inline]
    fn pop_chunk(&self) -> Option<(usize, &'a mut [T])> {
        let mut guard = lock_or_recover(&self.state);
        let rem_len = guard.1.len();
        if rem_len == 0 {
            return None;
        }
        // Guided self-scheduling: batch early pops (`rem / (active * 4)`) to
        // keep `Mutex` lock traffic minimal on 256–1024-tile phases, tapering
        // cleanly to 1 task at a time for the final `4 * active` tasks so tail
        // skew stays bounded by a single task.
        let take = (rem_len / self.active.saturating_mul(4)).max(1);
        let start = guard.0;
        let rem = std::mem::take(&mut guard.1);
        let (chunk, tail) = rem.split_at_mut(take);
        guard.0 = start + take;
        guard.1 = tail;
        Some((start, chunk))
    }
}

/// Spawn `count` background worker closures onto `scope` via an `O(log count)`
/// binary fanout tree so wakeup latency stays logarithmic while each spawned
/// node immediately enters `f()` after fanning out its subtree.
fn spawn_bg_workers<'scope, F>(scope: &rayon::Scope<'scope>, count: usize, f: &'scope F)
where
    F: Fn() + Sync,
{
    match count {
        0 => {}
        1 => scope.spawn(move |_| f()),
        n => {
            let left = n / 2;
            let right = n - left;
            scope.spawn(move |s| {
                spawn_bg_workers(s, left - 1, f);
                f();
            });
            scope.spawn(move |s| {
                spawn_bg_workers(s, right - 1, f);
                f();
            });
        }
    }
}

/// Spawn one background worker closure per lane in `lanes` via an
/// `O(log lanes.len())` binary fanout tree, giving each worker exclusive
/// `&mut L` ownership with zero `Mutex`/`Vec` lane-pool overhead.
fn spawn_bg_lanes<'scope, L, F>(scope: &rayon::Scope<'scope>, lanes: &'scope mut [L], f: &'scope F)
where
    L: Send,
    F: Fn(&mut L) + Sync,
{
    match lanes.len() {
        0 => {}
        1 => {
            if let Some(only) = lanes.first_mut() {
                scope.spawn(move |_| f(only));
            }
        }
        len => {
            let mid = len / 2;
            let (left, right) = lanes.split_at_mut(mid);
            scope.spawn(move |s| {
                if let Some((head, tail)) = left.split_first_mut() {
                    spawn_bg_lanes(s, tail, f);
                    f(head);
                }
            });
            scope.spawn(move |s| {
                if let Some((head, tail)) = right.split_first_mut() {
                    spawn_bg_lanes(s, tail, f);
                    f(head);
                }
            });
        }
    }
}

/// Fallible counterpart to [`parallel_for_each_mut`], returning the first
/// error in deterministic ascending index order (identical to serial execution).
///
/// # Errors
/// Returns the lowest-index error produced by `f`, or
/// [`CoreError::StateConflict`] if pool creation fails or any worker panics.
pub fn try_parallel_for_each_mut<T, F>(
    workers: usize,
    operation: &'static str,
    items: &mut [T],
    f: F,
) -> Result<(), CoreError>
where
    T: Send,
    F: Fn(usize, &mut T) -> Result<(), CoreError> + Sync,
{
    try_parallel_tasks(workers, operation, items, f)
}

/// Execute `f(index, task)` across every element of `tasks` using dynamic
/// work-stealing across the calling thread and the cached private `workers`
/// pool via `in_place_scope`.
///
/// Task `0` always executes inline on the calling thread, after which the
/// caller continues draining the shared queue alongside the `active - 1`
/// background pool workers so preempted or heterogeneous workers never stall
/// the calling P-core on unstarted work.
///
/// # Errors
/// [`CoreError::StateConflict`] if pool creation fails or any worker panics.
pub fn parallel_tasks<T, F>(
    workers: usize,
    operation: &'static str,
    tasks: &mut [T],
    f: F,
) -> Result<(), CoreError>
where
    T: Send,
    F: Fn(usize, &mut T) + Sync,
{
    if tasks.is_empty() {
        return Ok(());
    }
    let pool = if workers <= 1 || tasks.len() == 1 || in_worker_dispatch() {
        None
    } else {
        pool_for(workers, operation)?
    };
    let free = pool.as_ref().map_or(0, |p| free_pool_threads(p));
    let active = workers.min(tasks.len()).min(free.saturating_add(1)).max(1);
    let Some(pool) = pool.filter(|_| active > 1) else {
        return catch_unwind(AssertUnwindSafe(|| {
            for (index, task) in tasks.iter_mut().enumerate() {
                f(index, task);
            }
        }))
        .map_err(|_| worker_panicked(operation));
    };
    let bg = active - 1;
    let (first, rest) = tasks.split_at_mut(1);
    let queue = TaskQueue::new(1, rest, active);
    let queue_ref = &queue;
    let f_ref = &f;
    let drain = || {
        while let Some((start, chunk)) = queue_ref.pop_chunk() {
            for (offset, task) in chunk.iter_mut().enumerate() {
                f_ref(start + offset, task);
            }
        }
    };
    let drain_ref = &drain;
    catch_unwind(AssertUnwindSafe(|| {
        pool.in_place_scope(|scope| {
            let _guard = DispatchGuard::enter();
            spawn_bg_workers(scope, bg, drain_ref);
            f_ref(0, &mut first[0]);
            drain_ref();
        });
    }))
    .map_err(|_| worker_panicked(operation))
}

/// Fallible counterpart to [`parallel_tasks`], returning the lowest-index error
/// deterministically (identical to serial execution) with zero error-vector
/// heap allocation on success.
///
/// # Errors
/// Returns the lowest-index error produced by `f`, or
/// [`CoreError::StateConflict`] if pool creation fails or any worker panics.
pub fn try_parallel_tasks<T, F>(
    workers: usize,
    operation: &'static str,
    tasks: &mut [T],
    f: F,
) -> Result<(), CoreError>
where
    T: Send,
    F: Fn(usize, &mut T) -> Result<(), CoreError> + Sync,
{
    if tasks.is_empty() {
        return Ok(());
    }
    let pool = if workers <= 1 || tasks.len() == 1 || in_worker_dispatch() {
        None
    } else {
        pool_for(workers, operation)?
    };
    let free = pool.as_ref().map_or(0, |p| free_pool_threads(p));
    let active = workers.min(tasks.len()).min(free.saturating_add(1)).max(1);
    let Some(pool) = pool.filter(|_| active > 1) else {
        return catch_unwind(AssertUnwindSafe(|| {
            for (index, task) in tasks.iter_mut().enumerate() {
                f(index, task)?;
            }
            Ok(())
        }))
        .map_err(|_| worker_panicked(operation))?;
    };
    let bg = active - 1;
    let (first, rest) = tasks.split_at_mut(1);
    let queue = TaskQueue::new(1, rest, active);
    let queue_ref = &queue;
    let first_error = FirstError::new();
    let first_error_ref = &first_error;
    let f_ref = &f;
    let drain = || {
        while let Some((start, chunk)) = queue_ref.pop_chunk() {
            for (offset, task) in chunk.iter_mut().enumerate() {
                let index = start + offset;
                if let Err(error) = f_ref(index, task) {
                    first_error_ref.record(index, error);
                }
            }
        }
    };
    let drain_ref = &drain;
    catch_unwind(AssertUnwindSafe(|| {
        pool.in_place_scope(|scope| {
            let _guard = DispatchGuard::enter();
            spawn_bg_workers(scope, bg, drain_ref);
            if let Err(error) = f_ref(0, &mut first[0]) {
                first_error_ref.record(0, error);
            }
            drain_ref();
        });
    }))
    .map_err(|_| worker_panicked(operation))?;
    first_error.into_result()
}

/// Fallible dynamic work-stealing over `tasks` with per-worker stack-local
/// scratch initialized lazily at most once per participating worker (`<= active`
/// calls total), eliminating repeated multi-kilobyte stack probes and
/// zero-initialization across hundreds of fine-grained tasks while preserving
/// deterministic lowest-index error order.
///
/// # Errors
/// Returns the lowest-index error produced by `f`, or
/// [`CoreError::StateConflict`] if pool creation fails or any worker panics.
pub fn try_parallel_tasks_with_init<T, S, I, F>(
    workers: usize,
    operation: &'static str,
    tasks: &mut [T],
    init: I,
    f: F,
) -> Result<(), CoreError>
where
    T: Send,
    I: Fn() -> S + Sync,
    F: Fn(usize, &mut T, &mut S) -> Result<(), CoreError> + Sync,
{
    if tasks.is_empty() {
        return Ok(());
    }
    let pool = if workers <= 1 || tasks.len() == 1 || in_worker_dispatch() {
        None
    } else {
        pool_for(workers, operation)?
    };
    let free = pool.as_ref().map_or(0, |p| free_pool_threads(p));
    let active = workers.min(tasks.len()).min(free.saturating_add(1)).max(1);
    let Some(pool) = pool.filter(|_| active > 1) else {
        return catch_unwind(AssertUnwindSafe(|| {
            let mut state = init();
            for (index, task) in tasks.iter_mut().enumerate() {
                f(index, task, &mut state)?;
            }
            Ok(())
        }))
        .map_err(|_| worker_panicked(operation))?;
    };
    let bg = active - 1;
    let (first, rest) = tasks.split_at_mut(1);
    let queue = TaskQueue::new(1, rest, active);
    let queue_ref = &queue;
    let first_error = FirstError::new();
    let first_error_ref = &first_error;
    let init_ref = &init;
    let f_ref = &f;
    let drain_bg = || {
        let mut state: Option<S> = None;
        while let Some((start, chunk)) = queue_ref.pop_chunk() {
            let s = state.get_or_insert_with(init_ref);
            for (offset, task) in chunk.iter_mut().enumerate() {
                let index = start + offset;
                if let Err(error) = f_ref(index, task, s) {
                    first_error_ref.record(index, error);
                }
            }
        }
    };
    let drain_bg_ref = &drain_bg;
    catch_unwind(AssertUnwindSafe(|| {
        pool.in_place_scope(|scope| {
            let _guard = DispatchGuard::enter();
            spawn_bg_workers(scope, bg, drain_bg_ref);
            let mut state = init_ref();
            if let Err(error) = f_ref(0, &mut first[0], &mut state) {
                first_error_ref.record(0, error);
            }
            while let Some((start, chunk)) = queue_ref.pop_chunk() {
                for (offset, task) in chunk.iter_mut().enumerate() {
                    let index = start + offset;
                    if let Err(error) = f_ref(index, task, &mut state) {
                        first_error_ref.record(index, error);
                    }
                }
            }
        });
    }))
    .map_err(|_| worker_panicked(operation))?;
    first_error.into_result()
}

/// Fallible dynamic work-stealing over `tasks`, giving each active thread
/// exclusive access to one reusable per-worker scratch lane from `lanes`.
///
/// The calling thread owns `lanes[0]` directly (running task `0` first and
/// continuing to steal from the shared queue) while each of the `active - 1`
/// spawned background workers owns its dedicated lane from `lanes[1..active]`
/// with zero heap allocation or lane-pool contention — including inside
/// [`overlap_off_cpu`]. Returns the lowest-index error deterministically.
///
/// # Errors
/// Returns the lowest-index error produced by `f`, or
/// [`CoreError::StateConflict`] if `lanes` is empty when `tasks` is non-empty,
/// pool creation fails, or any worker panics.
pub fn try_parallel_tasks_with_lanes<L, T, F>(
    workers: usize,
    operation: &'static str,
    lanes: &mut [L],
    tasks: &mut [T],
    f: F,
) -> Result<(), CoreError>
where
    L: Send,
    T: Send,
    F: Fn(usize, &mut T, &mut L) -> Result<(), CoreError> + Sync,
{
    if tasks.is_empty() {
        return Ok(());
    }
    let lane_count = lanes.len();
    if lane_count == 0 {
        return Err(CoreError::StateConflict {
            operation,
            detail: "no worker lane".to_owned(),
        });
    }
    let pool = if workers <= 1 || lane_count == 1 || tasks.len() == 1 || in_worker_dispatch() {
        None
    } else {
        pool_for(workers, operation)?
    };
    let free = pool.as_ref().map_or(0, |p| free_pool_threads(p));
    let active = workers
        .min(lane_count)
        .min(tasks.len())
        .min(free.saturating_add(1))
        .max(1);
    let Some(pool) = pool.filter(|_| active > 1) else {
        return catch_unwind(AssertUnwindSafe(|| {
            let first_lane = &mut lanes[0];
            for (index, task) in tasks.iter_mut().enumerate() {
                f(index, task, first_lane)?;
            }
            Ok(())
        }))
        .map_err(|_| worker_panicked(operation))?;
    };
    let (main_lane, rest_lanes) =
        lanes
            .split_first_mut()
            .ok_or_else(|| CoreError::StateConflict {
                operation,
                detail: "no worker lane".to_owned(),
            })?;
    let bg = active - 1;
    let active_bg_lanes = &mut rest_lanes[..bg];
    let (first, rest) = tasks.split_at_mut(1);
    let queue = TaskQueue::new(1, rest, active);
    let queue_ref = &queue;
    let first_error = FirstError::new();
    let first_error_ref = &first_error;
    let f_ref = &f;
    let drain_with_lane = |lane: &mut L| {
        while let Some((start, chunk)) = queue_ref.pop_chunk() {
            for (offset, task) in chunk.iter_mut().enumerate() {
                let index = start + offset;
                if let Err(error) = f_ref(index, task, lane) {
                    first_error_ref.record(index, error);
                }
            }
        }
    };
    let drain_with_lane_ref = &drain_with_lane;
    catch_unwind(AssertUnwindSafe(|| {
        pool.in_place_scope(|scope| {
            let _guard = DispatchGuard::enter();
            spawn_bg_lanes(scope, active_bg_lanes, drain_with_lane_ref);
            if let Err(error) = f_ref(0, &mut first[0], main_lane) {
                first_error_ref.record(0, error);
            }
            drain_with_lane_ref(main_lane);
        });
    }))
    .map_err(|_| worker_panicked(operation))?;
    first_error.into_result()
}

/// Target work-stealing tiles per worker for chunked parallel loops.
const TILES_PER_WORKER: usize = 4;
/// Upper cap on work-stealing tiles so queue pops stay sub-microsecond while
/// giving 32–64 worker machines 4+ dynamic tiles per worker.
const MAX_WORK_TILES: usize = 256;

/// Split `slice` into contiguous tiles (each at least `min_chunk.max(1)`
/// elements, except possibly the final tile) and invoke `f(start_index, tile)`
/// using dynamic work-stealing across up to `workers` total threads.
///
/// # Errors
/// [`CoreError::StateConflict`] if pool creation fails or any worker panics.
pub fn parallel_chunks_mut<T, F>(
    workers: usize,
    operation: &'static str,
    slice: &mut [T],
    min_chunk: usize,
    f: F,
) -> Result<(), CoreError>
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let len = slice.len();
    if len == 0 {
        return Ok(());
    }
    let max_chunks = len.div_ceil(min_chunk.max(1)).max(1);
    let used = workers.max(1).min(max_chunks);
    if used == 1 || in_worker_dispatch() {
        return catch_unwind(AssertUnwindSafe(|| f(0, slice)))
            .map_err(|_| worker_panicked(operation));
    }
    let target_tiles = used
        .saturating_mul(TILES_PER_WORKER)
        .min(MAX_WORK_TILES)
        .min(max_chunks)
        .max(used);
    let tile_len = len.div_ceil(target_tiles);
    let mut tiles: Vec<(usize, &mut [T])> = slice
        .chunks_mut(tile_len)
        .enumerate()
        .map(|(idx, chunk)| (idx * tile_len, chunk))
        .collect();
    parallel_tasks(workers, operation, &mut tiles, |_, (start, chunk)| {
        f(*start, chunk);
    })
}

/// Fallible counterpart to [`parallel_chunks_mut`], returning the first error
/// in deterministic ascending chunk order.
///
/// # Errors
/// Returns the lowest-offset error produced by `f`, or
/// [`CoreError::StateConflict`] if pool creation fails or any worker panics.
pub fn try_parallel_chunks_mut<T, F>(
    workers: usize,
    operation: &'static str,
    slice: &mut [T],
    min_chunk: usize,
    f: F,
) -> Result<(), CoreError>
where
    T: Send,
    F: Fn(usize, &mut [T]) -> Result<(), CoreError> + Sync,
{
    let len = slice.len();
    if len == 0 {
        return Ok(());
    }
    let max_chunks = len.div_ceil(min_chunk.max(1)).max(1);
    let used = workers.max(1).min(max_chunks);
    if used == 1 || in_worker_dispatch() {
        return catch_unwind(AssertUnwindSafe(|| f(0, slice)))
            .map_err(|_| worker_panicked(operation))?;
    }
    let target_tiles = used
        .saturating_mul(TILES_PER_WORKER)
        .min(MAX_WORK_TILES)
        .min(max_chunks)
        .max(used);
    let tile_len = len.div_ceil(target_tiles);
    let mut tiles: Vec<(usize, &mut [T])> = slice
        .chunks_mut(tile_len)
        .enumerate()
        .map(|(idx, chunk)| (idx * tile_len, chunk))
        .collect();
    try_parallel_tasks(workers, operation, &mut tiles, |_, (start, chunk)| {
        f(*start, chunk)
    })
}

/// Handle to a cached private Rayon pool (zero-refcount static borrow for
/// `2..=MAX_FAST_WORKERS`, `Arc` clone for larger overflow counts).
enum PoolRef {
    Static(&'static rayon::ThreadPool),
    Owned(Arc<rayon::ThreadPool>),
}

impl Deref for PoolRef {
    type Target = rayon::ThreadPool;

    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Static(pool) => pool,
            Self::Owned(pool) => pool,
        }
    }
}

fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn worker_panicked(operation: &'static str) -> CoreError {
    CoreError::StateConflict {
        operation,
        detail: "a worker panicked".to_owned(),
    }
}

fn build_pool(
    workers: usize,
    operation: &'static str,
) -> Result<Arc<rayon::ThreadPool>, CoreError> {
    let pool_threads = pool_thread_count(workers);
    rayon::ThreadPoolBuilder::new()
        .num_threads(pool_threads)
        .thread_name(move |index| format!("flife-w{workers}-{index}"))
        .start_handler(|_| ON_POOL_THREAD.set(true))
        .build()
        .map(Arc::new)
        .map_err(|error| CoreError::StateConflict {
            operation,
            detail: format!("failed to build {pool_threads}-thread worker pool: {error}"),
        })
}

fn pool_for(workers: usize, operation: &'static str) -> Result<Option<PoolRef>, CoreError> {
    if workers <= 1 || in_worker_dispatch() {
        return Ok(None);
    }
    let overlap_outer = OVERLAP_POOL_WORKERS.get();
    let pool_workers = if overlap_outer >= 2 {
        overlap_outer
    } else {
        workers
    };
    if let Some(slot) = FAST_POOLS.get(pool_workers - 2) {
        if let Some(pool) = slot.get() {
            return Ok(Some(PoolRef::Static(pool)));
        }
        let _guard = lock_or_recover(FAST_INIT_LOCK.get_or_init(|| Mutex::new(())));
        if let Some(pool) = slot.get() {
            return Ok(Some(PoolRef::Static(pool)));
        }
        let built = build_pool(pool_workers, operation)?;
        let _ = slot.set(built);
        let pool = slot.get().ok_or_else(|| CoreError::StateConflict {
            operation,
            detail: "cached worker pool slot uninitialized after set".to_owned(),
        })?;
        return Ok(Some(PoolRef::Static(pool)));
    }

    let map = OVERFLOW_POOLS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut pools = lock_or_recover(map);
    if let Some(existing) = pools.get(&pool_workers) {
        return Ok(Some(PoolRef::Owned(Arc::clone(existing))));
    }
    let built = build_pool(pool_workers, operation)?;
    pools.insert(pool_workers, Arc::clone(&built));
    Ok(Some(PoolRef::Owned(built)))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Barrier;
    use std::thread;

    use super::*;

    #[test]
    fn serial_workers_one_runs_inline_without_pool_threads() {
        assert_eq!(pool_thread_count(0), 0);
        assert_eq!(pool_thread_count(1), 0);
        assert_eq!(pool_thread_count(8), 7);

        let caller = thread::current().id();
        let mut spawned_tid = None;
        let tid_slot = &mut spawned_tid;
        let was_parallel = scope_workers(1, "serial test", |scope| {
            scope.spawn(move || {
                *tid_slot = Some(thread::current().id());
            });
            scope.is_parallel()
        })
        .expect("workers=1 succeeds");
        assert!(!was_parallel);
        assert_eq!(spawned_tid, Some(caller));
    }

    #[test]
    fn worker_budget_bound_and_thread_reuse_across_waves() {
        // Dedicated worker count (5) so parallel test threads never contend with the Barrier.
        let workers = 5_usize;
        let caller = thread::current().id();
        let mut all_threads = HashSet::new();
        let mut first_wave_threads = HashSet::new();

        for wave in 0..16_usize {
            let barrier = Barrier::new(workers);
            let mut tids = [None; 5];
            let mut names: [Option<String>; 5] = [None, None, None, None, None];
            let barrier_ref = &barrier;
            let (head_tid, tail_tids) = tids.split_first_mut().expect("non-empty");
            let (head_name, tail_names) = names.split_first_mut().expect("non-empty");
            scope_workers(workers, "budget test", |scope| {
                assert!(scope.is_parallel());
                for (tid_slot, name_slot) in tail_tids.iter_mut().zip(tail_names.iter_mut()) {
                    scope.spawn(move || {
                        barrier_ref.wait();
                        *tid_slot = Some(thread::current().id());
                        *name_slot = thread::current().name().map(str::to_owned);
                    });
                }
                barrier_ref.wait();
                *head_tid = Some(thread::current().id());
                *head_name = thread::current().name().map(str::to_owned);
            })
            .expect("5-worker wave succeeds");

            // Head ran on caller; every background worker belongs to our private `flife-w5-*` pool.
            assert_eq!(tids[0], Some(caller));
            for name in &names[1..] {
                let name = name.as_deref().expect("named pool thread");
                assert!(
                    name.starts_with("flife-w5-"),
                    "expected private flife-w5-* worker, got `{name}`"
                );
            }

            let wave_set: HashSet<_> = tids.into_iter().flatten().collect();
            assert_eq!(
                wave_set.len(),
                workers,
                "all 5 threads (1 caller + 4 pool) must participate concurrently"
            );
            if wave == 0 {
                first_wave_threads = wave_set.clone();
            } else {
                assert_eq!(
                    wave_set, first_wave_threads,
                    "cached pool must reuse exact same OS threads across waves"
                );
            }
            all_threads.extend(wave_set);
        }

        // Across 16 waves, total distinct OS threads never exceeded the 5-thread budget.
        assert_eq!(all_threads.len(), workers);
    }

    #[test]
    fn panics_in_worker_or_caller_return_state_conflict_and_preserve_pool_health() {
        // 1. Panic inside a spawned worker on workers=4.
        let worker_err = scope_workers(4, "worker panic op", |scope| {
            scope.spawn(|| {
                panic!("synthetic worker panic");
            });
        })
        .expect_err("worker panic must return Err");
        assert!(matches!(
            worker_err,
            CoreError::StateConflict {
                operation: "worker panic op",
                ..
            }
        ));

        // 2. Panic inside the caller body on both workers=4 and workers=1.
        for workers in [1_usize, 4] {
            let caller_err = scope_workers(workers, "caller panic op", |_scope| {
                panic!("synthetic caller panic");
            })
            .expect_err("caller panic must return Err");
            assert!(matches!(
                caller_err,
                CoreError::StateConflict {
                    operation: "caller panic op",
                    ..
                }
            ));
        }

        // 3. The cached workers=4 pool stays completely healthy for subsequent calls.
        let mut data = [0_u64; 64];
        parallel_chunks_mut(4, "post-panic check", &mut data, 4, |start, chunk| {
            for (offset, slot) in chunk.iter_mut().enumerate() {
                *slot = (start + offset) as u64 * 3 + 1;
            }
        })
        .expect("pool remains healthy after panic");
        for (i, &value) in data.iter().enumerate() {
            assert_eq!(value, i as u64 * 3 + 1);
        }
    }

    #[test]
    fn try_helpers_preserve_deterministic_first_error_order() {
        let mut items = [0_usize, 1, 2, 3, 4, 5];
        let err = try_parallel_for_each_mut(4, "for_each_err", &mut items, |idx, slot| {
            *slot = idx * 10;
            if idx == 2 || idx == 5 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "item",
                    detail: format!("failed at {idx}"),
                });
            }
            Ok(())
        })
        .expect_err("must report error");
        assert!(
            err.to_string().contains("failed at 2"),
            "must return lowest-index error deterministically, got: {err}"
        );

        let mut buf = [0_u32; 32];
        let err = try_parallel_chunks_mut(4, "chunks_err", &mut buf, 4, |start, chunk| {
            for (i, slot) in chunk.iter_mut().enumerate() {
                *slot = (start + i) as u32;
            }
            if start == 8 || start == 24 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "chunk",
                    detail: format!("chunk at {start}"),
                });
            }
            Ok(())
        })
        .expect_err("must report chunk error");
        assert!(
            err.to_string().contains("chunk at 8"),
            "must return lowest-offset chunk error deterministically, got: {err}"
        );
    }

    #[test]
    fn parallel_chunks_and_for_each_cover_edge_sizes() {
        let mut empty: [u32; 0] = [];
        parallel_chunks_mut(4, "empty", &mut empty, 1, |_, _| {
            panic!("must not run on empty slice");
        })
        .expect("empty chunks");
        parallel_for_each_mut(4, "empty", &mut empty, |_, _| {
            panic!("must not run on empty slice");
        })
        .expect("empty for_each");

        for len in [1_usize, 2, 3, 5, 10, 31, 64] {
            for min_chunk in [0_usize, 1, 3, 16, 100] {
                let mut got = vec![0_usize; len];
                parallel_chunks_mut(6, "edge chunks", &mut got, min_chunk, |start, chunk| {
                    for (offset, slot) in chunk.iter_mut().enumerate() {
                        *slot = start + offset + 100;
                    }
                })
                .expect("edge chunks ok");
                let expected: Vec<usize> = (0..len).map(|i| i + 100).collect();
                assert_eq!(got, expected, "len={len}, min_chunk={min_chunk}");
            }
        }
    }

    #[test]
    fn private_pool_does_not_interfere_with_independent_rayon_pools() {
        let other = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .thread_name(|i| format!("external-rayon-{i}"))
            .build()
            .expect("builds independent rayon pool");

        let external_name = other.install(|| {
            let mut seen_private = None;
            let seen_slot = &mut seen_private;
            scope_workers(3, "coexist", |scope| {
                scope.spawn(move || {
                    *seen_slot = thread::current().name().map(str::to_owned);
                });
            })
            .expect("private pool runs cleanly inside external pool");
            assert!(
                seen_private
                    .as_deref()
                    .is_some_and(|name| name.starts_with("flife-w3-")),
                "expected flife-w3-* private worker, got {seen_private:?}"
            );
            thread::current().name().map(str::to_owned)
        });
        assert!(
            external_name
                .as_deref()
                .is_some_and(|name| name.starts_with("external-rayon-")),
            "external pool thread unaffected, got {external_name:?}"
        );
    }

    #[test]
    fn nested_dispatch_from_worker_or_caller_falls_back_inline_without_deadlock() {
        let mut worker_nested_parallel = None;
        let worker_slot = &mut worker_nested_parallel;
        let caller_nested_parallel = scope_workers(4, "outer", |outer| {
            assert!(outer.is_parallel());
            outer.spawn(move || {
                let inner_par = scope_workers(4, "inner_from_worker", |inner| {
                    let mut buf = [0_u32; 8];
                    parallel_chunks_mut(4, "inner_chunks", &mut buf, 2, |start, chunk| {
                        for (i, slot) in chunk.iter_mut().enumerate() {
                            *slot = (start + i) as u32 + 1;
                        }
                    })
                    .expect("nested chunks succeed inline");
                    assert_eq!(buf, [1, 2, 3, 4, 5, 6, 7, 8]);
                    inner.is_parallel()
                })
                .expect("nested worker scope succeeds inline");
                *worker_slot = Some(inner_par);
            });
            scope_workers(4, "inner_from_caller", |inner| inner.is_parallel())
                .expect("nested caller scope succeeds inline")
        })
        .expect("outer scope succeeds");

        assert_eq!(worker_nested_parallel, Some(false));
        assert!(!caller_nested_parallel);

        // After unwinding/exiting the outer scope, top-level dispatch is parallel again.
        let top_level_parallel =
            scope_workers(4, "after_nested", |scope| scope.is_parallel()).expect("top-level ok");
        assert!(top_level_parallel);
    }

    #[test]
    fn dynamic_task_work_stealing_and_lanes_preserve_order_and_errors() {
        let mut tasks: Vec<usize> = (0..64).collect();
        parallel_tasks(4, "dyn tasks", &mut tasks, |idx, slot| {
            *slot = idx * 7 + 3;
        })
        .expect("parallel_tasks ok");
        for (idx, &val) in tasks.iter().enumerate() {
            assert_eq!(val, idx * 7 + 3);
        }

        let mut lane_counts = [0_usize; 4];
        let mut out = [0_usize; 48];
        try_parallel_tasks_with_lanes(
            4,
            "dyn lanes",
            &mut lane_counts,
            &mut out,
            |idx, slot, count| {
                *count += 1;
                *slot = idx + 100;
                Ok(())
            },
        )
        .expect("try_parallel_tasks_with_lanes ok");
        assert_eq!(lane_counts.iter().sum::<usize>(), 48);
        for (idx, &val) in out.iter().enumerate() {
            assert_eq!(val, idx + 100);
        }

        let mut fail_tasks = [0_usize; 32];
        let err = try_parallel_tasks(4, "dyn err", &mut fail_tasks, |idx, slot| {
            *slot = idx;
            if idx == 9 || idx == 27 {
                return Err(CoreError::NumericalInvalid {
                    quantity: "task",
                    detail: format!("boom at {idx}"),
                });
            }
            Ok(())
        })
        .expect_err("must report lowest-index error");
        assert!(
            err.to_string().contains("boom at 9"),
            "expected deterministic lowest-index error, got: {err}"
        );
    }

    #[test]
    fn overlap_off_cpu_runs_concurrently_within_single_worker_budget_and_handles_panics() {
        // Dedicated worker count (7) so parallel tests do not share a barrier pool.
        let workers = 7_usize;
        let caller = thread::current().id();
        let sync = Barrier::new(2);
        let sync_ref = &sync;

        let ((off_tid, off_name), (inner_workers_seen, cpu_tids)) = overlap_off_cpu(
            workers,
            "overlap test",
            || {
                sync_ref.wait();
                (
                    thread::current().id(),
                    thread::current().name().map(str::to_owned),
                )
            },
            |cpu_w| {
                sync_ref.wait();
                let mut slots: Vec<(thread::ThreadId, Option<String>)> =
                    vec![(caller, None); cpu_w * 4];
                parallel_tasks(cpu_w, "inner overlap tasks", &mut slots, |_, slot| {
                    *slot = (
                        thread::current().id(),
                        thread::current().name().map(str::to_owned),
                    );
                })
                .expect("inner parallel_tasks succeeds inside overlap_off_cpu");
                (cpu_w, slots)
            },
        )
        .expect("overlap_off_cpu succeeds");

        assert_eq!(inner_workers_seen, workers - 1);
        assert_ne!(off_tid, caller, "off_cpu runs on a background pool thread");
        let off_name = off_name.expect("named off_cpu pool thread");
        assert!(
            off_name.starts_with("flife-w7-"),
            "off_cpu must run on flife-w7-*, got `{off_name}`"
        );
        let mut all_tids = HashSet::new();
        all_tids.insert(off_tid);
        for (tid, name) in cpu_tids {
            all_tids.insert(tid);
            if tid != caller {
                let name = name.expect("named inner worker");
                assert!(
                    name.starts_with("flife-w7-"),
                    "inner tasks must reuse flife-w7-*, never build flife-w6-*, got `{name}`"
                );
            }
        }
        assert!(
            all_tids.len() <= workers,
            "distinct OS threads {} exceeded budget {workers}",
            all_tids.len()
        );

        // workers = 1 runs sequentially inline; workers = 2 overlaps 1 background + caller serial.
        let (a1, b1) = overlap_off_cpu(1, "overlap w1", || 11_u32, |w| (w, 22_u32))
            .expect("workers=1 succeeds");
        assert_eq!((a1, b1), (11, (1, 22)));
        let b2 = Barrier::new(2);
        let b2_ref = &b2;
        let (a2, c2) = overlap_off_cpu(
            2,
            "overlap w2",
            || {
                b2_ref.wait();
                thread::current().id()
            },
            |w| {
                b2_ref.wait();
                (w, thread::current().id())
            },
        )
        .expect("workers=2 succeeds");
        assert_ne!(a2, caller);
        assert_eq!(c2, (1, caller));

        // Panic in off_cpu or on_cpu returns StateConflict and restores TLS cleanly.
        assert!(matches!(
            overlap_off_cpu(workers, "panic off", || -> () { panic!("off boom") }, |_| 1),
            Err(CoreError::StateConflict { .. })
        ));
        assert!(matches!(
            overlap_off_cpu(workers, "panic on", || 1, |_| -> () { panic!("on boom") }),
            Err(CoreError::StateConflict { .. })
        ));
        let (ok_a, ok_b) =
            overlap_off_cpu(workers, "after panic", || 7, |w| w).expect("pool healthy after panic");
        assert_eq!((ok_a, ok_b), (7, workers - 1));
    }

    #[test]
    fn binary_tree_fanout_completes_every_task_lane_and_lowest_error() {
        for workers in [1_usize, 2, 3, 5, 16, 32] {
            let mut items: Vec<usize> = vec![0; 197];
            parallel_tasks(workers, "fanout tasks", &mut items, |idx, slot| {
                *slot = idx.wrapping_mul(17) ^ 0x5A;
            })
            .expect("parallel_tasks");
            for (idx, &val) in items.iter().enumerate() {
                assert_eq!(val, idx.wrapping_mul(17) ^ 0x5A, "w={workers} idx={idx}");
            }

            let mut lanes = vec![0_usize; workers];
            let mut tasks: Vec<usize> = vec![0; 133];
            try_parallel_tasks_with_lanes(
                workers,
                "fanout lanes",
                &mut lanes,
                &mut tasks,
                |idx, slot, lane| {
                    *slot = idx + 1;
                    *lane += 1;
                    Ok(())
                },
            )
            .expect("try_parallel_tasks_with_lanes");
            assert_eq!(lanes.iter().sum::<usize>(), 133);
            for (idx, &val) in tasks.iter().enumerate() {
                assert_eq!(val, idx + 1);
            }

            let mut indexed: Vec<usize> = vec![0; 65];
            parallel_for_each_mut(workers, "fanout indexed", &mut indexed, |idx, slot| {
                *slot = idx * 3 + 1;
            })
            .expect("parallel_for_each_mut");
            for (idx, &val) in indexed.iter().enumerate() {
                assert_eq!(val, idx * 3 + 1);
            }

            // Deterministic lowest-index error reporting across binary-tree fanout
            // and sharded work stealing (multiple errors in descending worker shards).
            let mut err_items: Vec<usize> = (0..40).collect();
            let err = try_parallel_for_each_mut(workers, "fanout err", &mut err_items, |idx, _| {
                if idx == 13 || idx == 29 {
                    Err(CoreError::StateConflict {
                        operation: "fanout err",
                        detail: format!("err-{idx}"),
                    })
                } else {
                    Ok(())
                }
            })
            .expect_err("expected lowest-index error");
            assert!(
                err.to_string().contains("err-13"),
                "w={workers} expected err-13, got {err}"
            );

            let mut steal_err_tasks: Vec<usize> = vec![0; 129];
            let err =
                try_parallel_tasks(workers, "steal err", &mut steal_err_tasks, |idx, slot| {
                    *slot = idx + 7;
                    if matches!(idx, 7 | 41 | 88 | 127) {
                        Err(CoreError::StateConflict {
                            operation: "steal err",
                            detail: format!("steal-{idx}"),
                        })
                    } else {
                        Ok(())
                    }
                })
                .expect_err("expected lowest-index steal error");
            assert!(
                err.to_string().contains("steal-7"),
                "w={workers} expected steal-7, got {err}"
            );

            let mut lane_err_lanes = vec![0_usize; workers];
            let mut lane_err_tasks: Vec<usize> = vec![0; 97];
            let err = try_parallel_tasks_with_lanes(
                workers,
                "lane steal err",
                &mut lane_err_lanes,
                &mut lane_err_tasks,
                |idx, slot, lane| {
                    *slot = idx + 1;
                    *lane += 1;
                    if matches!(idx, 19 | 53 | 91) {
                        Err(CoreError::StateConflict {
                            operation: "lane steal err",
                            detail: format!("lane-{idx}"),
                        })
                    } else {
                        Ok(())
                    }
                },
            )
            .expect_err("expected lowest-index lane error");
            assert!(
                err.to_string().contains("lane-19"),
                "w={workers} expected lane-19, got {err}"
            );
        }
    }

    #[test]
    fn sharded_work_stealing_rebalances_imbalanced_shards_and_recovers_after_panic() {
        // Put heavy work on the first shard (indices 0..16) and tiny work on
        // the rest; fast workers must steal the tail of shard 0 without losing
        // or double-running any index.
        let mut seen = vec![0_u32; 64];
        parallel_tasks(8, "imbalanced steal", &mut seen, |idx, slot| {
            if idx < 16 {
                std::thread::yield_now();
            }
            *slot += 1;
        })
        .expect("imbalanced steal succeeds");
        assert!(seen.iter().all(|&count| count == 1));

        // Panic inside a sharded task must map to StateConflict and leave the
        // cached pool healthy for subsequent sharded calls.
        let mut panic_tasks = vec![0_u32; 32];
        let err = parallel_tasks(4, "sharded panic", &mut panic_tasks, |idx, slot| {
            if idx == 17 {
                panic!("synthetic sharded panic");
            }
            *slot = 1;
        })
        .expect_err("panic maps to StateConflict");
        assert!(matches!(
            err,
            CoreError::StateConflict {
                operation: "sharded panic",
                ..
            }
        ));

        let mut after = vec![0_u32; 48];
        try_parallel_tasks(4, "post-sharded panic", &mut after, |idx, slot| {
            *slot = (idx as u32) * 2 + 1;
            Ok(())
        })
        .expect("pool healthy after sharded panic");
        for (idx, &val) in after.iter().enumerate() {
            assert_eq!(val, (idx as u32) * 2 + 1);
        }
    }

    #[test]
    fn calling_thread_participates_inline_and_overlap_supports_lanes() {
        // Dedicated worker count (6) so parallel tests never share barriers.
        let workers = 6_usize;
        let caller = thread::current().id();

        // 1. All `workers` threads (calling thread + `workers - 1` background
        //    pool threads) must participate concurrently in `parallel_tasks`.
        let barrier = Barrier::new(workers);
        let barrier_ref = &barrier;
        let mut tids: Vec<Option<thread::ThreadId>> = vec![None; workers];
        parallel_tasks(workers, "caller inline barrier", &mut tids, |_, slot| {
            barrier_ref.wait();
            *slot = Some(thread::current().id());
        })
        .expect("all 6 threads reach barrier");
        assert_eq!(
            tids[0],
            Some(caller),
            "task 0 must run inline on the calling thread"
        );
        let distinct: HashSet<_> = tids.into_iter().flatten().collect();
        assert_eq!(distinct.len(), workers);

        // 2. Large task count exercises guided self-scheduling (> 32 * 4 * workers)
        //    with exact 1-to-1 coverage and deterministic lowest-index error.
        let mut large = vec![0_usize; 4096];
        parallel_tasks(workers, "guided large", &mut large, |idx, slot| {
            *slot = idx.wrapping_mul(13) ^ 0xA5A5;
        })
        .expect("guided large succeeds");
        for (idx, &val) in large.iter().enumerate() {
            assert_eq!(val, idx.wrapping_mul(13) ^ 0xA5A5);
        }

        // 3. `try_parallel_tasks_with_lanes` inside `overlap_off_cpu` never
        //    deadlocks, executes task 0 inline on the caller, and stays within
        //    the `workers` total OS-thread budget.
        let sync = Barrier::new(2);
        let sync_ref = &sync;
        let (off_tid, (lane_tids, lane_sum)) = overlap_off_cpu(
            workers,
            "overlap lanes",
            || {
                sync_ref.wait();
                thread::current().id()
            },
            |cpu_w| {
                sync_ref.wait();
                let mut lanes = vec![0_usize; cpu_w];
                let mut tasks: Vec<Option<thread::ThreadId>> = vec![None; cpu_w * 4];
                try_parallel_tasks_with_lanes(
                    cpu_w,
                    "inner overlap lanes",
                    &mut lanes,
                    &mut tasks,
                    |_, slot, lane_count| {
                        *lane_count += 1;
                        *slot = Some(thread::current().id());
                        Ok(())
                    },
                )
                .expect("inner overlap lanes succeed");
                (tasks, lanes.iter().sum::<usize>())
            },
        )
        .expect("overlap_off_cpu with lanes succeeds");
        assert_ne!(off_tid, caller);
        assert_eq!(lane_tids[0], Some(caller));
        assert_eq!(lane_sum, (workers - 1) * 4);
        let mut all_tids: HashSet<_> = lane_tids.into_iter().flatten().collect();
        all_tids.insert(off_tid);
        assert!(all_tids.len() <= workers);
    }

    #[test]
    fn try_parallel_tasks_with_init_reuses_worker_state_and_orders_errors() {
        let init_calls = AtomicUsize::new(0);
        let mut out = vec![0_usize; 64];
        try_parallel_tasks_with_init(
            4,
            "init reuse test",
            &mut out,
            || {
                init_calls.fetch_add(1, Ordering::Relaxed);
                100_usize
            },
            |index, slot, state| {
                *state += 1;
                *slot = index + 1;
                Ok(())
            },
        )
        .expect("init parallel tasks succeed");
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i + 1);
        }
        let calls = init_calls.load(Ordering::Relaxed);
        assert!(
            (1..=32).contains(&calls),
            "expected per-split init reuse (<= 32 of 64 tasks), got {calls}"
        );

        // Lowest-index error wins deterministically across workers.
        let mut err_tasks = vec![0_usize; 32];
        let err = try_parallel_tasks_with_init(
            4,
            "init error order",
            &mut err_tasks,
            || 0_usize,
            |index, _, _| {
                if index == 7 || index == 19 || index == 29 {
                    Err(CoreError::StateConflict {
                        operation: "init error order",
                        detail: format!("task {index}"),
                    })
                } else {
                    Ok(())
                }
            },
        )
        .expect_err("must report lowest failing task");
        assert!(
            err.to_string().contains("task 7"),
            "expected task 7, got {err}"
        );

        // Capped path inside `overlap_off_cpu` (`bg < free` ->
        // `join_indexed_capped_with_init` calls `init` at most `workers` times).
        let capped_inits = AtomicUsize::new(0);
        let sync = Barrier::new(2);
        let sync_ref = &sync;
        let (_, capped_out) = overlap_off_cpu(
            6,
            "overlap init test",
            || {
                sync_ref.wait();
                sync_ref.wait();
            },
            |_| {
                sync_ref.wait();
                let mut tasks = vec![0_usize; 32];
                try_parallel_tasks_with_init(
                    3,
                    "inner capped init",
                    &mut tasks,
                    || {
                        capped_inits.fetch_add(1, Ordering::Relaxed);
                        0_usize
                    },
                    |idx, slot, _| {
                        *slot = idx + 1;
                        Ok(())
                    },
                )
                .expect("capped init succeeds");
                sync_ref.wait();
                tasks
            },
        )
        .expect("overlap_off_cpu succeeds");
        for (i, &v) in capped_out.iter().enumerate() {
            assert_eq!(v, i + 1);
        }
        assert!(
            capped_inits.load(Ordering::Relaxed) <= 3,
            "capped path must init at most worker-budget leaves"
        );
    }

    #[test]
    fn overlap_tasks_and_cpu_runs_parallel_copies_and_cpu_within_single_budget() {
        let mut off_tasks = vec![0_usize; 17];
        let (off_res, (inner_w, cpu_tasks)) = overlap_tasks_and_cpu(
            8,
            "overlap tasks test",
            &mut off_tasks,
            3,
            |idx, slot| {
                *slot = (idx + 1) * 10;
                Ok(())
            },
            |cpu_w| {
                let mut cpu = vec![0_usize; 24];
                parallel_tasks(cpu_w, "inner cpu", &mut cpu, |idx, slot| {
                    *slot = idx + 100;
                })
                .expect("inner cpu succeeds");
                (cpu_w, cpu)
            },
        )
        .expect("overlap_tasks_and_cpu succeeds");
        off_res.expect("all off tasks succeed");
        assert_eq!(inner_w, 5);
        for (i, &v) in off_tasks.iter().enumerate() {
            assert_eq!(v, (i + 1) * 10);
        }
        for (i, &v) in cpu_tasks.iter().enumerate() {
            assert_eq!(v, i + 100);
        }

        // Deterministic lowest-index error ordering across parallel off tasks.
        let mut err_tasks = vec![0_usize; 12];
        let (err_res, _) = overlap_tasks_and_cpu(
            6,
            "overlap error order",
            &mut err_tasks,
            3,
            |idx, _| {
                if idx == 3 || idx == 9 {
                    Err(CoreError::StateConflict {
                        operation: "off_task",
                        detail: format!("fail-{idx}"),
                    })
                } else {
                    Ok(())
                }
            },
            |_| (),
        )
        .expect("overlap scope succeeds");
        let err = err_res.expect_err("must surface lowest-index error");
        assert!(err.to_string().contains("fail-3"), "got {err}");

        // Nested call with empty `off_tasks` must cap inner worker count to 1,
        // and panics in `on_cpu` must be caught into `StateConflict`.
        let (_, nested_cpu_w) = overlap_off_cpu(
            4,
            "outer overlap",
            || (),
            |_| {
                let mut empty: [usize; 0] = [];
                let (r, w) = overlap_tasks_and_cpu(
                    8,
                    "nested empty",
                    &mut empty,
                    2,
                    |_, _| Ok(()),
                    |cpu_w| cpu_w,
                )
                .expect("nested empty succeeds");
                r.expect("empty off succeeds");
                w
            },
        )
        .expect("outer overlap succeeds");
        assert_eq!(nested_cpu_w, 1);

        let mut empty: [usize; 0] = [];
        let panic_err = overlap_tasks_and_cpu(
            4,
            "empty panic",
            &mut empty,
            1,
            |_, _| Ok(()),
            |_| -> usize { panic!("boom") },
        )
        .expect_err("panic in on_cpu must be caught");
        assert!(matches!(panic_err, CoreError::StateConflict { .. }));
    }
}
