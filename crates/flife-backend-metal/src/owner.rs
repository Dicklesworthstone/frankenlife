//! The Metal owner (FL-028; plan §9.5, §10.3, §12.4): every device buffer a
//! backend uses, with its state, its typed handle, its leases and the
//! commands that bind it.
//!
//! - [`DeviceOwner`] allocates typed buffers ([`Buffer<f32>`],
//!   [`Buffer<u32>`]) within a declared byte budget. It is the only path by
//!   which a command binds them ([`DeviceOwner::submit_batch`], or
//!   [`DeviceOwner::submit`] for one kernel).
//! - A command is one or more ordered kernels in one command buffer (FL-029):
//!   each kernel reads what earlier ones wrote, and the bindings of all of
//!   them are checked, held and released as one command.
//! - A buffer has any number of immutable readers or one writer, never
//!   both. Readers are [`ReadLease`]s (rendering, checkpointing, host
//!   readback) and the commands that read it. The writer is a
//!   [`WriteLease`] (host writes) or the command that writes it. One buffer
//!   bound twice to a command, once written, is refused as an alias.
//! - A command keeps every buffer it binds until its completion is
//!   verified. The gateway's batch waits for the command buffer and checks
//!   its status, and only then are the bindings released. While it
//!   runs, every other thread sees those buffers as
//!   [`ResourceState::Computing`] and is refused incompatible access.
//! - A command that fails after it was committed may have written part of
//!   its outputs. Those buffers become undefined and refuse reads until they
//!   are rewritten. A command refused before it was encoded changes nothing.
//! - Retiring a buffer refuses new use at once, and frees it when its last
//!   lease or command releases it. A handle to a freed buffer is stale and
//!   refused, even after its slot is reused, and so is a handle of another
//!   owner.
//! - A lease keeps the owner's table alive and is released when dropped,
//!   so a consumer that exits, or unwinds, releases what it held.

use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Duration;

use flife_core::CoreError;
use flife_core::ids::ResourceEpoch;
use flife_core::pool;
use ft_kernel_metal::Error as MetalError;
use ft_kernel_metal::compute::{
    Argument, Batch as GatewayBatch, Gateway, Grid, Input, Library, MAX_ARGUMENTS, MathMode,
    Output, Pipeline, SharedBuffer,
};

/// An element type a device buffer holds: `f32` or `u32`.
pub trait Element: Copy + Default + Send + Sync + 'static {
    /// Its name, for messages.
    const NAME: &'static str;

    /// A device buffer holding `data`.
    ///
    /// # Errors
    /// The gateway's.
    fn upload(gateway: &Gateway, data: &[Self]) -> Result<SharedBuffer, MetalError>;

    /// Overwrite `data.len()` elements of `buffer`, from element `offset`.
    ///
    /// # Errors
    /// The gateway's, for a range outside the buffer; nothing is written.
    fn write(buffer: &mut SharedBuffer, offset: usize, data: &[Self]) -> Result<(), MetalError>;

    /// Copy the first `out.len()` elements of `buffer` out.
    ///
    /// # Errors
    /// The gateway's, for more elements than the buffer holds.
    fn read(buffer: &SharedBuffer, out: &mut [Self]) -> Result<(), MetalError>;
}

impl Element for f32 {
    const NAME: &'static str = "f32";

    fn upload(gateway: &Gateway, data: &[Self]) -> Result<SharedBuffer, MetalError> {
        gateway.buffer_f32(data)
    }

    fn write(buffer: &mut SharedBuffer, offset: usize, data: &[Self]) -> Result<(), MetalError> {
        buffer.write_f32(offset, data)
    }

    fn read(buffer: &SharedBuffer, out: &mut [Self]) -> Result<(), MetalError> {
        buffer.read_f32(out)
    }
}

impl Element for u32 {
    const NAME: &'static str = "u32";

    fn upload(gateway: &Gateway, data: &[Self]) -> Result<SharedBuffer, MetalError> {
        gateway.buffer_u32(data)
    }

    fn write(buffer: &mut SharedBuffer, offset: usize, data: &[Self]) -> Result<(), MetalError> {
        buffer.write_u32(offset, data)
    }

    fn read(buffer: &SharedBuffer, out: &mut [Self]) -> Result<(), MetalError> {
        buffer.read_u32(out)
    }
}

/// A buffer's state (plan §9.5), from its current use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceState {
    /// Allocated zeroed with nothing written yet, or undefined after a
    /// command that failed while writing it.
    Available,
    /// Bound to a running command, or held by a host writer.
    Computing,
    /// Holding what a completed command or a host writer wrote, with no
    /// renderer or checkpoint reading it.
    Committed,
    /// Leased to a renderer.
    Rendering,
    /// Leased to a checkpoint writer.
    Checkpointing,
    /// Retired: refused to new use, and freed once its last lease or
    /// command releases it.
    Retiring,
}

/// Why a [`ReadLease`] is held. Each purpose has its own lease limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Purpose {
    /// A renderer reads it.
    Rendering,
    /// A checkpoint writer reads it.
    Checkpointing,
    /// The host copies a command's results out.
    Readback,
}

const PURPOSES: usize = 3;

impl Purpose {
    const fn index(self) -> usize {
        match self {
            Self::Rendering => 0,
            Self::Checkpointing => 1,
            Self::Readback => 2,
        }
    }

    /// The purpose's name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rendering => "rendering",
            Self::Checkpointing => "checkpointing",
            Self::Readback => "readback",
        }
    }
}

/// What an owner admits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Device bytes its buffers may hold at once, retiring ones included.
    /// An owner admits no more than the device's headroom as it opens
    /// ([`DeviceOwner::open`]).
    pub bytes: u64,
    /// Read leases one purpose may hold at once (plan §9.5: outstanding
    /// leases are limited per consumer).
    pub leases_per_purpose: u32,
}

impl Limits {
    /// No limit but the device's.
    pub const UNBOUNDED: Self = Self {
        bytes: u64::MAX,
        leases_per_purpose: u32::MAX,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Handle {
    owner: u64,
    index: u32,
    generation: u32,
}

/// A typed handle to one of a [`DeviceOwner`]'s buffers: its elements are
/// `T`, and its length counts them. It is only a name. Every access goes
/// through the owner, which refuses a handle whose buffer was freed or that
/// another owner issued.
pub struct Buffer<T> {
    handle: Handle,
    element: PhantomData<fn() -> T>,
}

impl<T> Clone for Buffer<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Buffer<T> {}

impl<T> PartialEq for Buffer<T> {
    fn eq(&self, other: &Self) -> bool {
        self.handle == other.handle
    }
}

impl<T> Eq for Buffer<T> {}

impl<T: Element> fmt::Debug for Buffer<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Buffer<{}>(#{} gen {} of owner {})",
            T::NAME,
            self.handle.index,
            self.handle.generation,
            self.handle.owner
        )
    }
}

impl<T: Element> Buffer<T> {
    /// This buffer, bound for a command to read.
    #[must_use]
    pub const fn reads(self) -> Binding {
        Binding {
            handle: self.handle,
            access: Access::Read,
        }
    }

    /// This buffer, bound for a command to write.
    #[must_use]
    pub const fn writes(self) -> Binding {
        Binding {
            handle: self.handle,
            access: Access::Write,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Access {
    Read,
    Write,
}

/// One buffer bound to a command at the next argument index, read or
/// written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    handle: Handle,
    access: Access,
}

/// One kernel of a command (FL-029): `pipeline` over `grid`, with
/// `bindings` at argument indices `0..`.
#[derive(Clone, Copy)]
pub struct Kernel<'a> {
    /// The compute pipeline.
    pub pipeline: &'a Pipeline,
    /// Its buffer arguments, in index order, each read or written.
    pub bindings: &'a [Binding],
    /// Its dispatch geometry.
    pub grid: Grid,
}

impl fmt::Debug for Kernel<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Kernel")
            .field("bindings", &self.bindings)
            .field("grid", &self.grid)
            .finish_non_exhaustive()
    }
}

/// A completed command.
#[derive(Debug, Clone, PartialEq)]
pub struct Receipt {
    /// The epoch each buffer it wrote now holds, in order of each buffer's
    /// first binding. A buffer several of its kernels wrote advances one
    /// epoch: only the command's final contents are ever observable.
    pub written: Vec<ResourceEpoch>,
    /// Kernels it ran, in order, in one command buffer.
    pub kernels: usize,
    /// The device's time for its command buffer, in seconds, from the GPU
    /// starting it to finishing it.
    pub device_seconds: f64,
}

/// What an owner's commands have taken on the device (FL-029): each
/// command that completed, and their command buffers' device time summed
/// ([`DeviceOwner::device_time`]). Clones of an owner share it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceTime {
    /// Commands that completed.
    pub commands: u64,
    /// Their [`Receipt::device_seconds`], summed, in nanoseconds.
    pub nanoseconds: u64,
}

/// `seconds` of device time in whole nanoseconds: 0 for a time that is
/// negative or not a number, `u64::MAX` past it.
pub(crate) fn nanoseconds(seconds: f64) -> u64 {
    Duration::try_from_secs_f64(seconds)
        .map_or(0, |time| u64::try_from(time.as_nanos()).unwrap_or(u64::MAX))
}

/// One buffer a command binds, after its bindings were checked.
struct Bound {
    handle: Handle,
    written: bool,
    memory: Arc<RwLock<SharedBuffer>>,
}

/// A bound buffer's lock while its command runs: written buffers are held
/// exclusively, read ones shared.
enum Held<'a> {
    Read(RwLockReadGuard<'a, SharedBuffer>),
    Write(RwLockWriteGuard<'a, SharedBuffer>),
}

/// A bound buffer's registration in the gateway's batch.
#[derive(Clone, Copy)]
enum Slot {
    Input(Input),
    Output(Output),
}

/// What an owner holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Usage {
    /// Live buffers, retiring ones included.
    pub buffers: usize,
    /// Their bytes.
    pub bytes: u64,
    /// Of them, retiring.
    pub retiring: usize,
    /// Read leases held, by purpose: rendering, checkpointing, readback.
    pub read_leases: [u32; PURPOSES],
    /// Write leases held.
    pub write_leases: usize,
    /// Commands running.
    pub running: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Writer {
    Host,
    Command,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Contents {
    Zeroed,
    Defined,
    Undefined,
}

struct Resident {
    memory: Arc<RwLock<SharedBuffer>>,
    element: &'static str,
    len: usize,
    bytes: u64,
    epoch: u64,
    contents: Contents,
    writer: Option<Writer>,
    computing: u32,
    leases: [u32; PURPOSES],
    retiring: bool,
}

impl Resident {
    fn readers(&self) -> u64 {
        u64::from(self.computing) + self.leases.iter().map(|&n| u64::from(n)).sum::<u64>()
    }

    fn unused(&self) -> bool {
        self.writer.is_none() && self.readers() == 0
    }

    fn state(&self) -> ResourceState {
        if self.retiring {
            ResourceState::Retiring
        } else if self.writer.is_some() || self.computing > 0 {
            ResourceState::Computing
        } else if self.leases[Purpose::Checkpointing.index()] > 0 {
            ResourceState::Checkpointing
        } else if self.leases[Purpose::Rendering.index()] > 0 {
            ResourceState::Rendering
        } else if self.contents == Contents::Defined {
            ResourceState::Committed
        } else {
            ResourceState::Available
        }
    }
}

struct Entry {
    generation: u32,
    resident: Option<Resident>,
}

#[derive(Default)]
struct Table {
    entries: Vec<Entry>,
    free: Vec<u32>,
    bytes: u64,
    leases: [u32; PURPOSES],
    write_leases: usize,
    running: usize,
}

fn conflict(detail: String) -> CoreError {
    CoreError::StateConflict {
        operation: "metal resource",
        detail,
    }
}

/// A gateway error as a [`CoreError`]: no device is a missing capability,
/// anything else a refused operation.
pub(crate) fn metal(error: MetalError) -> CoreError {
    match error {
        MetalError::Unavailable => CoreError::MissingCapability {
            capability: "a Metal device".to_owned(),
        },
        other => CoreError::StateConflict {
            operation: "metal dispatch",
            detail: other.to_string(),
        },
    }
}

impl Table {
    fn resident(&mut self, owner: u64, handle: Handle) -> Result<&mut Resident, CoreError> {
        if handle.owner != owner {
            return Err(conflict(format!(
                "buffer #{} belongs to owner {}, not {owner}",
                handle.index, handle.owner
            )));
        }
        let entry = usize::try_from(handle.index)
            .ok()
            .and_then(|index| self.entries.get_mut(index));
        match entry {
            Some(Entry {
                generation,
                resident: Some(resident),
            }) if *generation == handle.generation => Ok(resident),
            _ => Err(conflict(format!(
                "buffer #{} generation {} has been freed",
                handle.index, handle.generation
            ))),
        }
    }

    /// Free a retiring buffer nothing uses any more.
    fn settle(&mut self, handle: Handle) {
        let Some(entry) = usize::try_from(handle.index)
            .ok()
            .and_then(|index| self.entries.get_mut(index))
        else {
            return;
        };
        if entry.generation != handle.generation {
            return;
        }
        let done = entry
            .resident
            .as_ref()
            .is_some_and(|resident| resident.retiring && resident.unused());
        if !done {
            return;
        }
        if let Some(resident) = entry.resident.take() {
            self.bytes = self.bytes.saturating_sub(resident.bytes);
        }
        // A slot whose generations are exhausted is never reused, so no
        // handle can name a later buffer by accident.
        if let Some(next) = entry.generation.checked_add(1) {
            entry.generation = next;
            self.free.push(handle.index);
        }
    }

    fn usage(&self) -> Usage {
        let mut usage = Usage {
            bytes: self.bytes,
            read_leases: self.leases,
            write_leases: self.write_leases,
            running: self.running,
            ..Usage::default()
        };
        for resident in self
            .entries
            .iter()
            .filter_map(|entry| entry.resident.as_ref())
        {
            usage.buffers += 1;
            usage.retiring += usize::from(resident.retiring);
        }
        usage
    }
}

struct Shared {
    id: u64,
    gateway: Gateway,
    limits: Limits,
    table: Mutex<Table>,
    /// [`DeviceTime::commands`].
    commands: AtomicU64,
    /// [`DeviceTime::nanoseconds`].
    device_nanoseconds: AtomicU64,
}

impl Shared {
    fn table(&self) -> MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

static OWNERS: AtomicU64 = AtomicU64::new(1);

/// The owner of a Metal device's buffers for one backend (see the
/// [module documentation](self)). Clones are handles to the same owner and
/// may be used from any thread.
#[derive(Clone)]
pub struct DeviceOwner {
    shared: Arc<Shared>,
}

impl fmt::Debug for DeviceOwner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeviceOwner")
            .field("id", &self.shared.id)
            .field("device", &self.shared.gateway.device_name())
            .field("limits", &self.shared.limits)
            .field("usage", &self.usage())
            .finish()
    }
}

impl DeviceOwner {
    /// An owner of the default Metal device's buffers, admitting `limits`
    /// and no more device bytes than the device's headroom as it opens
    /// (FL-043, plan §19.4): its recommended working set less what this
    /// process's resources hold on it then. [`DeviceOwner::limits`] is what
    /// it admits.
    ///
    /// # Errors
    /// [`CoreError::MissingCapability`] without a Metal device, which is
    /// always the case off macOS.
    pub fn open(limits: Limits) -> Result<Self, CoreError> {
        let gateway = Gateway::open().map_err(metal)?;
        let headroom = gateway
            .recommended_working_set_bytes()
            .saturating_sub(gateway.allocated_bytes());
        let limits = Limits {
            bytes: limits.bytes.min(headroom),
            ..limits
        };
        Ok(Self {
            shared: Arc::new(Shared {
                id: OWNERS.fetch_add(1, Ordering::Relaxed),
                gateway,
                limits,
                table: Mutex::new(Table::default()),
                commands: AtomicU64::new(0),
                device_nanoseconds: AtomicU64::new(0),
            }),
        })
    }

    /// The device's name.
    #[must_use]
    pub fn device_name(&self) -> String {
        self.shared.gateway.device_name()
    }

    /// What this owner admits.
    #[must_use]
    pub fn limits(&self) -> Limits {
        self.shared.limits
    }

    /// The largest buffer the device allocates, in bytes.
    #[must_use]
    pub fn max_buffer_bytes(&self) -> usize {
        self.shared.gateway.max_buffer_length()
    }

    /// The device's recommended working set, in bytes
    /// (`MTLDevice.recommendedMaxWorkingSetSize`).
    #[must_use]
    pub fn device_working_set_bytes(&self) -> u64 {
        self.shared.gateway.recommended_working_set_bytes()
    }

    /// What this process's resources hold on the device now
    /// (`MTLDevice.currentAllocatedSize`): every owner's buffers as the
    /// driver rounds them, the compiled kernels, and whatever else the
    /// process made there, a renderer's included.
    #[must_use]
    pub fn device_allocated_bytes(&self) -> u64 {
        self.shared.gateway.allocated_bytes()
    }

    /// What this owner holds.
    #[must_use]
    pub fn usage(&self) -> Usage {
        self.shared.table().usage()
    }

    /// What this owner's commands have taken on the device since it
    /// opened: every command that completed through
    /// [`DeviceOwner::submit_batch`] or [`DeviceOwner::submit`], whoever
    /// holds the clone that submitted it. A refused or failed command adds
    /// nothing.
    #[must_use]
    pub fn device_time(&self) -> DeviceTime {
        DeviceTime {
            commands: self.shared.commands.load(Ordering::Relaxed),
            nanoseconds: self.shared.device_nanoseconds.load(Ordering::Relaxed),
        }
    }

    /// Compile Metal Shading Language `source` in `mode`.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] when it does not compile.
    pub fn library(&self, source: &str, mode: MathMode) -> Result<Library, CoreError> {
        self.shared
            .gateway
            .library_with(source, mode)
            .map_err(metal)
    }

    /// A new buffer of `len` zeroed elements, [`ResourceState::Available`]
    /// at epoch 0.
    ///
    /// # Errors
    /// As [`DeviceOwner::upload`].
    pub fn zeroed<T: Element>(&self, len: usize) -> Result<Buffer<T>, CoreError> {
        let bytes = Self::bytes_of::<T>(len)?;
        self.admit::<T>(len, bytes, Contents::Zeroed, |gateway| {
            gateway.buffer_zeroed(bytes)
        })
    }

    /// A new buffer holding `data`, [`ResourceState::Committed`] at
    /// epoch 1.
    ///
    /// # Errors
    /// [`CoreError::LayoutMismatch`] for no elements;
    /// [`CoreError::BudgetExhausted`] beyond the owner's byte limit;
    /// [`CoreError::AllocationFailed`] when the device refuses it (above its
    /// largest buffer, for instance). Nothing is allocated on refusal.
    pub fn upload<T: Element>(&self, data: &[T]) -> Result<Buffer<T>, CoreError> {
        let bytes = Self::bytes_of::<T>(data.len())?;
        self.admit::<T>(data.len(), bytes, Contents::Defined, |gateway| {
            T::upload(gateway, data)
        })
    }

    fn bytes_of<T: Element>(len: usize) -> Result<usize, CoreError> {
        if len == 0 {
            return Err(CoreError::LayoutMismatch {
                buffer: "metal buffer",
                detail: "a buffer holds at least one element".to_owned(),
            });
        }
        len.checked_mul(size_of::<T>()).ok_or(CoreError::Overflow {
            quantity: "metal buffer bytes",
        })
    }

    fn admit<T: Element>(
        &self,
        len: usize,
        bytes: usize,
        contents: Contents,
        allocate: impl FnOnce(&Gateway) -> Result<SharedBuffer, MetalError>,
    ) -> Result<Buffer<T>, CoreError> {
        let wide = u64::try_from(bytes).unwrap_or(u64::MAX);
        let mut table = self.shared.table();
        let available = self.shared.limits.bytes.saturating_sub(table.bytes);
        if wide > available {
            return Err(CoreError::BudgetExhausted {
                budget: "metal owner bytes",
                required: wide,
                available,
            });
        }
        let memory = allocate(&self.shared.gateway).map_err(|error| match error {
            MetalError::Unavailable => metal(error),
            _ => CoreError::AllocationFailed {
                buffer: "metal buffer",
                bytes: wide,
            },
        })?;
        let resident = Resident {
            memory: Arc::new(RwLock::new(memory)),
            element: T::NAME,
            len,
            bytes: wide,
            epoch: u64::from(contents == Contents::Defined),
            contents,
            writer: None,
            computing: 0,
            leases: [0; PURPOSES],
            retiring: false,
        };
        let (index, generation) = if let Some(index) = table.free.pop() {
            let Some(entry) = usize::try_from(index)
                .ok()
                .and_then(|at| table.entries.get_mut(at))
            else {
                return Err(conflict(format!("free slot {index} is missing")));
            };
            entry.resident = Some(resident);
            (index, entry.generation)
        } else {
            let index = u32::try_from(table.entries.len()).map_err(|_| CoreError::Overflow {
                quantity: "metal buffer slots",
            })?;
            table.entries.push(Entry {
                generation: 0,
                resident: Some(resident),
            });
            (index, 0)
        };
        table.bytes = table.bytes.saturating_add(wide);
        Ok(Buffer {
            handle: Handle {
                owner: self.shared.id,
                index,
                generation,
            },
            element: PhantomData,
        })
    }

    /// The host's exclusive write access to `buffer`. When the lease is
    /// released the buffer's contents are defined, at its next epoch.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a stale or foreign handle, a
    /// retiring buffer, or one with any reader or writer.
    pub fn write<T: Element>(&self, buffer: Buffer<T>) -> Result<WriteLease<T>, CoreError> {
        let mut table = self.shared.table();
        let resident = table.resident(self.shared.id, buffer.handle)?;
        if resident.retiring {
            return Err(conflict(format!("{buffer:?} is retiring")));
        }
        if resident.writer.is_some() || resident.readers() > 0 {
            return Err(conflict(format!(
                "{buffer:?} is {:?}: a writer needs it unread and unwritten",
                resident.state()
            )));
        }
        resident.writer = Some(Writer::Host);
        let memory = Arc::clone(&resident.memory);
        let len = resident.len;
        table.write_leases += 1;
        Ok(WriteLease {
            shared: Arc::clone(&self.shared),
            handle: buffer.handle,
            memory,
            len,
            element: PhantomData,
        })
    }

    /// Immutable read access to `buffer` for `purpose`: nothing writes it
    /// while the lease is held.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a stale or foreign handle, a
    /// retiring buffer, one being written, or one whose contents are
    /// undefined; [`CoreError::BudgetExhausted`] when `purpose` holds its
    /// limit of leases.
    pub fn read<T: Element>(
        &self,
        buffer: Buffer<T>,
        purpose: Purpose,
    ) -> Result<ReadLease<T>, CoreError> {
        let limit = self.shared.limits.leases_per_purpose;
        let mut table = self.shared.table();
        let held = table.leases[purpose.index()];
        let resident = table.resident(self.shared.id, buffer.handle)?;
        if resident.retiring {
            return Err(conflict(format!("{buffer:?} is retiring")));
        }
        if resident.writer.is_some() {
            return Err(conflict(format!("{buffer:?} is being written")));
        }
        if resident.contents == Contents::Undefined {
            return Err(conflict(format!(
                "{buffer:?} is undefined: a command failed while writing it"
            )));
        }
        if held >= limit {
            return Err(CoreError::BudgetExhausted {
                budget: "metal read leases",
                required: u64::from(held) + 1,
                available: u64::from(limit),
            });
        }
        resident.leases[purpose.index()] += 1;
        let lease = ReadLease {
            shared: Arc::clone(&self.shared),
            handle: buffer.handle,
            memory: Arc::clone(&resident.memory),
            purpose,
            epoch: ResourceEpoch::new(resident.epoch),
            len: resident.len,
            element: PhantomData,
        };
        table.leases[purpose.index()] += 1;
        Ok(lease)
    }

    /// Run `pipeline` over `grid` with `bindings` at argument indices
    /// `0..`: [`DeviceOwner::submit_batch`] of that one kernel.
    ///
    /// # Errors
    /// As [`DeviceOwner::submit_batch`].
    pub fn submit(
        &self,
        pipeline: &Pipeline,
        bindings: &[Binding],
        grid: Grid,
    ) -> Result<Receipt, CoreError> {
        self.submit_batch(&[Kernel {
            pipeline,
            bindings,
            grid,
        }])
    }
}

/// How a command ended when releasing its bound buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReleaseOutcome {
    /// Completed normally on the device: written buffers become defined at the next epoch.
    Completed,
    /// Failed or unwound after submission may have started: written buffers become undefined.
    FailedCommandBuffer,
    /// Refused before submission: written buffers keep their prior contents and epoch.
    Unchanged,
}

impl ReleaseOutcome {
    const fn from_result(outcome: Result<(), &MetalError>) -> Self {
        match outcome {
            Ok(()) => Self::Completed,
            Err(MetalError::CommandBuffer(_)) => Self::FailedCommandBuffer,
            Err(_) => Self::Unchanged,
        }
    }
}

/// Unique buffers per command served from stack storage without heap
/// allocation (`MetalField`, `MetalSensors`, `MetalUptake`, `MetalSettle`, and
/// up to 30-shard `MetalBackend` batches stay within 64 buffers).
const INLINE_BOUND: usize = 64;

/// Total buffer bindings across all kernels of a command served from stack
/// storage without heap allocation (covers up to 32 six-binding controller
/// shards without heap spill).
const INLINE_BINDINGS: usize = 192;

/// Placeholder value for unused slots of an inline `UsesBuf` array.
const DUMMY_USE: (Binding, bool) = (
    Binding {
        handle: Handle {
            owner: 0,
            index: 0,
            generation: 0,
        },
        access: Access::Read,
    },
    false,
);

/// Stack-backed deduplicated buffer-use list with transparent heap fallback for
/// commands touching more than [`INLINE_BOUND`] distinct buffers.
#[expect(
    clippy::large_enum_variant,
    reason = "inline stack storage avoids per-submission heap allocation on the common <=64-buffer path"
)]
enum UsesBuf {
    Inline {
        data: [(Binding, bool); INLINE_BOUND],
        len: usize,
    },
    Heap(Vec<(Binding, bool)>),
}

impl UsesBuf {
    const fn new() -> Self {
        Self::Inline {
            data: [DUMMY_USE; INLINE_BOUND],
            len: 0,
        }
    }

    const fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(items) => items.len(),
        }
    }

    fn as_slice(&self) -> &[(Binding, bool)] {
        match self {
            Self::Inline { data, len } => &data[..*len],
            Self::Heap(items) => items.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [(Binding, bool)] {
        match self {
            Self::Inline { data, len } => &mut data[..*len],
            Self::Heap(items) => items.as_mut_slice(),
        }
    }

    fn push(&mut self, item: (Binding, bool)) {
        match self {
            Self::Inline { data, len } => {
                if *len < INLINE_BOUND {
                    data[*len] = item;
                    *len += 1;
                } else {
                    let mut heap = Vec::with_capacity(INLINE_BOUND * 2);
                    heap.extend_from_slice(data);
                    heap.push(item);
                    *self = Self::Heap(heap);
                }
            }
            Self::Heap(items) => items.push(item),
        }
    }
}

/// Stack-backed `usize` list with transparent heap fallback.
enum IndexBuf<const N: usize> {
    Inline { data: [usize; N], len: usize },
    Heap(Vec<usize>),
}

impl<const N: usize> IndexBuf<N> {
    fn with_expected(expected: usize) -> Self {
        if expected <= N {
            Self::Inline {
                data: [0; N],
                len: 0,
            }
        } else {
            Self::Heap(Vec::with_capacity(expected))
        }
    }

    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline { data, len } => &data[..*len],
            Self::Heap(items) => items.as_slice(),
        }
    }

    fn as_mut_slice(&mut self) -> &mut [usize] {
        match self {
            Self::Inline { data, len } => &mut data[..*len],
            Self::Heap(items) => items.as_mut_slice(),
        }
    }

    fn push(&mut self, value: usize) {
        match self {
            Self::Inline { data, len } => {
                if *len < N {
                    data[*len] = value;
                    *len += 1;
                } else {
                    let mut heap = Vec::with_capacity(N * 2);
                    heap.extend_from_slice(data);
                    heap.push(value);
                    *self = Self::Heap(heap);
                }
            }
            Self::Heap(items) => items.push(value),
        }
    }
}

/// Stack-backed bound-buffer storage held by [`CommandGuard`] until verified
/// completion or unwind.
#[expect(
    clippy::large_enum_variant,
    reason = "inline stack storage avoids per-submission heap allocation on the common <=64-buffer path"
)]
enum BoundList {
    Inline {
        data: [Option<Bound>; INLINE_BOUND],
        len: usize,
    },
    Heap(Vec<Bound>),
}

impl BoundList {
    fn with_exact_capacity(count: usize) -> Self {
        if count <= INLINE_BOUND {
            Self::Inline {
                data: [const { None }; INLINE_BOUND],
                len: 0,
            }
        } else {
            Self::Heap(Vec::with_capacity(count))
        }
    }

    const fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Heap(items) => items.len(),
        }
    }

    fn get(&self, index: usize) -> Option<&Bound> {
        match self {
            Self::Inline { data, len } => {
                if index < *len {
                    data[index].as_ref()
                } else {
                    None
                }
            }
            Self::Heap(items) => items.get(index),
        }
    }

    fn push(&mut self, bound: Bound) {
        match self {
            Self::Inline { data, len } => {
                if *len < INLINE_BOUND {
                    data[*len] = Some(bound);
                    *len += 1;
                } else {
                    let mut heap = Vec::with_capacity(INLINE_BOUND * 2);
                    for entry in data.iter_mut() {
                        if let Some(existing) = entry.take() {
                            heap.push(existing);
                        }
                    }
                    heap.push(bound);
                    *self = Self::Heap(heap);
                }
            }
            Self::Heap(items) => items.push(bound),
        }
    }

    fn for_each(&self, mut f: impl FnMut(&Bound)) {
        match self {
            Self::Inline { data, len } => {
                for entry in &data[..*len] {
                    if let Some(bound) = entry.as_ref() {
                        f(bound);
                    }
                }
            }
            Self::Heap(items) => {
                for bound in items {
                    f(bound);
                }
            }
        }
    }
}

/// Stack-backed `RwLock` guard list held across a command's submission.
#[expect(
    clippy::large_enum_variant,
    reason = "inline stack storage avoids per-submission heap allocation on the common <=64-buffer path"
)]
enum HeldBuf<'a> {
    Inline {
        data: [Option<(usize, Held<'a>)>; INLINE_BOUND],
        len: usize,
    },
    Heap(Vec<(usize, Held<'a>)>),
}

impl<'a> HeldBuf<'a> {
    fn with_exact_capacity(count: usize) -> Self {
        if count <= INLINE_BOUND {
            Self::Inline {
                data: [const { None }; INLINE_BOUND],
                len: 0,
            }
        } else {
            Self::Heap(Vec::with_capacity(count))
        }
    }

    fn push(&mut self, item: (usize, Held<'a>)) {
        match self {
            Self::Inline { data, len } => {
                if *len < INLINE_BOUND {
                    data[*len] = Some(item);
                    *len += 1;
                } else {
                    let mut heap = Vec::with_capacity(INLINE_BOUND * 2);
                    for entry in data.iter_mut() {
                        if let Some(existing) = entry.take() {
                            heap.push(existing);
                        }
                    }
                    heap.push(item);
                    *self = Self::Heap(heap);
                }
            }
            Self::Heap(items) => items.push(item),
        }
    }

    fn register<'h>(&'h mut self, batch: &mut GatewayBatch<'h>, slots: &mut [Option<Slot>]) {
        match self {
            Self::Inline { data, len } => {
                for entry in &mut data[..*len] {
                    if let Some((at, lock)) = entry.as_mut() {
                        slots[*at] = Some(match lock {
                            Held::Read(memory) => Slot::Input(batch.input(memory)),
                            Held::Write(memory) => Slot::Output(batch.output(memory)),
                        });
                    }
                }
            }
            Self::Heap(entries) => {
                for (at, lock) in entries.iter_mut() {
                    slots[*at] = Some(match lock {
                        Held::Read(memory) => Slot::Input(batch.input(memory)),
                        Held::Write(memory) => Slot::Output(batch.output(memory)),
                    });
                }
            }
        }
    }
}

/// RAII guard ensuring a command's bound buffers and `table.running` counter
/// are always released even if encoding, submission, or allocation unwinds.
struct CommandGuard<'a> {
    owner: &'a DeviceOwner,
    bound: BoundList,
    released: bool,
}

impl<'a> CommandGuard<'a> {
    const fn new(owner: &'a DeviceOwner, bound: BoundList) -> Self {
        Self {
            owner,
            bound,
            released: false,
        }
    }

    fn finish(mut self, outcome: Result<(), &MetalError>) -> Vec<ResourceEpoch> {
        self.released = true;
        self.owner
            .release(&self.bound, ReleaseOutcome::from_result(outcome))
    }
}

impl Drop for CommandGuard<'_> {
    fn drop(&mut self) {
        if !self.released {
            let _ = self
                .owner
                .release(&self.bound, ReleaseOutcome::FailedCommandBuffer);
        }
    }
}

impl DeviceOwner {
    /// Run `kernels` in order as one command: one command buffer, committed
    /// once, its completion verified once. Each kernel reads what earlier
    /// ones wrote. The command keeps every buffer it binds from the first
    /// kernel to the verified completion of the last (see the [module
    /// documentation](self)).
    ///
    /// The bindings are checked as one command. A buffer any kernel writes
    /// needs no other reader or writer; a buffer the kernels only read needs
    /// no writer. A buffer whose first binding reads it needs defined
    /// contents, so an undefined buffer may be rewritten by one kernel and
    /// read by a later one.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`], with nothing bound or run, for no
    /// kernels, a stale, foreign or retiring buffer, one buffer bound twice
    /// to a kernel and written there, a written buffer with any reader or
    /// writer, a read-only buffer being written, or a buffer read first
    /// while undefined. The gateway's refusal or failure, after which the
    /// bindings are released: buffers the command wrote are undefined if its
    /// command buffer failed, and unchanged if the gateway refused a kernel
    /// before anything was encoded.
    #[expect(
        clippy::too_many_lines,
        reason = "zero-allocation inline staging with strict lock ordering and unwind safety"
    )]
    pub fn submit_batch(&self, kernels: &[Kernel<'_>]) -> Result<Receipt, CoreError> {
        let (bound, binding_map) = self.bind_kernels(kernels)?;
        let guard = CommandGuard::new(self, bound);
        let outcome = {
            // Lock-ordering invariant: `self.shared.table()` (Level 1) is never
            // held while acquiring any buffer `memory` RwLock (Level 2), and
            // multiple `memory` locks are always acquired in strictly ascending
            // `handle.index` order to eliminate any multi-buffer cycle.
            let n = guard.bound.len();
            let mut order = IndexBuf::<INLINE_BOUND>::with_expected(n);
            let mut sorted = true;
            let mut prev_index = 0_u32;
            for at in 0..n {
                order.push(at);
                let handle_idx = guard.bound.get(at).map_or(u32::MAX, |b| b.handle.index);
                if at > 0 && handle_idx < prev_index {
                    sorted = false;
                }
                prev_index = handle_idx;
            }
            if !sorted {
                order.as_mut_slice().sort_unstable_by_key(|&at| {
                    guard.bound.get(at).map_or(u32::MAX, |b| b.handle.index)
                });
            }
            let mut held = HeldBuf::with_exact_capacity(n);
            for &at in order.as_slice() {
                let Some(buffer) = guard.bound.get(at) else {
                    continue;
                };
                let lock = if buffer.written {
                    Held::Write(
                        buffer
                            .memory
                            .write()
                            .unwrap_or_else(PoisonError::into_inner),
                    )
                } else {
                    Held::Read(buffer.memory.read().unwrap_or_else(PoisonError::into_inner))
                };
                held.push((at, lock));
            }
            let mut batch = self.shared.gateway.batch();
            let mut slots_inline = [None; INLINE_BOUND];
            let mut slots_heap = if n <= INLINE_BOUND {
                Vec::new()
            } else {
                vec![None; n]
            };
            let slots: &mut [Option<Slot>] = if n <= INLINE_BOUND {
                &mut slots_inline[..n]
            } else {
                &mut slots_heap
            };
            held.register(&mut batch, slots);
            let mut encoded = Ok(());
            let map_slice = binding_map.as_slice();
            let mut map_cursor = 0_usize;
            for kernel in kernels {
                let arg_count = kernel.bindings.len();
                let arg_indices = &map_slice[map_cursor..map_cursor + arg_count];
                map_cursor += arg_count;
                let resolve = |idx: usize, access: Access| -> Option<Argument> {
                    match (slots.get(idx)?.as_ref()?, access) {
                        (Slot::Output(output), Access::Write) => Some(output.write()),
                        (Slot::Output(output), Access::Read) => Some(output.read()),
                        (Slot::Input(input), Access::Read) => Some(input.read()),
                        (Slot::Input(_), Access::Write) => None,
                    }
                };
                if arg_count == 0 {
                    encoded = batch.dispatch(kernel.pipeline, &[], kernel.grid);
                } else if arg_count <= MAX_ARGUMENTS {
                    let Some(first) = resolve(arg_indices[0], kernel.bindings[0].access) else {
                        encoded = Err(MetalError::Kernel(
                            "a binding does not match what its buffer was bound for".to_owned(),
                        ));
                        break;
                    };
                    let mut arg_buf = [first; MAX_ARGUMENTS];
                    let mut valid = true;
                    for (dst, (&idx, binding)) in arg_buf[1..arg_count].iter_mut().zip(
                        arg_indices[1..arg_count]
                            .iter()
                            .zip(&kernel.bindings[1..arg_count]),
                    ) {
                        let Some(arg) = resolve(idx, binding.access) else {
                            valid = false;
                            break;
                        };
                        *dst = arg;
                    }
                    if !valid {
                        encoded = Err(MetalError::Kernel(
                            "a binding does not match what its buffer was bound for".to_owned(),
                        ));
                        break;
                    }
                    encoded = batch.dispatch(kernel.pipeline, &arg_buf[..arg_count], kernel.grid);
                } else {
                    let arguments: Option<Vec<Argument>> = arg_indices
                        .iter()
                        .zip(kernel.bindings)
                        .map(|(&idx, binding)| resolve(idx, binding.access))
                        .collect();
                    let Some(arguments) = arguments else {
                        encoded = Err(MetalError::Kernel(
                            "a binding does not match what its buffer was bound for".to_owned(),
                        ));
                        break;
                    };
                    encoded = batch.dispatch(kernel.pipeline, &arguments, kernel.grid);
                }
                if encoded.is_err() {
                    break;
                }
            }
            encoded.and_then(|()| batch.submit())
        };
        let written = guard.finish(outcome.as_ref().map(|_| ()));
        outcome.map_err(metal).map(|completed| {
            self.shared.commands.fetch_add(1, Ordering::Relaxed);
            self.shared
                .device_nanoseconds
                .fetch_add(nanoseconds(completed.device_seconds), Ordering::Relaxed);
            Receipt {
                written,
                kernels: completed.kernels,
                device_seconds: completed.device_seconds,
            }
        })
    }

    /// Check every kernel's bindings as one command, then mark every buffer
    /// it binds, returning both the deduplicated buffers in order of first
    /// binding and the flat per-binding index map into that list.
    fn bind_kernels(
        &self,
        kernels: &[Kernel<'_>],
    ) -> Result<(BoundList, IndexBuf<INLINE_BINDINGS>), CoreError> {
        let total_bindings: usize = kernels.iter().map(|kernel| kernel.bindings.len()).sum();
        self.bind_iter(
            kernels.len(),
            total_bindings,
            kernels.iter().map(|kernel| kernel.bindings),
        )
    }

    fn bind_iter<'a>(
        &self,
        kernel_count: usize,
        total_bindings: usize,
        kernels: impl Iterator<Item = &'a [Binding]>,
    ) -> Result<(BoundList, IndexBuf<INLINE_BINDINGS>), CoreError> {
        if kernel_count == 0 {
            return Err(conflict("a command of no kernels".to_owned()));
        }
        // Each buffer once: whether any kernel writes it, and whether its
        // first binding reads it, plus the flat index of every kernel binding
        // into `uses` so `submit_batch` resolves arguments in O(1) without
        // re-scanning.
        let mut uses = UsesBuf::new();
        let mut binding_map = IndexBuf::<INLINE_BINDINGS>::with_expected(total_bindings);
        for bindings in kernels {
            for (at, binding) in bindings.iter().enumerate() {
                let aliased = bindings[..at].iter().any(|earlier| {
                    earlier.handle == binding.handle
                        && (earlier.access == Access::Write || binding.access == Access::Write)
                });
                if aliased {
                    return Err(conflict(format!(
                        "buffer #{} is bound twice and written: an alias",
                        binding.handle.index
                    )));
                }
                let existing = uses
                    .as_mut_slice()
                    .iter_mut()
                    .enumerate()
                    .find(|(_, (first, _))| first.handle == binding.handle);
                let bound_idx = match existing {
                    Some((idx, (_, written))) => {
                        *written |= binding.access == Access::Write;
                        idx
                    }
                    None => {
                        let idx = uses.len();
                        uses.push((*binding, binding.access == Access::Write));
                        idx
                    }
                };
                binding_map.push(bound_idx);
            }
        }
        let mut table = self.shared.table();
        for &(first, written) in uses.as_slice() {
            let resident = table.resident(self.shared.id, first.handle)?;
            let name = || format!("buffer #{} ({})", first.handle.index, resident.element);
            if resident.retiring {
                return Err(conflict(format!("{} is retiring", name())));
            }
            if written && (resident.writer.is_some() || resident.readers() > 0) {
                return Err(conflict(format!(
                    "{} is {:?}: a command writes it only unread and unwritten",
                    name(),
                    resident.state()
                )));
            }
            if !written && resident.writer.is_some() {
                return Err(conflict(format!("{} is being written", name())));
            }
            if !written && resident.computing == u32::MAX {
                return Err(conflict(format!(
                    "{} reached maximum concurrent readers",
                    name()
                )));
            }
            if first.access == Access::Read && resident.contents == Contents::Undefined {
                return Err(conflict(format!(
                    "{} is undefined: a command failed while writing it",
                    name()
                )));
            }
        }
        let mut bound = BoundList::with_exact_capacity(uses.len());
        for &(first, written) in uses.as_slice() {
            let resident = table.resident(self.shared.id, first.handle)?;
            if written {
                resident.writer = Some(Writer::Command);
            } else {
                resident.computing += 1;
            }
            bound.push(Bound {
                handle: first.handle,
                written,
                memory: Arc::clone(&resident.memory),
            });
        }
        table.running += 1;
        Ok((bound, binding_map))
    }

    /// Release a command's buffers once its outcome is known, returning the
    /// epochs of the buffers it wrote.
    fn release(&self, bound: &BoundList, outcome: ReleaseOutcome) -> Vec<ResourceEpoch> {
        let mut written_count = 0_usize;
        bound.for_each(|buffer| {
            written_count += usize::from(buffer.written);
        });
        let mut table = self.shared.table();
        let mut written = Vec::with_capacity(written_count);
        bound.for_each(|buffer| {
            if let Ok(resident) = table.resident(self.shared.id, buffer.handle) {
                if buffer.written {
                    resident.writer = None;
                    match outcome {
                        ReleaseOutcome::Completed => {
                            resident.contents = Contents::Defined;
                            resident.epoch = resident.epoch.saturating_add(1);
                        }
                        ReleaseOutcome::FailedCommandBuffer => {
                            resident.contents = Contents::Undefined;
                            resident.epoch = resident.epoch.saturating_add(1);
                        }
                        ReleaseOutcome::Unchanged => {}
                    }
                    written.push(ResourceEpoch::new(resident.epoch));
                } else {
                    resident.computing = resident.computing.saturating_sub(1);
                }
            }
            table.settle(buffer.handle);
        });
        table.running = table.running.saturating_sub(1);
        written
    }

    /// Retire `buffer`: refuse new use now, and free it once nothing uses
    /// it. Returns whether it was freed now. Retiring a retiring buffer
    /// again changes nothing.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a stale or foreign handle.
    pub fn retire<T: Element>(&self, buffer: Buffer<T>) -> Result<bool, CoreError> {
        let mut table = self.shared.table();
        let resident = table.resident(self.shared.id, buffer.handle)?;
        resident.retiring = true;
        table.settle(buffer.handle);
        Ok(table.resident(self.shared.id, buffer.handle).is_err())
    }

    /// `buffer`'s state.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a stale or foreign handle.
    pub fn state<T: Element>(&self, buffer: Buffer<T>) -> Result<ResourceState, CoreError> {
        let mut table = self.shared.table();
        Ok(table.resident(self.shared.id, buffer.handle)?.state())
    }

    /// The epoch of `buffer`'s contents: 0 when allocated zeroed, 1 when
    /// uploaded, and one more for each completed write.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a stale or foreign handle.
    pub fn epoch<T: Element>(&self, buffer: Buffer<T>) -> Result<ResourceEpoch, CoreError> {
        let mut table = self.shared.table();
        Ok(ResourceEpoch::new(
            table.resident(self.shared.id, buffer.handle)?.epoch,
        ))
    }

    /// How many elements `buffer` holds.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a stale or foreign handle.
    pub fn elements<T: Element>(&self, buffer: Buffer<T>) -> Result<usize, CoreError> {
        let mut table = self.shared.table();
        Ok(table.resident(self.shared.id, buffer.handle)?.len)
    }

    /// Settle a command's bindings as if the gateway had returned
    /// `outcome`, for the failure path no device fault on the test host can
    /// reach (see the crate's contract).
    #[cfg(test)]
    fn bind_and_release(
        &self,
        bindings: &[Binding],
        outcome: &Result<(), MetalError>,
    ) -> Result<(), CoreError> {
        let (bound, _) = self.bind_iter(1, bindings.len(), std::iter::once(bindings))?;
        self.release(
            &bound,
            ReleaseOutcome::from_result(outcome.as_ref().copied()),
        );
        Ok(())
    }
}

/// A buffer its holder retires when it drops it: a backend's resident
/// buffers and a call's temporaries, freed as soon as nothing else uses
/// them.
pub struct Owned<T: Element> {
    owner: DeviceOwner,
    buffer: Buffer<T>,
}

impl<T: Element> fmt::Debug for Owned<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Owned")
            .field("buffer", &self.buffer)
            .finish_non_exhaustive()
    }
}

impl<T: Element> Owned<T> {
    /// `buffer` of `owner`, retired when this is dropped.
    #[must_use]
    pub const fn new(owner: DeviceOwner, buffer: Buffer<T>) -> Self {
        Self { owner, buffer }
    }

    /// The buffer.
    #[must_use]
    pub const fn buffer(&self) -> Buffer<T> {
        self.buffer
    }
}

impl<T: Element> Drop for Owned<T> {
    fn drop(&mut self) {
        // A stale handle has nothing left to retire.
        let _ = self.owner.retire(self.buffer);
    }
}

impl DeviceOwner {
    /// [`DeviceOwner::zeroed`], retired when dropped.
    ///
    /// # Errors
    /// As [`DeviceOwner::zeroed`].
    pub fn zeroed_owned<T: Element>(&self, len: usize) -> Result<Owned<T>, CoreError> {
        Ok(Owned::new(self.clone(), self.zeroed(len)?))
    }

    /// [`DeviceOwner::upload`], retired when dropped.
    ///
    /// # Errors
    /// As [`DeviceOwner::upload`].
    pub fn upload_owned<T: Element>(&self, data: &[T]) -> Result<Owned<T>, CoreError> {
        Ok(Owned::new(self.clone(), self.upload(data)?))
    }

    /// Overwrite `data.len()` elements of `buffer` from element `offset` under
    /// a transient host write lease without cloning the owner's `Arc`.
    ///
    /// # Errors
    /// As [`DeviceOwner::write`] and [`WriteLease::write`].
    pub fn write_slice<T: Element>(
        &self,
        buffer: Buffer<T>,
        offset: usize,
        data: &[T],
    ) -> Result<(), CoreError> {
        let memory = {
            let mut table = self.shared.table();
            let resident = table.resident(self.shared.id, buffer.handle)?;
            if resident.retiring {
                return Err(conflict(format!("{buffer:?} is retiring")));
            }
            if resident.writer.is_some() || resident.readers() > 0 {
                return Err(conflict(format!(
                    "{buffer:?} is {:?}: a writer needs it unread and unwritten",
                    resident.state()
                )));
            }
            resident.writer = Some(Writer::Host);
            let memory = Arc::clone(&resident.memory);
            table.write_leases += 1;
            memory
        };
        let mut scoped = ScopedWrite {
            shared: &self.shared,
            handle: buffer.handle,
            committed: false,
        };
        let mut guard = memory.write().unwrap_or_else(PoisonError::into_inner);
        T::write(&mut guard, offset, data).map_err(metal)?;
        scoped.committed = true;
        Ok(())
    }

    fn acquire_disjoint_write_leases<'a>(
        &self,
        writes: &[HostWrite<'a>],
    ) -> Result<(ScopedMultiWrite<'_>, Vec<AcquiredHostWrite<'a>>), CoreError> {
        let mut handles = Vec::with_capacity(writes.len());
        let mut memories = Vec::with_capacity(writes.len());
        {
            let mut table = self.shared.table();
            // Validate every handle all-or-none before mutating any lease state.
            for (idx, w) in writes.iter().enumerate() {
                let h = w.handle();
                if writes[..idx].iter().any(|prev| prev.handle() == h) {
                    return Err(conflict(format!(
                        "duplicate buffer handle #{} in disjoint write batch",
                        h.index
                    )));
                }
                let resident = table.resident(self.shared.id, h)?;
                if resident.retiring {
                    return Err(conflict(format!("buffer #{} is retiring", h.index)));
                }
                if resident.writer.is_some() || resident.readers() > 0 {
                    return Err(conflict(format!(
                        "buffer #{} is {:?}: a writer needs it unread and unwritten",
                        h.index,
                        resident.state()
                    )));
                }
                if w.len() > resident.len {
                    return Err(conflict(format!(
                        "write of {} elements exceeds buffer #{} length {}",
                        w.len(),
                        h.index,
                        resident.len
                    )));
                }
            }
            for w in writes {
                let h = w.handle();
                let resident = table.resident(self.shared.id, h)?;
                resident.writer = Some(Writer::Host);
                handles.push(h);
                memories.push(Arc::clone(&resident.memory));
            }
            table.write_leases += writes.len();
        }
        let scoped = ScopedMultiWrite {
            shared: &self.shared,
            handles,
            committed: false,
        };
        let tasks = memories.into_iter().zip(writes.iter().copied()).collect();
        Ok((scoped, tasks))
    }

    /// Overwrite multiple disjoint buffers from element `0` under ONE table
    /// lock acquisition and ONE table lock release, running the copies across
    /// the caller's stable `workers` cached thread pool with zero mutex
    /// contention and zero extra worker pools.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if any handle is duplicated, stale,
    /// retiring, leased, computing, or out of range for its buffer, or if the
    /// worker pool fails. Validates all handles and lengths atomically before
    /// modifying any lease or buffer memory.
    pub fn write_disjoint_batch(
        &self,
        writes: &[HostWrite<'_>],
        workers: usize,
    ) -> Result<(), CoreError> {
        if writes.is_empty() {
            return Ok(());
        }
        let (mut scoped, mut tasks) = self.acquire_disjoint_write_leases(writes)?;
        pool::try_parallel_tasks(
            workers.max(1),
            "metal parallel host writes",
            &mut tasks,
            |_, (memory, write)| {
                let mut guard = memory.write().unwrap_or_else(PoisonError::into_inner);
                match *write {
                    HostWrite::F32 { data, .. } => f32::write(&mut guard, 0, data).map_err(metal),
                    HostWrite::U32 { data, .. } => u32::write(&mut guard, 0, data).map_err(metal),
                }
            },
        )?;
        scoped.committed = true;
        Ok(())
    }

    /// Overwrite multiple disjoint buffers from element `0` across up to
    /// `max_copy_workers` background threads while executing `on_cpu(cpu_workers)`
    /// concurrently inside the caller's single `workers` thread budget (zero
    /// nested pools, one table lock acquire/release).
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if any handle is duplicated, stale,
    /// retiring, leased, computing, or out of range for its buffer, or if the
    /// overlap worker scope fails or panics. Validates all handles and lengths
    /// atomically before modifying any lease or buffer memory.
    pub fn write_disjoint_batch_overlapping<FB, RB>(
        &self,
        writes: &[HostWrite<'_>],
        workers: usize,
        max_copy_workers: usize,
        on_cpu: FB,
    ) -> Result<(Result<(), CoreError>, RB), CoreError>
    where
        FB: FnOnce(usize) -> RB,
    {
        if writes.is_empty() {
            let mut empty: [AcquiredHostWrite<'_>; 0] = [];
            return pool::overlap_tasks_and_cpu(
                workers.max(1),
                "metal parallel host writes overlapped with cpu",
                &mut empty,
                1,
                |_, _| Ok(()),
                on_cpu,
            );
        }
        let (mut scoped, mut tasks) = self.acquire_disjoint_write_leases(writes)?;
        let (write_res, cpu_res) = pool::overlap_tasks_and_cpu(
            workers.max(1),
            "metal parallel host writes overlapped with cpu",
            &mut tasks,
            max_copy_workers,
            |_, (memory, write)| {
                let mut guard = memory.write().unwrap_or_else(PoisonError::into_inner);
                match *write {
                    HostWrite::F32 { data, .. } => f32::write(&mut guard, 0, data).map_err(metal),
                    HostWrite::U32 { data, .. } => u32::write(&mut guard, 0, data).map_err(metal),
                }
            },
            on_cpu,
        )?;
        if write_res.is_ok() {
            scoped.committed = true;
        }
        Ok((write_res, cpu_res))
    }

    /// Gather contiguous `row_width`-element rows from `src` at each row index
    /// yielded by `rows` and write them sequentially into `buffer` starting at
    /// element `0`, under a single transient host write lease and single buffer
    /// lock (avoiding an intermediate host staging copy).
    ///
    /// # Errors
    /// As [`DeviceOwner::write_slice`], plus [`CoreError::Overflow`] or
    /// [`CoreError::LayoutMismatch`] if any requested row lies outside `src`.
    pub fn write_gathered_rows<T: Element>(
        &self,
        buffer: Buffer<T>,
        src: &[T],
        row_width: usize,
        rows: impl Iterator<Item = usize>,
    ) -> Result<(), CoreError> {
        let memory = {
            let mut table = self.shared.table();
            let resident = table.resident(self.shared.id, buffer.handle)?;
            if resident.retiring {
                return Err(conflict(format!("{buffer:?} is retiring")));
            }
            if resident.writer.is_some() || resident.readers() > 0 {
                return Err(conflict(format!(
                    "{buffer:?} is {:?}: a writer needs it unread and unwritten",
                    resident.state()
                )));
            }
            resident.writer = Some(Writer::Host);
            let memory = Arc::clone(&resident.memory);
            table.write_leases += 1;
            memory
        };
        let mut scoped = ScopedWrite {
            shared: &self.shared,
            handle: buffer.handle,
            committed: false,
        };
        let mut guard = memory.write().unwrap_or_else(PoisonError::into_inner);
        // Batch rows in an L1D-resident stack buffer (`16 KiB` for `f32`/`u32`)
        // to amortize `objc_msgSend` (`-[MTLBuffer contents]`) calls across ~39
        // controller input rows per flush with zero heap allocation.
        const STAGE_ELEMS: usize = 4_096;
        if row_width > 0 && row_width <= STAGE_ELEMS {
            let mut stage = [T::default(); STAGE_ELEMS];
            let mut staged_elems = 0_usize;
            let mut batch_dst_offset = 0_usize;
            for (dst_row, src_row) in rows.enumerate() {
                let src_start = src_row.checked_mul(row_width).ok_or(CoreError::Overflow {
                    quantity: "metal gathered input offset",
                })?;
                let src_end = src_start
                    .checked_add(row_width)
                    .ok_or(CoreError::Overflow {
                        quantity: "metal gathered input end",
                    })?;
                let slice =
                    src.get(src_start..src_end)
                        .ok_or_else(|| CoreError::LayoutMismatch {
                            buffer: "metal gathered input source",
                            detail: format!(
                                "row {src_row} (width {row_width}) out of bounds for {} elements",
                                src.len()
                            ),
                        })?;
                let _ = dst_row.checked_mul(row_width).ok_or(CoreError::Overflow {
                    quantity: "metal gathered buffer offset",
                })?;
                stage[staged_elems..staged_elems + row_width].copy_from_slice(slice);
                staged_elems += row_width;
                if staged_elems + row_width > STAGE_ELEMS {
                    T::write(&mut guard, batch_dst_offset, &stage[..staged_elems])
                        .map_err(metal)?;
                    batch_dst_offset =
                        batch_dst_offset
                            .checked_add(staged_elems)
                            .ok_or(CoreError::Overflow {
                                quantity: "metal gathered buffer offset",
                            })?;
                    staged_elems = 0;
                }
            }
            if staged_elems > 0 {
                T::write(&mut guard, batch_dst_offset, &stage[..staged_elems]).map_err(metal)?;
            }
        } else {
            for (dst_row, src_row) in rows.enumerate() {
                let src_start = src_row.checked_mul(row_width).ok_or(CoreError::Overflow {
                    quantity: "metal gathered input offset",
                })?;
                let src_end = src_start
                    .checked_add(row_width)
                    .ok_or(CoreError::Overflow {
                        quantity: "metal gathered input end",
                    })?;
                let slice =
                    src.get(src_start..src_end)
                        .ok_or_else(|| CoreError::LayoutMismatch {
                            buffer: "metal gathered input source",
                            detail: format!(
                                "row {src_row} (width {row_width}) out of bounds for {} elements",
                                src.len()
                            ),
                        })?;
                let dst_offset = dst_row.checked_mul(row_width).ok_or(CoreError::Overflow {
                    quantity: "metal gathered buffer offset",
                })?;
                T::write(&mut guard, dst_offset, slice).map_err(metal)?;
            }
        }
        scoped.committed = true;
        Ok(())
    }

    /// The first `out.len()` elements of `buffer`, read under a readback
    /// lease without cloning the owner's `Arc`.
    ///
    /// # Errors
    /// As [`DeviceOwner::read`] and [`ReadLease::read`].
    pub fn read_back<T: Element>(&self, buffer: Buffer<T>, out: &mut [T]) -> Result<(), CoreError> {
        let purpose = Purpose::Readback;
        let memory = {
            let limit = self.shared.limits.leases_per_purpose;
            let mut table = self.shared.table();
            let held = table.leases[purpose.index()];
            let resident = table.resident(self.shared.id, buffer.handle)?;
            if resident.retiring {
                return Err(conflict(format!("{buffer:?} is retiring")));
            }
            if resident.writer.is_some() {
                return Err(conflict(format!("{buffer:?} is being written")));
            }
            if resident.contents == Contents::Undefined {
                return Err(conflict(format!(
                    "{buffer:?} is undefined: a command failed while writing it"
                )));
            }
            if held >= limit {
                return Err(CoreError::BudgetExhausted {
                    budget: "metal read leases",
                    required: u64::from(held) + 1,
                    available: u64::from(limit),
                });
            }
            resident.leases[purpose.index()] += 1;
            let memory = Arc::clone(&resident.memory);
            table.leases[purpose.index()] += 1;
            memory
        };
        let _guard = ScopedRead {
            shared: &self.shared,
            handle: buffer.handle,
            purpose,
        };
        let guard = memory.read().unwrap_or_else(PoisonError::into_inner);
        T::read(&guard, out).map_err(metal)
    }
}

type AcquiredHostWrite<'a> = (Arc<RwLock<SharedBuffer>>, HostWrite<'a>);

/// One disjoint host->device buffer write in [`DeviceOwner::write_disjoint_batch`].
#[derive(Clone, Copy)]
pub enum HostWrite<'a> {
    /// Overwrite `buffer` from element `0` with `data`.
    F32 {
        /// Destination `f32` device buffer.
        buffer: Buffer<f32>,
        /// Host source slice.
        data: &'a [f32],
    },
    /// Overwrite `buffer` from element `0` with `data`.
    U32 {
        /// Destination `u32` device buffer.
        buffer: Buffer<u32>,
        /// Host source slice.
        data: &'a [u32],
    },
}

impl HostWrite<'_> {
    #[inline]
    const fn handle(&self) -> Handle {
        match self {
            Self::F32 { buffer, .. } => buffer.handle,
            Self::U32 { buffer, .. } => buffer.handle,
        }
    }

    #[inline]
    const fn len(&self) -> usize {
        match self {
            Self::F32 { data, .. } => data.len(),
            Self::U32 { data, .. } => data.len(),
        }
    }
}

/// Stack-borrowed RAII guard releasing a transient host write lease on return
/// or unwind while preserving the Level-1 (`table`) / Level-2 (`memory`) lock
/// hierarchy. Marks the buffer defined and bumps its epoch only if the write
/// succeeded (`committed == true`), so a rejected out-of-bounds `write_slice`
/// never marks an undefined buffer defined or advances its epoch.
struct ScopedWrite<'a> {
    shared: &'a Shared,
    handle: Handle,
    committed: bool,
}

impl Drop for ScopedWrite<'_> {
    fn drop(&mut self) {
        let mut table = self.shared.table();
        if let Ok(resident) = table.resident(self.shared.id, self.handle) {
            resident.writer = None;
            if self.committed {
                resident.contents = Contents::Defined;
                resident.epoch = resident.epoch.saturating_add(1);
            }
        }
        table.write_leases = table.write_leases.saturating_sub(1);
        table.settle(self.handle);
    }
}

/// Stack-borrowed RAII guard releasing all transient write leases from
/// [`DeviceOwner::write_disjoint_batch`] under one table lock.
struct ScopedMultiWrite<'a> {
    shared: &'a Shared,
    handles: Vec<Handle>,
    committed: bool,
}

impl Drop for ScopedMultiWrite<'_> {
    fn drop(&mut self) {
        let mut table = self.shared.table();
        for &handle in &self.handles {
            if let Ok(resident) = table.resident(self.shared.id, handle) {
                resident.writer = None;
                if self.committed {
                    resident.contents = Contents::Defined;
                    resident.epoch = resident.epoch.saturating_add(1);
                }
            }
            table.write_leases = table.write_leases.saturating_sub(1);
            table.settle(handle);
        }
    }
}

/// Stack-borrowed RAII guard releasing a transient readback lease on return or
/// unwind while preserving the Level-1 (`table`) / Level-2 (`memory`) lock
/// hierarchy.
struct ScopedRead<'a> {
    shared: &'a Shared,
    handle: Handle,
    purpose: Purpose,
}

impl Drop for ScopedRead<'_> {
    fn drop(&mut self) {
        let index = self.purpose.index();
        let mut table = self.shared.table();
        if let Ok(resident) = table.resident(self.shared.id, self.handle) {
            resident.leases[index] = resident.leases[index].saturating_sub(1);
        }
        table.leases[index] = table.leases[index].saturating_sub(1);
        table.settle(self.handle);
    }
}

/// The host's exclusive write access to one buffer (see
/// [`DeviceOwner::write`]). Released when dropped.
pub struct WriteLease<T: Element> {
    shared: Arc<Shared>,
    handle: Handle,
    memory: Arc<RwLock<SharedBuffer>>,
    len: usize,
    element: PhantomData<fn() -> T>,
}

impl<T: Element> fmt::Debug for WriteLease<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WriteLease")
            .field("element", &T::NAME)
            .field("buffer", &self.handle.index)
            .field("len", &self.len)
            .finish()
    }
}

impl<T: Element> WriteLease<T> {
    /// Overwrite `data.len()` elements from element `offset`.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for a range outside the buffer; nothing
    /// is written.
    pub fn write(&mut self, offset: usize, data: &[T]) -> Result<(), CoreError> {
        let mut memory = self.memory.write().unwrap_or_else(PoisonError::into_inner);
        T::write(&mut memory, offset, data).map_err(metal)
    }

    /// Overwrite multiple `(offset, data)` ranges under a single buffer lock,
    /// amortizing `RwLock::write` churn across bulk parameter-shard uploads.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] if any range lies outside the buffer.
    pub fn write_many(&mut self, writes: &[(usize, &[T])]) -> Result<(), CoreError> {
        let mut memory = self.memory.write().unwrap_or_else(PoisonError::into_inner);
        for &(offset, data) in writes {
            T::write(&mut memory, offset, data).map_err(metal)?;
        }
        Ok(())
    }

    /// How many elements the buffer holds.
    #[must_use]
    pub const fn elements(&self) -> usize {
        self.len
    }
}

impl<T: Element> Drop for WriteLease<T> {
    fn drop(&mut self) {
        let mut table = self.shared.table();
        if let Ok(resident) = table.resident(self.shared.id, self.handle) {
            resident.writer = None;
            resident.contents = Contents::Defined;
            resident.epoch = resident.epoch.saturating_add(1);
        }
        table.write_leases = table.write_leases.saturating_sub(1);
        table.settle(self.handle);
    }
}

/// Immutable read access to one buffer (see [`DeviceOwner::read`]).
/// Released when dropped.
pub struct ReadLease<T: Element> {
    shared: Arc<Shared>,
    handle: Handle,
    memory: Arc<RwLock<SharedBuffer>>,
    purpose: Purpose,
    epoch: ResourceEpoch,
    len: usize,
    element: PhantomData<fn() -> T>,
}

impl<T: Element> fmt::Debug for ReadLease<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ReadLease")
            .field("element", &T::NAME)
            .field("buffer", &self.handle.index)
            .field("purpose", &self.purpose)
            .field("epoch", &self.epoch)
            .finish()
    }
}

impl<T: Element> ReadLease<T> {
    /// Copy the first `out.len()` elements out.
    ///
    /// # Errors
    /// [`CoreError::StateConflict`] for more elements than the buffer holds.
    pub fn read(&self, out: &mut [T]) -> Result<(), CoreError> {
        let memory = self.memory.read().unwrap_or_else(PoisonError::into_inner);
        T::read(&memory, out).map_err(metal)
    }

    /// The epoch of the contents this lease reads; it cannot change while
    /// the lease is held.
    #[must_use]
    pub const fn epoch(&self) -> ResourceEpoch {
        self.epoch
    }

    /// Why it is held.
    #[must_use]
    pub const fn purpose(&self) -> Purpose {
        self.purpose
    }

    /// How many elements the buffer holds.
    #[must_use]
    pub const fn elements(&self) -> usize {
        self.len
    }
}

impl<T: Element> Drop for ReadLease<T> {
    fn drop(&mut self) {
        let index = self.purpose.index();
        let mut table = self.shared.table();
        if let Ok(resident) = table.resident(self.shared.id, self.handle) {
            resident.leases[index] = resident.leases[index].saturating_sub(1);
        }
        table.leases[index] = table.leases[index].saturating_sub(1);
        table.settle(self.handle);
    }
}

#[cfg(test)]
mod tests {
    use super::{DeviceOwner, Limits, ResourceState};
    use ft_kernel_metal::{CommandBufferState, Error as MetalError};

    /// No device fault on the test host fails a command after it was
    /// committed (GPU validation does not fail an out-of-bounds store), so
    /// this settles bindings with the gateway's own post-commit error: the
    /// written buffer becomes undefined and refuses reads until rewritten,
    /// while the read buffer keeps its contents and epoch.
    #[test]
    fn a_command_that_failed_after_commit_leaves_its_outputs_undefined() {
        let Ok(owner) = DeviceOwner::open(Limits::UNBOUNDED) else {
            return;
        };
        let (Ok(input), Ok(output)) = (owner.upload(&[1.0_f32; 4]), owner.upload(&[2.0_f32; 4]))
        else {
            panic!("allocates");
        };
        let failed = Err(MetalError::CommandBuffer(CommandBufferState::Error));
        assert!(
            owner
                .bind_and_release(&[input.reads(), output.writes()], &failed)
                .is_ok()
        );
        assert_eq!(owner.state(output).ok(), Some(ResourceState::Available));
        assert_eq!(owner.epoch(output).map(|epoch| epoch.get()).ok(), Some(2));
        assert!(owner.read(output, super::Purpose::Readback).is_err());
        assert!(
            owner
                .bind_and_release(&[output.reads(), input.writes()], &Ok(()))
                .is_err(),
            "an undefined buffer is not read by a command either"
        );
        assert_eq!(owner.state(input).ok(), Some(ResourceState::Committed));
        assert_eq!(owner.epoch(input).map(|epoch| epoch.get()).ok(), Some(1));
        // Rewritten by the host, it is defined again.
        drop(owner.write(output));
        assert_eq!(owner.state(output).ok(), Some(ResourceState::Committed));
        assert!(owner.read(output, super::Purpose::Readback).is_ok());
        // A refusal before encoding changes nothing.
        let refused = Err(MetalError::Kernel("refused".to_owned()));
        assert!(
            owner
                .bind_and_release(&[input.reads(), output.writes()], &refused)
                .is_ok()
        );
        assert_eq!(owner.epoch(output).map(|epoch| epoch.get()).ok(), Some(3));
        assert_eq!(owner.state(output).ok(), Some(ResourceState::Committed));
        assert_eq!(owner.usage().running, 0);
    }

    #[test]
    fn bind_iter_handles_inline_and_heap_spill_buffers_identically() {
        let Ok(owner) = DeviceOwner::open(Limits::UNBOUNDED) else {
            return;
        };
        let count = super::INLINE_BOUND + 8;
        let buffers: Vec<_> = (0..count)
            .map(|i| owner.upload(&[i as f32; 4]).expect("uploads"))
            .collect();
        let mut bindings = Vec::with_capacity(count + 2);
        // Bind first 32+8 buffers: last two written, earlier read, plus a duplicate read.
        for &buf in &buffers[..count - 2] {
            bindings.push(buf.reads());
        }
        bindings.push(buffers[0].reads());
        bindings.push(buffers[count - 2].writes());
        bindings.push(buffers[count - 1].writes());

        let (bound, map) = owner
            .bind_iter(1, bindings.len(), std::iter::once(bindings.as_slice()))
            .expect("heap-spill bind succeeds");
        assert_eq!(bound.len(), count);
        assert_eq!(map.as_slice().len(), bindings.len());
        assert_eq!(
            map.as_slice()[count - 2],
            0,
            "duplicate read maps to slot 0"
        );
        assert_eq!(owner.usage().running, 1);

        let written = owner.release(&bound, super::ReleaseOutcome::Completed);
        assert_eq!(written.len(), 2);
        assert_eq!(owner.usage().running, 0);
        assert_eq!(
            owner.epoch(buffers[count - 2]).ok().map(|e| e.get()),
            Some(2)
        );
        assert_eq!(
            owner.epoch(buffers[count - 1]).ok().map(|e| e.get()),
            Some(2)
        );
        assert_eq!(owner.epoch(buffers[0]).ok().map(|e| e.get()), Some(1));
    }

    #[test]
    fn failed_write_slice_leaves_undefined_buffer_undefined_and_epoch_unchanged() {
        let Ok(owner) = DeviceOwner::open(Limits::UNBOUNDED) else {
            return;
        };
        let output = owner.upload(&[2.0_f32; 4]).expect("uploads");
        let failed = Err(MetalError::CommandBuffer(CommandBufferState::Error));
        owner
            .bind_and_release(&[output.writes()], &failed)
            .expect("settles failed command");
        assert_eq!(owner.state(output).ok(), Some(ResourceState::Available));
        assert_eq!(owner.epoch(output).ok().map(|e| e.get()), Some(2));

        // Out-of-bounds `write_slice` fails and must NOT mark the undefined
        // buffer defined or bump its epoch.
        assert!(owner.write_slice(output, 2, &[1.0_f32; 4]).is_err());
        assert_eq!(owner.state(output).ok(), Some(ResourceState::Available));
        assert_eq!(owner.epoch(output).ok().map(|e| e.get()), Some(2));
        assert!(owner.read(output, super::Purpose::Readback).is_err());
        assert_eq!(owner.usage().write_leases, 0);

        // A valid `write_slice` commits and restores `Defined` at epoch 3.
        owner
            .write_slice(output, 0, &[9.0_f32; 4])
            .expect("valid write_slice");
        assert_eq!(owner.state(output).ok(), Some(ResourceState::Committed));
        assert_eq!(owner.epoch(output).ok().map(|e| e.get()), Some(3));
        let mut back = [0.0_f32; 4];
        owner.read_back(output, &mut back).expect("reads back");
        assert_eq!(back, [9.0_f32; 4]);
    }

    #[test]
    fn write_gathered_rows_gathers_exact_rows_and_preserves_undefined_state_on_error() {
        let Ok(owner) = DeviceOwner::open(Limits::UNBOUNDED) else {
            return;
        };
        let dst = owner.zeroed::<f32>(9).expect("zeroed");
        let src = [
            10.0_f32, 11.0, 12.0, // row 0
            20.0, 21.0, 22.0, // row 1
            30.0, 31.0, 32.0, // row 2
            40.0, 41.0, 42.0, // row 3
        ];
        owner
            .write_gathered_rows(dst, &src, 3, [3_usize, 0, 2].into_iter())
            .expect("valid gather");
        assert_eq!(owner.state(dst).ok(), Some(ResourceState::Committed));
        assert_eq!(owner.epoch(dst).ok().map(|e| e.get()), Some(1));
        let mut back = [0.0_f32; 9];
        owner.read_back(dst, &mut back).expect("read back");
        assert_eq!(back, [40.0, 41.0, 42.0, 10.0, 11.0, 12.0, 30.0, 31.0, 32.0]);

        // Mark undefined via failed command; out-of-bounds source or destination
        // gather must fail without marking the buffer defined or bumping epoch.
        let failed = Err(MetalError::CommandBuffer(CommandBufferState::Error));
        owner
            .bind_and_release(&[dst.writes()], &failed)
            .expect("settle failed command");
        assert_eq!(owner.state(dst).ok(), Some(ResourceState::Available));
        assert_eq!(owner.epoch(dst).ok().map(|e| e.get()), Some(2));
        assert!(
            owner
                .write_gathered_rows(dst, &src, 3, [0_usize, 99].into_iter())
                .is_err(),
            "out-of-bounds source row refused"
        );
        assert!(
            owner
                .write_gathered_rows(dst, &src, 3, [0_usize, 1, 2, 3].into_iter())
                .is_err(),
            "out-of-bounds destination rows refused"
        );
        assert_eq!(owner.state(dst).ok(), Some(ResourceState::Available));
        assert_eq!(owner.epoch(dst).ok().map(|e| e.get()), Some(2));
        assert_eq!(owner.usage().write_leases, 0);

        // Multi-batch flush path (`row_width = 104`, `100` rows -> 2 full
        // 39-row stack batches + 1 partial 22-row tail flush).
        let width = 104_usize;
        let total_src_rows = 120_usize;
        let big_src: Vec<f32> = (0..total_src_rows * width).map(|v| v as f32).collect();
        let order: Vec<usize> = (0..100_usize)
            .map(|i| (i * 17 + 5) % total_src_rows)
            .collect();
        let big_dst = owner
            .zeroed::<f32>(order.len() * width)
            .expect("zeroed big");
        owner
            .write_gathered_rows(big_dst, &big_src, width, order.iter().copied())
            .expect("multi-batch gather succeeds");
        let mut big_back = vec![0.0_f32; order.len() * width];
        owner
            .read_back(big_dst, &mut big_back)
            .expect("read back big");
        for (dst_r, &src_r) in order.iter().enumerate() {
            assert_eq!(
                &big_back[dst_r * width..(dst_r + 1) * width],
                &big_src[src_r * width..(src_r + 1) * width],
                "mismatch at dst row {dst_r} (src {src_r})"
            );
        }

        // Empty row iterator and wide-row (`> 4096`) fallback path.
        owner
            .write_gathered_rows(big_dst, &big_src, width, std::iter::empty())
            .expect("empty gather succeeds");
        let wide = 4_200_usize;
        let wide_src: Vec<f32> = (0..2 * wide).map(|v| (v as f32) * 0.5).collect();
        let wide_dst = owner.zeroed::<f32>(2 * wide).expect("zeroed wide");
        owner
            .write_gathered_rows(wide_dst, &wide_src, wide, [1_usize, 0].into_iter())
            .expect("wide fallback succeeds");
        let mut wide_back = vec![0.0_f32; 2 * wide];
        owner
            .read_back(wide_dst, &mut wide_back)
            .expect("read back wide");
        assert_eq!(&wide_back[..wide], &wide_src[wide..2 * wide]);
        assert_eq!(&wide_back[wide..2 * wide], &wide_src[..wide]);
    }
}
