//! Low-overhead mainnet traffic shape & CPI tracer for Condor research.
//!
//! Enabled only when the `CONDOR_TRACE_DIR` environment variable is set.
//! When unset, `is_enabled()` is a single `OnceLock` check with zero allocations.
//!
//! Environment variables:
//! - `CONDOR_TRACE_DIR`: Directory where `summary_latest.json` and `samples.jsonl` are written.
//! - `CONDOR_FLUSH_SECS`: Seconds between summary snapshots (default: 60).
//! - `CONDOR_SAMPLE_RATE`: Emit 1 in N raw invocations to `samples.jsonl` (default: 200; 0 disables).
//! - `CONDOR_MAX_SAMPLE_MB`: Cap on `samples.jsonl` size in MiB (default: 2048).

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use {
    ahash::AHasher,
    serde::Serialize,
    solana_pubkey::Pubkey,
    solana_sbpf::{program::SBPFVersion, vm::ExecutionMode},
    solana_transaction_context::{
        IndexOfAccount, instruction::InstructionContext, transaction::TransactionContext,
    },
    std::{
        cell::RefCell,
        collections::{HashMap, HashSet},
        fs::{self, File, OpenOptions},
        hash::{Hash, Hasher},
        io::{BufWriter, Write},
        path::PathBuf,
        sync::{
            OnceLock,
            atomic::{AtomicU64, Ordering},
            mpsc::{self, SyncSender, TrySendError},
        },
        thread,
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    },
};

const NON_DUP: u8 = u8::MAX;
const FLAG_SIGNER: u8 = 1 << 0;
const FLAG_WRITABLE: u8 = 1 << 1;
const FLAG_EXECUTABLE: u8 = 1 << 2;

const LOCAL_FLUSH_THRESHOLD: u64 = 4096;
const CHANNEL_CAPACITY: usize = 512;
const MAX_TRACKED_PROGRAMS: usize = 16_384;
const MAX_SHAPES_PER_PROGRAM: usize = 256;
const MAX_UNIQUE_HASHES_PER_PROGRAM: usize = 65_536;
const MAX_CPI_EDGES: usize = 65_536;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AccountShapeEntry {
    pub dup_index: u8,
    pub flags: u8,
    pub data_len: u32,
    pub owner: Pubkey,
    pub data_prefix: [u8; 8],
}

pub struct PreExecCapture {
    pub program_id: Pubkey,
    pub caller_program_id: Option<Pubkey>,
    pub stack_height: u8,
    pub sbpf_version: u8,
    pub ix_data_len: u32,
    pub ix_data_prefix: [u8; 16],
    pub accounts: Vec<AccountShapeEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ShapeKey {
    program_id: Pubkey,
    disc8: [u8; 8],
    disc_len: u8,
    shape_hash_strict: u64,
}

#[derive(Clone, Debug, Default)]
struct ShapeCounters {
    calls: u64,
    ok_calls: u64,
    cu: u64,
    exec_ns: u64,
    total_exec_ns: u64,
    serialize_ns: u64,
    deserialize_ns: u64,
    resized_calls: u64,
    owner_changed_calls: u64,
    exemplar: Option<ShapeExemplar>,
}

#[derive(Clone, Debug)]
struct ShapeExemplar {
    ix_data_len: u32,
    ix_data_prefix: [u8; 16],
    accounts: Vec<AccountShapeEntry>,
}

#[derive(Clone, Debug, Default)]
struct ProgramDelta {
    sbpf_version: u8,
    calls: u64,
    ok_calls: u64,
    err_calls: u64,
    top_level_calls: u64,
    cpi_calls: u64,
    jit_calls: u64,
    interp_calls: u64,
    cu: u64,
    exec_ns: u64,
    total_exec_ns: u64,
    serialize_ns: u64,
    deserialize_ns: u64,
    resized_calls: u64,
    owner_changed_calls: u64,
    strict_hashes: Vec<u64>,
    layout_hashes: Vec<u64>,
    disc_hashes: Vec<u64>,
    ix_lens: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
struct CpiDelta {
    calls: u64,
    cu: u64,
    exec_ns: u64,
}

struct AggBatch {
    programs: HashMap<Pubkey, ProgramDelta>,
    shapes: HashMap<ShapeKey, ShapeCounters>,
    cpi_edges: HashMap<(Pubkey, Pubkey), CpiDelta>,
}

#[derive(Serialize)]
struct SampleAccountJson {
    dup: u8,
    signer: bool,
    writable: bool,
    executable: bool,
    data_len: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    owner: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    data_prefix_hex: Option<String>,
}

#[derive(Serialize)]
struct SampleRecord {
    ts_ms: u64,
    program_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    caller_program_id: Option<String>,
    stack_height: u8,
    sbpf_version: u8,
    ix_data_len: u32,
    ix_prefix_hex: String,
    num_accounts: usize,
    shape_hash_strict: String,
    shape_hash_layout: String,
    shape_hash_with_disc: String,
    accounts: Vec<SampleAccountJson>,
    cu: u64,
    exec_ns: u64,
    total_exec_ns: u64,
    serialize_ns: u64,
    deserialize_ns: u64,
    ok: bool,
    mode: u8,
    any_resized: bool,
    any_owner_changed: bool,
}

enum TracerMsg {
    Batch(AggBatch),
    Sample(SampleRecord),
}

struct TracerState {
    tx: SyncSender<TracerMsg>,
    sample_rate: u64,
    sample_counter: AtomicU64,
    dropped_batches: AtomicU64,
    dropped_samples: AtomicU64,
}

static TRACER: OnceLock<Option<TracerState>> = OnceLock::new();

fn tracer() -> Option<&'static TracerState> {
    TRACER
        .get_or_init(|| {
            let dir_str = std::env::var("CONDOR_TRACE_DIR").ok()?;
            if dir_str.trim().is_empty() {
                return None;
            }
            let dir = PathBuf::from(dir_str);
            if let Err(err) = fs::create_dir_all(&dir) {
                log::warn!("condor_tracer: failed to create {}: {err}", dir.display());
                return None;
            }
            let flush_secs: u64 = std::env::var("CONDOR_FLUSH_SECS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(60)
                .max(5);
            let sample_rate: u64 = std::env::var("CONDOR_SAMPLE_RATE")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(200);
            let max_sample_mb: u64 = std::env::var("CONDOR_MAX_SAMPLE_MB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(2048);

            let (tx, rx) = mpsc::sync_channel::<TracerMsg>(CHANNEL_CAPACITY);
            let dir_clone = dir.clone();
            let _ = thread::Builder::new()
                .name("condor-tracer".to_string())
                .spawn(move || {
                    aggregator_loop(rx, dir_clone, Duration::from_secs(flush_secs), max_sample_mb);
                });

            log::info!(
                "condor_tracer enabled: dir={}, flush_secs={}, sample_rate={}, max_sample_mb={}",
                dir.display(),
                flush_secs,
                sample_rate,
                max_sample_mb
            );

            Some(TracerState {
                tx,
                sample_rate,
                sample_counter: AtomicU64::new(0),
                dropped_batches: AtomicU64::new(0),
                dropped_samples: AtomicU64::new(0),
            })
        })
        .as_ref()
}

#[inline(always)]
pub fn is_enabled() -> bool {
    tracer().is_some()
}

#[inline]
fn sbpf_version_to_u8(v: SBPFVersion) -> u8 {
    match v {
        SBPFVersion::V0 => 0,
        SBPFVersion::V1 => 1,
        SBPFVersion::V2 => 2,
        SBPFVersion::V3 => 3,
        SBPFVersion::V4 => 4,
        SBPFVersion::Reserved => 255,
    }
}

pub fn capture_pre_exec(
    transaction_context: &TransactionContext,
    instruction_context: &InstructionContext,
    program_id: Pubkey,
    sbpf_version: SBPFVersion,
) -> Option<PreExecCapture> {
    if !is_enabled() {
        return None;
    }

    let stack_height = instruction_context.get_stack_height();
    let caller_program_id = stack_height.checked_sub(2).and_then(|nesting_level| {
        transaction_context
            .get_instruction_context_at_nesting_level(nesting_level)
            .ok()
            .and_then(|ctx| ctx.get_program_key().ok().copied())
    });

    let ix_data = instruction_context.get_instruction_data();
    let ix_data_len = ix_data.len().min(u32::MAX as usize) as u32;
    let mut ix_data_prefix = [0u8; 16];
    let copy_len = ix_data.len().min(16);
    ix_data_prefix[..copy_len].copy_from_slice(&ix_data[..copy_len]);

    let num_accounts = instruction_context.get_number_of_instruction_accounts();
    let mut accounts = Vec::with_capacity(num_accounts as usize);

    for idx in 0..num_accounts {
        match instruction_context.is_instruction_account_duplicate(idx) {
            Ok(Some(dup_idx)) => {
                accounts.push(AccountShapeEntry {
                    dup_index: dup_idx.min(u8::MAX as IndexOfAccount) as u8,
                    flags: 0,
                    data_len: 0,
                    owner: Pubkey::default(),
                    data_prefix: [0u8; 8],
                });
            }
            Ok(None) => {
                if let Ok(acc) = instruction_context.try_borrow_instruction_account(idx) {
                    let mut flags = 0u8;
                    if acc.is_signer() {
                        flags |= FLAG_SIGNER;
                    }
                    if acc.is_writable() {
                        flags |= FLAG_WRITABLE;
                    }
                    #[expect(deprecated)]
                    if acc.is_executable() {
                        flags |= FLAG_EXECUTABLE;
                    }
                    let data = acc.get_data();
                    let mut data_prefix = [0u8; 8];
                    let dp_len = data.len().min(8);
                    data_prefix[..dp_len].copy_from_slice(&data[..dp_len]);

                    accounts.push(AccountShapeEntry {
                        dup_index: NON_DUP,
                        flags,
                        data_len: data.len().min(u32::MAX as usize) as u32,
                        owner: *acc.get_owner(),
                        data_prefix,
                    });
                }
            }
            Err(_) => {}
        }
    }

    Some(PreExecCapture {
        program_id,
        caller_program_id,
        stack_height: stack_height.min(u8::MAX as usize) as u8,
        sbpf_version: sbpf_version_to_u8(sbpf_version),
        ix_data_len,
        ix_data_prefix,
        accounts,
    })
}

fn compute_shape_hashes(accounts: &[AccountShapeEntry]) -> (u64, u64, u64) {
    let mut h_strict = AHasher::default();
    let mut h_layout = AHasher::default();
    let mut h_disc = AHasher::default();

    accounts.len().hash(&mut h_strict);
    accounts.len().hash(&mut h_layout);
    accounts.len().hash(&mut h_disc);

    for acc in accounts {
        acc.dup_index.hash(&mut h_strict);
        acc.dup_index.hash(&mut h_layout);
        acc.dup_index.hash(&mut h_disc);

        if acc.dup_index == NON_DUP {
            acc.data_len.hash(&mut h_layout);

            acc.flags.hash(&mut h_strict);
            acc.data_len.hash(&mut h_strict);
            acc.owner.hash(&mut h_strict);

            acc.flags.hash(&mut h_disc);
            acc.data_len.hash(&mut h_disc);
            acc.owner.hash(&mut h_disc);
            acc.data_prefix.hash(&mut h_disc);
        }
    }

    (h_strict.finish(), h_layout.finish(), h_disc.finish())
}

struct LocalBuffer {
    events: u64,
    programs: HashMap<Pubkey, ProgramDelta>,
    shapes: HashMap<ShapeKey, ShapeCounters>,
    cpi_edges: HashMap<(Pubkey, Pubkey), CpiDelta>,
}

impl LocalBuffer {
    fn new() -> Self {
        Self {
            events: 0,
            programs: HashMap::new(),
            shapes: HashMap::new(),
            cpi_edges: HashMap::new(),
        }
    }

    fn flush(&mut self, state: &TracerState) {
        if self.events == 0 {
            return;
        }
        let batch = AggBatch {
            programs: std::mem::take(&mut self.programs),
            shapes: std::mem::take(&mut self.shapes),
            cpi_edges: std::mem::take(&mut self.cpi_edges),
        };
        self.events = 0;
        if let Err(TrySendError::Full(_)) = state.tx.try_send(TracerMsg::Batch(batch)) {
            state.dropped_batches.fetch_add(1, Ordering::Relaxed);
        }
    }
}

thread_local! {
    static LOCAL_BUF: RefCell<LocalBuffer> = RefCell::new(LocalBuffer::new());
}

#[allow(clippy::too_many_arguments)]
pub fn record_post_exec(
    pre: PreExecCapture,
    instruction_context: Option<&InstructionContext>,
    cu_consumed: u64,
    exec_ns: u64,
    total_exec_ns: u64,
    serialize_ns: u64,
    deserialize_ns: u64,
    ok: bool,
    execution_mode: ExecutionMode,
) {
    let Some(state) = tracer() else {
        return;
    };

    let mut any_resized = false;
    let mut any_owner_changed = false;
    if let Some(ic) = instruction_context {
        for (i, pre_acc) in pre.accounts.iter().enumerate() {
            if pre_acc.dup_index != NON_DUP {
                continue;
            }
            if let Ok(acc) = ic.try_borrow_instruction_account(i as IndexOfAccount) {
                if acc.get_data().len() != pre_acc.data_len as usize {
                    any_resized = true;
                }
                if *acc.get_owner() != pre_acc.owner {
                    any_owner_changed = true;
                }
            }
        }
    }

    let (shape_hash_strict, shape_hash_layout, shape_hash_with_disc) =
        compute_shape_hashes(&pre.accounts);

    let mut disc8 = [0u8; 8];
    let disc_len = pre.ix_data_len.min(8) as u8;
    disc8[..disc_len as usize].copy_from_slice(&pre.ix_data_prefix[..disc_len as usize]);

    let mode_u8 = match execution_mode {
        ExecutionMode::Jit => 2,
        ExecutionMode::Interpreted => 1,
        ExecutionMode::ParrotInterpreted => 3,
        ExecutionMode::PreferJit => 0,
    };

    if state.sample_rate > 0 {
        let seq = state.sample_counter.fetch_add(1, Ordering::Relaxed);
        if seq % state.sample_rate == 0 {
            let ts_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let sample_accounts = pre
                .accounts
                .iter()
                .map(|a| {
                    if a.dup_index != NON_DUP {
                        SampleAccountJson {
                            dup: a.dup_index,
                            signer: false,
                            writable: false,
                            executable: false,
                            data_len: 0,
                            owner: None,
                            data_prefix_hex: None,
                        }
                    } else {
                        SampleAccountJson {
                            dup: NON_DUP,
                            signer: (a.flags & FLAG_SIGNER) != 0,
                            writable: (a.flags & FLAG_WRITABLE) != 0,
                            executable: (a.flags & FLAG_EXECUTABLE) != 0,
                            data_len: a.data_len,
                            owner: Some(a.owner.to_string()),
                            data_prefix_hex: Some(hex_encode(
                                &a.data_prefix[..(a.data_len.min(8) as usize)],
                            )),
                        }
                    }
                })
                .collect();

            let sample = SampleRecord {
                ts_ms,
                program_id: pre.program_id.to_string(),
                caller_program_id: pre.caller_program_id.map(|p| p.to_string()),
                stack_height: pre.stack_height,
                sbpf_version: pre.sbpf_version,
                ix_data_len: pre.ix_data_len,
                ix_prefix_hex: hex_encode(
                    &pre.ix_data_prefix[..(pre.ix_data_len.min(16) as usize)],
                ),
                num_accounts: pre.accounts.len(),
                shape_hash_strict: format!("{shape_hash_strict:016x}"),
                shape_hash_layout: format!("{shape_hash_layout:016x}"),
                shape_hash_with_disc: format!("{shape_hash_with_disc:016x}"),
                accounts: sample_accounts,
                cu: cu_consumed,
                exec_ns,
                total_exec_ns,
                serialize_ns,
                deserialize_ns,
                ok,
                mode: mode_u8,
                any_resized,
                any_owner_changed,
            };
            if let Err(TrySendError::Full(_)) = state.tx.try_send(TracerMsg::Sample(sample)) {
                state.dropped_samples.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    LOCAL_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.events += 1;

        let p = buf.programs.entry(pre.program_id).or_default();
        p.sbpf_version = pre.sbpf_version;
        p.calls += 1;
        if ok {
            p.ok_calls += 1;
        } else {
            p.err_calls += 1;
        }
        if pre.stack_height <= 1 {
            p.top_level_calls += 1;
        } else {
            p.cpi_calls += 1;
        }
        match execution_mode {
            ExecutionMode::Jit => p.jit_calls += 1,
            ExecutionMode::Interpreted | ExecutionMode::ParrotInterpreted => p.interp_calls += 1,
            ExecutionMode::PreferJit => {}
        }
        p.cu += cu_consumed;
        p.exec_ns += exec_ns;
        p.total_exec_ns += total_exec_ns;
        p.serialize_ns += serialize_ns;
        p.deserialize_ns += deserialize_ns;
        if any_resized {
            p.resized_calls += 1;
        }
        if any_owner_changed {
            p.owner_changed_calls += 1;
        }
        if p.strict_hashes.len() < 128 {
            p.strict_hashes.push(shape_hash_strict);
            p.layout_hashes.push(shape_hash_layout);
            p.disc_hashes.push(shape_hash_with_disc);
            p.ix_lens.push(pre.ix_data_len);
        }

        if let Some(caller) = pre.caller_program_id {
            let edge = buf.cpi_edges.entry((caller, pre.program_id)).or_default();
            edge.calls += 1;
            edge.cu += cu_consumed;
            edge.exec_ns += exec_ns;
        }

        let sk = ShapeKey {
            program_id: pre.program_id,
            disc8,
            disc_len,
            shape_hash_strict,
        };
        if buf.shapes.len() < 4096 || buf.shapes.contains_key(&sk) {
            let sc = buf.shapes.entry(sk).or_default();
            sc.calls += 1;
            if ok {
                sc.ok_calls += 1;
            }
            sc.cu += cu_consumed;
            sc.exec_ns += exec_ns;
            sc.total_exec_ns += total_exec_ns;
            sc.serialize_ns += serialize_ns;
            sc.deserialize_ns += deserialize_ns;
            if any_resized {
                sc.resized_calls += 1;
            }
            if any_owner_changed {
                sc.owner_changed_calls += 1;
            }
            if sc.exemplar.is_none() {
                sc.exemplar = Some(ShapeExemplar {
                    ix_data_len: pre.ix_data_len,
                    ix_data_prefix: pre.ix_data_prefix,
                    accounts: pre.accounts,
                });
            }
        }

        if buf.events >= LOCAL_FLUSH_THRESHOLD {
            buf.flush(state);
        }
    });
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[derive(Default)]
struct ProgramAgg {
    sbpf_version: u8,
    calls: u64,
    ok_calls: u64,
    err_calls: u64,
    top_level_calls: u64,
    cpi_calls: u64,
    jit_calls: u64,
    interp_calls: u64,
    cu: u64,
    exec_ns: u64,
    total_exec_ns: u64,
    serialize_ns: u64,
    deserialize_ns: u64,
    resized_calls: u64,
    owner_changed_calls: u64,
    strict_hashes: HashSet<u64>,
    layout_hashes: HashSet<u64>,
    disc_hashes: HashSet<u64>,
    ix_lens: HashSet<u32>,
    shapes: HashMap<([u8; 8], u8, u64), ShapeCounters>,
}

struct GlobalAgg {
    start: Instant,
    programs: HashMap<Pubkey, ProgramAgg>,
    cpi_edges: HashMap<(Pubkey, Pubkey), CpiDelta>,
}

impl GlobalAgg {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            programs: HashMap::new(),
            cpi_edges: HashMap::new(),
        }
    }

    fn merge(&mut self, batch: AggBatch) {
        for (pid, delta) in batch.programs {
            if self.programs.len() >= MAX_TRACKED_PROGRAMS && !self.programs.contains_key(&pid) {
                continue;
            }
            let p = self.programs.entry(pid).or_default();
            p.sbpf_version = delta.sbpf_version;
            p.calls += delta.calls;
            p.ok_calls += delta.ok_calls;
            p.err_calls += delta.err_calls;
            p.top_level_calls += delta.top_level_calls;
            p.cpi_calls += delta.cpi_calls;
            p.jit_calls += delta.jit_calls;
            p.interp_calls += delta.interp_calls;
            p.cu += delta.cu;
            p.exec_ns += delta.exec_ns;
            p.total_exec_ns += delta.total_exec_ns;
            p.serialize_ns += delta.serialize_ns;
            p.deserialize_ns += delta.deserialize_ns;
            p.resized_calls += delta.resized_calls;
            p.owner_changed_calls += delta.owner_changed_calls;

            for h in delta.strict_hashes {
                if p.strict_hashes.len() < MAX_UNIQUE_HASHES_PER_PROGRAM {
                    p.strict_hashes.insert(h);
                }
            }
            for h in delta.layout_hashes {
                if p.layout_hashes.len() < MAX_UNIQUE_HASHES_PER_PROGRAM {
                    p.layout_hashes.insert(h);
                }
            }
            for h in delta.disc_hashes {
                if p.disc_hashes.len() < MAX_UNIQUE_HASHES_PER_PROGRAM {
                    p.disc_hashes.insert(h);
                }
            }
            for l in delta.ix_lens {
                if p.ix_lens.len() < 4096 {
                    p.ix_lens.insert(l);
                }
            }
        }

        for (sk, delta) in batch.shapes {
            let Some(p) = self.programs.get_mut(&sk.program_id) else {
                continue;
            };
            let key = (sk.disc8, sk.disc_len, sk.shape_hash_strict);
            if p.shapes.len() >= MAX_SHAPES_PER_PROGRAM && !p.shapes.contains_key(&key) {
                continue;
            }
            let sc = p.shapes.entry(key).or_default();
            sc.calls += delta.calls;
            sc.ok_calls += delta.ok_calls;
            sc.cu += delta.cu;
            sc.exec_ns += delta.exec_ns;
            sc.total_exec_ns += delta.total_exec_ns;
            sc.serialize_ns += delta.serialize_ns;
            sc.deserialize_ns += delta.deserialize_ns;
            sc.resized_calls += delta.resized_calls;
            sc.owner_changed_calls += delta.owner_changed_calls;
            if sc.exemplar.is_none() {
                sc.exemplar = delta.exemplar;
            }
        }

        for (edge_key, delta) in batch.cpi_edges {
            if self.cpi_edges.len() >= MAX_CPI_EDGES && !self.cpi_edges.contains_key(&edge_key) {
                continue;
            }
            let e = self.cpi_edges.entry(edge_key).or_default();
            e.calls += delta.calls;
            e.cu += delta.cu;
            e.exec_ns += delta.exec_ns;
        }
    }

    fn write_summary(&self, dir: &PathBuf) {
        let now_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let mut total_calls = 0u64;
        let mut total_cu = 0u64;
        let mut total_exec_ns = 0u64;
        let mut total_serialize_ns = 0u64;
        let mut total_deserialize_ns = 0u64;
        let mut total_resized = 0u64;
        let mut total_owner_changed = 0u64;

        for p in self.programs.values() {
            total_calls += p.calls;
            total_cu += p.cu;
            total_exec_ns += p.exec_ns;
            total_serialize_ns += p.serialize_ns;
            total_deserialize_ns += p.deserialize_ns;
            total_resized += p.resized_calls;
            total_owner_changed += p.owner_changed_calls;
        }

        if total_calls == 0 {
            return;
        }

        let mut progs: Vec<(&Pubkey, &ProgramAgg)> = self.programs.iter().collect();
        progs.sort_by(|a, b| b.1.exec_ns.cmp(&a.1.exec_ns));
        progs.truncate(200);

        let top_programs: Vec<ProgramSummaryJson> = progs
            .into_iter()
            .map(|(pid, p)| {
                let mut shape_vec: Vec<(&([u8; 8], u8, u64), &ShapeCounters)> =
                    p.shapes.iter().collect();
                shape_vec.sort_by(|a, b| b.1.exec_ns.cmp(&a.1.exec_ns));

                let top_cov = |k: usize| -> CoverageJson {
                    let (calls, cu, exec_ns) = shape_vec.iter().take(k).fold(
                        (0u64, 0u64, 0u64),
                        |(c, u, e), (_, s)| (c + s.calls, u + s.cu, e + s.exec_ns),
                    );
                    CoverageJson {
                        calls_pct: pct(calls, p.calls),
                        cu_pct: pct(cu, p.cu),
                        exec_ns_pct: pct(exec_ns, p.exec_ns),
                    }
                };

                let top_shapes: Vec<ShapeSummaryJson> = shape_vec
                    .iter()
                    .take(16)
                    .map(|((disc8, disc_len, sh), s)| {
                        let (ix_data_len, ix_prefix_hex, num_accounts, accounts) =
                            if let Some(ex) = &s.exemplar {
                                let accs = ex
                                    .accounts
                                    .iter()
                                    .map(|a| {
                                        if a.dup_index != NON_DUP {
                                            SampleAccountJson {
                                                dup: a.dup_index,
                                                signer: false,
                                                writable: false,
                                                executable: false,
                                                data_len: 0,
                                                owner: None,
                                                data_prefix_hex: None,
                                            }
                                        } else {
                                            SampleAccountJson {
                                                dup: NON_DUP,
                                                signer: (a.flags & FLAG_SIGNER) != 0,
                                                writable: (a.flags & FLAG_WRITABLE) != 0,
                                                executable: (a.flags & FLAG_EXECUTABLE) != 0,
                                                data_len: a.data_len,
                                                owner: Some(a.owner.to_string()),
                                                data_prefix_hex: Some(hex_encode(
                                                    &a.data_prefix[..(a.data_len.min(8) as usize)],
                                                )),
                                            }
                                        }
                                    })
                                    .collect();
                                (
                                    ex.ix_data_len,
                                    hex_encode(
                                        &ex.ix_data_prefix[..(ex.ix_data_len.min(16) as usize)],
                                    ),
                                    ex.accounts.len(),
                                    accs,
                                )
                            } else {
                                (0, String::new(), 0, Vec::new())
                            };

                        ShapeSummaryJson {
                            disc8_hex: hex_encode(&disc8[..(*disc_len as usize)]),
                            shape_hash_strict: format!("{sh:016x}"),
                            calls: s.calls,
                            ok_calls: s.ok_calls,
                            cu: s.cu,
                            exec_ns: s.exec_ns,
                            serialize_ns: s.serialize_ns,
                            deserialize_ns: s.deserialize_ns,
                            resized_calls: s.resized_calls,
                            owner_changed_calls: s.owner_changed_calls,
                            ix_data_len,
                            ix_prefix_hex,
                            num_accounts,
                            accounts,
                        }
                    })
                    .collect();

                ProgramSummaryJson {
                    program_id: pid.to_string(),
                    sbpf_version: p.sbpf_version,
                    calls: p.calls,
                    ok_calls: p.ok_calls,
                    err_calls: p.err_calls,
                    top_level_calls: p.top_level_calls,
                    cpi_calls: p.cpi_calls,
                    jit_calls: p.jit_calls,
                    interp_calls: p.interp_calls,
                    cu: p.cu,
                    exec_ns: p.exec_ns,
                    exec_ns_share_pct: pct(p.exec_ns, total_exec_ns),
                    serialize_ns: p.serialize_ns,
                    deserialize_ns: p.deserialize_ns,
                    resized_calls: p.resized_calls,
                    owner_changed_calls: p.owner_changed_calls,
                    unique_shapes_strict: p.strict_hashes.len(),
                    unique_shapes_layout: p.layout_hashes.len(),
                    unique_shapes_with_disc: p.disc_hashes.len(),
                    unique_ix_lens: p.ix_lens.len(),
                    tracked_disc_x_shape_count: p.shapes.len(),
                    top1_coverage: top_cov(1),
                    top4_coverage: top_cov(4),
                    top16_coverage: top_cov(16),
                    top_shapes,
                }
            })
            .collect();

        let mut edges: Vec<(&(Pubkey, Pubkey), &CpiDelta)> = self.cpi_edges.iter().collect();
        edges.sort_by(|a, b| b.1.calls.cmp(&a.1.calls));
        edges.truncate(200);
        let top_cpi_edges: Vec<CpiEdgeJson> = edges
            .into_iter()
            .map(|((caller, callee), e)| CpiEdgeJson {
                caller: caller.to_string(),
                callee: callee.to_string(),
                calls: e.calls,
                cu: e.cu,
                exec_ns: e.exec_ns,
            })
            .collect();

        let (dropped_batches, dropped_samples) = tracer()
            .map(|s| {
                (
                    s.dropped_batches.load(Ordering::Relaxed),
                    s.dropped_samples.load(Ordering::Relaxed),
                )
            })
            .unwrap_or((0, 0));

        let backend = if crate::vm::parrot_jit_enabled() {
            "parrot-jit"
        } else if crate::vm::parrot_interpreter_enabled() {
            "parrot-interpreter"
        } else {
            "default-jit"
        };

        let summary = SummaryJson {
            timestamp_epoch: now_epoch,
            elapsed_secs: self.start.elapsed().as_secs(),
            backend: backend.to_string(),
            unique_programs: self.programs.len(),
            total_calls,
            total_cu,
            total_exec_ns,
            total_serialize_ns,
            total_deserialize_ns,
            total_resized_calls: total_resized,
            total_owner_changed_calls: total_owner_changed,
            dropped_batches,
            dropped_samples,
            top_programs,
            top_cpi_edges,
        };

        let tmp_path = dir.join("summary_latest.json.tmp");
        let latest_path = dir.join("summary_latest.json");
        if let Ok(file) = File::create(&tmp_path) {
            let mut writer = BufWriter::new(file);
            if serde_json::to_writer_pretty(&mut writer, &summary).is_ok()
                && writer.flush().is_ok()
            {
                let _ = fs::rename(&tmp_path, &latest_path);
            }
        }
    }
}

fn pct(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        (part as f64 * 100.0) / (whole as f64)
    }
}

#[derive(Serialize)]
struct CoverageJson {
    calls_pct: f64,
    cu_pct: f64,
    exec_ns_pct: f64,
}

#[derive(Serialize)]
struct ShapeSummaryJson {
    disc8_hex: String,
    shape_hash_strict: String,
    calls: u64,
    ok_calls: u64,
    cu: u64,
    exec_ns: u64,
    serialize_ns: u64,
    deserialize_ns: u64,
    resized_calls: u64,
    owner_changed_calls: u64,
    ix_data_len: u32,
    ix_prefix_hex: String,
    num_accounts: usize,
    accounts: Vec<SampleAccountJson>,
}

#[derive(Serialize)]
struct ProgramSummaryJson {
    program_id: String,
    sbpf_version: u8,
    calls: u64,
    ok_calls: u64,
    err_calls: u64,
    top_level_calls: u64,
    cpi_calls: u64,
    jit_calls: u64,
    interp_calls: u64,
    cu: u64,
    exec_ns: u64,
    exec_ns_share_pct: f64,
    serialize_ns: u64,
    deserialize_ns: u64,
    resized_calls: u64,
    owner_changed_calls: u64,
    unique_shapes_strict: usize,
    unique_shapes_layout: usize,
    unique_shapes_with_disc: usize,
    unique_ix_lens: usize,
    tracked_disc_x_shape_count: usize,
    top1_coverage: CoverageJson,
    top4_coverage: CoverageJson,
    top16_coverage: CoverageJson,
    top_shapes: Vec<ShapeSummaryJson>,
}

#[derive(Serialize)]
struct CpiEdgeJson {
    caller: String,
    callee: String,
    calls: u64,
    cu: u64,
    exec_ns: u64,
}

#[derive(Serialize)]
struct SummaryJson {
    timestamp_epoch: u64,
    elapsed_secs: u64,
    backend: String,
    unique_programs: usize,
    total_calls: u64,
    total_cu: u64,
    total_exec_ns: u64,
    total_serialize_ns: u64,
    total_deserialize_ns: u64,
    total_resized_calls: u64,
    total_owner_changed_calls: u64,
    dropped_batches: u64,
    dropped_samples: u64,
    top_programs: Vec<ProgramSummaryJson>,
    top_cpi_edges: Vec<CpiEdgeJson>,
}

fn aggregator_loop(
    rx: mpsc::Receiver<TracerMsg>,
    dir: PathBuf,
    flush_interval: Duration,
    max_sample_mb: u64,
) {
    let mut agg = GlobalAgg::new();
    let max_sample_bytes = max_sample_mb.saturating_mul(1024 * 1024);
    let sample_path = dir.join("samples.jsonl");
    let mut sample_bytes_written = fs::metadata(&sample_path).map(|m| m.len()).unwrap_or(0);
    let mut sample_writer = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&sample_path)
        .ok()
        .map(BufWriter::new);

    let mut last_flush = Instant::now();

    loop {
        match rx.recv_timeout(Duration::from_secs(2)) {
            Ok(TracerMsg::Batch(batch)) => {
                agg.merge(batch);
            }
            Ok(TracerMsg::Sample(sample)) => {
                if sample_bytes_written < max_sample_bytes {
                    if let Some(writer) = sample_writer.as_mut() {
                        if let Ok(line) = serde_json::to_string(&sample) {
                            if writer.write_all(line.as_bytes()).is_ok()
                                && writer.write_all(b"\n").is_ok()
                            {
                                sample_bytes_written += line.len() as u64 + 1;
                            }
                        }
                    }
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                if let Some(writer) = sample_writer.as_mut() {
                    let _ = writer.flush();
                }
                agg.write_summary(&dir);
                break;
            }
        }

        if last_flush.elapsed() >= flush_interval {
            if let Some(writer) = sample_writer.as_mut() {
                let _ = writer.flush();
            }
            agg.write_summary(&dir);
            last_flush = Instant::now();
        }
    }
}
