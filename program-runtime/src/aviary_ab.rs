//! Live Mainnet A/B Speedup Telemetry for Aviary (Parrot T0 / Condor T1 / Peregrine T2).
//!
//! Activated only when `AVIARY_AB_DIR` is set.
//! Uses thread-local batching + a single background aggregator thread so Agave replay threads
//! incur near-zero overhead and zero global lock contention.
//!
//! Writes every `AVIARY_AB_FLUSH_SECS` (default 15s) atomically to:
//! - `$AVIARY_AB_DIR/report_latest.txt`
//! - `$AVIARY_AB_DIR/report_latest.json`

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::indexing_slicing)]

use {
    serde::Serialize,
    solana_pubkey::Pubkey,
    solana_sbpf::aviary::{
        self, AviaryExecInfo, TIER_PGO_SAMPLE, TIER_T0_LEGACY, TIER_T0_PARROT,
        TIER_T1_CONDOR, TIER_T2_PEREGRINE,
    },
    std::{
        cell::RefCell,
        collections::HashMap,
        fmt::Write as FmtWrite,
        fs,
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

const LOCAL_FLUSH_THRESHOLD: usize = 1024;
const CHANNEL_CAPACITY: usize = 512;

#[derive(Clone, Copy)]
struct SampleEvent {
    program_id: Pubkey,
    disc8: [u8; 8],
    disc_len: u8,
    actual_tier: u8,
    ab_target: u8,
    t1_ready: bool,
    t2_ready: bool,
    cu: u64,
    self_ns: u64,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
struct TierBucket {
    calls: u64,
    cu: u64,
    self_ns: u64,
}

impl TierBucket {
    #[inline(always)]
    fn add(&mut self, cu: u64, self_ns: u64) {
        self.calls += 1;
        self.cu += cu;
        self.self_ns += self_ns;
    }

    fn ns_per_1k_cu(&self) -> f64 {
        if self.cu == 0 {
            0.0
        } else {
            (self.self_ns as f64) * 1000.0 / (self.cu as f64)
        }
    }

    fn total_ms(&self) -> f64 {
        (self.self_ns as f64) / 1e6
    }
}

#[derive(Clone, Debug, Default)]
struct ProgramAbStats {
    /// A/B arms measured ONLY once T1 is ready (pure apples-to-apples!).
    /// Indexed by `ab_target`: 0 = T0 arm, 1 = T1 arm, 2 = T2 arm.
    t1_ready_arms: [TierBucket; 3],
    /// A/B arms measured ONLY once T2 has >=1 compiled spec.
    t2_ready_arms: [TierBucket; 3],
    /// Subset of `t2_ready_arms[2]` that actually hit a Peregrine T2 spec.
    t2_pure_hits: TierBucket,
    /// Whole-program totals across ALL calls (including cold before promotion), by `ab_target`.
    all_arms: [TierBucket; 3],
    /// Totals by actual executed tier when A/B is off (or overall diagnostics).
    by_actual: [TierBucket; 6],
    /// Number of distinct discriminators tracked in `Aggregator::discs` for this program.
    discs_tracked: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ProgDiscKey {
    program_id: Pubkey,
    disc8: [u8; 8],
    disc_len: u8,
}

#[derive(Clone, Debug, Default)]
struct DiscAbStats {
    /// Indexed by `ab_target` (0 = T0, 1 = T1, 2 = T2), recorded once T2 is ready on the program.
    arms: [TierBucket; 3],
    t2_hits: u64,
}

struct AbRuntime {
    tx: SyncSender<Vec<SampleEvent>>,
}

static AB_RUNTIME: OnceLock<Option<AbRuntime>> = OnceLock::new();
static DROPPED_BATCHES: AtomicU64 = AtomicU64::new(0);

fn init_runtime() -> Option<AbRuntime> {
    let dir_str = std::env::var("AVIARY_AB_DIR").ok()?;
    let dir_str = dir_str.trim();
    if dir_str.is_empty() {
        return None;
    }
    let out_dir = PathBuf::from(dir_str);
    if let Err(err) = fs::create_dir_all(&out_dir) {
        eprintln!("[AVIARY-AB] failed to create {:?}: {err}", out_dir);
        return None;
    }
    let flush_secs = std::env::var("AVIARY_AB_FLUSH_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(15)
        .max(2);

    let (tx, rx) = mpsc::sync_channel::<Vec<SampleEvent>>(CHANNEL_CAPACITY);
    let _ = thread::Builder::new()
        .name("aviary-ab-agg".to_string())
        .spawn(move || aggregator_loop(rx, out_dir, Duration::from_secs(flush_secs)));

    eprintln!(
        "[AVIARY-AB] live A/B reporter active -> {} (flush={}s)",
        dir_str, flush_secs
    );
    Some(AbRuntime { tx })
}

#[inline(always)]
pub fn is_enabled() -> bool {
    AB_RUNTIME.get_or_init(init_runtime).is_some()
}

thread_local! {
    static LOCAL_BUF: RefCell<Vec<SampleEvent>> = RefCell::new(Vec::with_capacity(LOCAL_FLUSH_THRESHOLD));
}

#[inline(always)]
pub fn record(
    program_id: Pubkey,
    ix_data: &[u8],
    info: AviaryExecInfo,
    cu: u64,
    self_ns: u64,
) {
    let Some(rt) = AB_RUNTIME.get_or_init(init_runtime).as_ref() else {
        return;
    };
    let mut disc8 = [0u8; 8];
    let disc_len = ix_data.len().min(8);
    if disc_len > 0 {
        disc8[..disc_len].copy_from_slice(&ix_data[..disc_len]);
    }
    let ev = SampleEvent {
        program_id,
        disc8,
        disc_len: disc_len as u8,
        actual_tier: info.actual_tier,
        ab_target: info.ab_target,
        t1_ready: info.t1_ready,
        t2_ready: info.t2_ready,
        cu,
        self_ns,
    };
    LOCAL_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.push(ev);
        if buf.len() >= LOCAL_FLUSH_THRESHOLD {
            let batch = std::mem::replace(&mut *buf, Vec::with_capacity(LOCAL_FLUSH_THRESHOLD));
            if let Err(TrySendError::Full(_)) = rt.tx.try_send(batch) {
                DROPPED_BATCHES.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
}

struct Aggregator {
    started: Instant,
    programs: HashMap<Pubkey, ProgramAbStats>,
    discs: HashMap<ProgDiscKey, DiscAbStats>,
    total_events: u64,
    pgo_samples: u64,
}

impl Aggregator {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            programs: HashMap::new(),
            discs: HashMap::new(),
            total_events: 0,
            pgo_samples: 0,
        }
    }

    fn ingest(&mut self, batch: Vec<SampleEvent>) {
        for ev in batch {
            self.total_events += 1;
            if ev.actual_tier == TIER_PGO_SAMPLE {
                self.pgo_samples += 1;
                continue;
            }
            let p = self.programs.entry(ev.program_id).or_default();
            let actual_idx = (ev.actual_tier as usize).min(5);
            p.by_actual[actual_idx].add(ev.cu, ev.self_ns);

            if ev.ab_target <= 2 {
                let arm = ev.ab_target as usize;
                p.all_arms[arm].add(ev.cu, ev.self_ns);
                if ev.t1_ready {
                    p.t1_ready_arms[arm].add(ev.cu, ev.self_ns);
                }
                if ev.t2_ready {
                    p.t2_ready_arms[arm].add(ev.cu, ev.self_ns);
                    if arm == 2 && ev.actual_tier == TIER_T2_PEREGRINE {
                        p.t2_pure_hits.add(ev.cu, ev.self_ns);
                    }
                    let dk = ProgDiscKey {
                        program_id: ev.program_id,
                        disc8: ev.disc8,
                        disc_len: ev.disc_len,
                    };
                    // Always record existing keys and actual T2 hits; cap speculative non-hit keys
                    // per program so dynamic-payload programs (e.g. Memo) cannot exhaust the map.
                    if let Some(d) = self.discs.get_mut(&dk) {
                        d.arms[arm].add(ev.cu, ev.self_ns);
                        if arm == 2 && ev.actual_tier == TIER_T2_PEREGRINE {
                            d.t2_hits += 1;
                        }
                    } else if (arm == 2 && ev.actual_tier == TIER_T2_PEREGRINE)
                        || p.discs_tracked < 32
                    {
                        if self.discs.len() < 16384 {
                            p.discs_tracked += 1;
                            let d = self.discs.entry(dk).or_default();
                            d.arms[arm].add(ev.cu, ev.self_ns);
                            if arm == 2 && ev.actual_tier == TIER_T2_PEREGRINE {
                                d.t2_hits += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    fn write_reports(&self, out_dir: &PathBuf) {
        let elapsed_s = self.started.elapsed().as_secs_f64();
        let unix_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let pool = aviary::pool_stats();
        let cfg = aviary::config();

        // Aggregate summaries
        let mut whole = [TierBucket::default(); 3];
        let mut promoted_t1 = [TierBucket::default(); 3];
        let mut promoted_t2 = [TierBucket::default(); 3];
        let mut promoted_t2_hits = TierBucket::default();
        let mut by_actual = [TierBucket::default(); 6];

        for p in self.programs.values() {
            for i in 0..3 {
                whole[i].calls += p.all_arms[i].calls;
                whole[i].cu += p.all_arms[i].cu;
                whole[i].self_ns += p.all_arms[i].self_ns;

                promoted_t1[i].calls += p.t1_ready_arms[i].calls;
                promoted_t1[i].cu += p.t1_ready_arms[i].cu;
                promoted_t1[i].self_ns += p.t1_ready_arms[i].self_ns;

                promoted_t2[i].calls += p.t2_ready_arms[i].calls;
                promoted_t2[i].cu += p.t2_ready_arms[i].cu;
                promoted_t2[i].self_ns += p.t2_ready_arms[i].self_ns;
            }
            promoted_t2_hits.calls += p.t2_pure_hits.calls;
            promoted_t2_hits.cu += p.t2_pure_hits.cu;
            promoted_t2_hits.self_ns += p.t2_pure_hits.self_ns;
            for i in 0..6 {
                by_actual[i].calls += p.by_actual[i].calls;
                by_actual[i].cu += p.by_actual[i].cu;
                by_actual[i].self_ns += p.by_actual[i].self_ns;
            }
        }

        let speedup = |base: &TierBucket, opt: &TierBucket| -> f64 {
            let b = base.ns_per_1k_cu();
            let o = opt.ns_per_1k_cu();
            if b > 0.0 && o > 0.0 { b / o } else { 0.0 }
        };

        let mut txt = String::with_capacity(16384);
        let _ = writeln!(
            txt,
            "========================================================================================================"
        );
        let _ = writeln!(
            txt,
            "AVIARY LIVE MAINNET A/B REPORT | elapsed={:.1}s | unix={} | events={} | programs={} | dropped_batches={}",
            elapsed_s,
            unix_ts,
            self.total_events,
            self.programs.len(),
            DROPPED_BATCHES.load(Ordering::Relaxed),
        );
        let _ = writeln!(
            txt,
            "Config: ab_mode={:?} ab_tiers={:?} ab_window={}s async={} threads={} max_t1={}",
            cfg.ab_mode,
            cfg.ab_tiers,
            cfg.ab_window_secs,
            cfg.async_compile,
            cfg.compile_threads,
            cfg.max_t1_programs,
        );
        let t1_avg_ms = if pool.t1_ready > 0 {
            pool.t1_compile_ms_total as f64 / pool.t1_ready as f64
        } else {
            0.0
        };
        let t2_avg_ms = if pool.t2_ready > 0 {
            pool.t2_compile_ms_total as f64 / pool.t2_ready as f64
        } else {
            0.0
        };
        let _ = writeln!(
            txt,
            "Compiler Pool: T1(ready={} compiling={} queued={} failed={} avg={:.0}ms) | T2(ready={} compiling={} queued={} failed={} avg={:.0}ms) | pgo_samples={}",
            pool.t1_ready,
            pool.t1_compiling,
            pool.t1_queued,
            pool.t1_failed,
            t1_avg_ms,
            pool.t2_ready,
            pool.t2_compiling,
            pool.t2_queued,
            pool.t2_failed,
            t2_avg_ms,
            self.pgo_samples,
        );
        let _ = writeln!(
            txt,
            "Actual Exec Totals: T0_Parrot={} ({:.1}M CU) | T0_Legacy={} ({:.1}M CU) | T1_Condor={} ({:.1}M CU) | T2_Peregrine={} ({:.1}M CU)",
            by_actual[TIER_T0_PARROT as usize].calls,
            by_actual[TIER_T0_PARROT as usize].cu as f64 / 1e6,
            by_actual[TIER_T0_LEGACY as usize].calls,
            by_actual[TIER_T0_LEGACY as usize].cu as f64 / 1e6,
            by_actual[TIER_T1_CONDOR as usize].calls,
            by_actual[TIER_T1_CONDOR as usize].cu as f64 / 1e6,
            by_actual[TIER_T2_PEREGRINE as usize].calls,
            by_actual[TIER_T2_PEREGRINE as usize].cu as f64 / 1e6,
        );
        let _ = writeln!(
            txt,
            "--------------------------------------------------------------------------------------------------------"
        );
        let _ = writeln!(
            txt,
            "{:<28} {:>10} {:>9} {:>11} {:>10} {:>9} {:>9}",
            "COHORT / ARM", "CALLS", "M_CU", "TOTAL_MS", "NS/1K_CU", "vs T0", "vs T1"
        );
        for (label, arms) in [
            ("WHOLE-CHAIN (all progs)", &whole),
            ("PROMOTED T1+ (warm progs)", &promoted_t1),
            ("PEREGRINE T2+ (T2 progs)", &promoted_t2),
        ] {
            let _ = writeln!(txt, "-- {} --", label);
            for (idx, arm_name) in [(0, "  Arm T0 (Parrot/Base)"), (1, "  Arm T1 (Condor)"), (2, "  Arm T2 (Peregrine)")] {
                let b = &arms[idx];
                if b.calls == 0 {
                    continue;
                }
                let s0 = if idx == 0 { 1.0 } else { speedup(&arms[0], b) };
                let s1 = if idx <= 1 { 1.0 } else { speedup(&arms[1], b) };
                let _ = writeln!(
                    txt,
                    "{:<28} {:>10} {:>9.1} {:>11.1} {:>10.1} {:>8.2}x {:>8.2}x",
                    arm_name,
                    b.calls,
                    b.cu as f64 / 1e6,
                    b.total_ms(),
                    b.ns_per_1k_cu(),
                    s0,
                    s1,
                );
            }
        }
        if promoted_t2_hits.calls > 0 && promoted_t2[2].calls > 0 {
            let hit_pct = 100.0 * promoted_t2_hits.calls as f64 / promoted_t2[2].calls as f64;
            let hit_cu_pct = if promoted_t2[2].cu > 0 {
                100.0 * promoted_t2_hits.cu as f64 / promoted_t2[2].cu as f64
            } else {
                0.0
            };
            let _ = writeln!(
                txt,
                "  Peregrine Pure T2 Hits: calls={} ({:.1}% of T2-arm calls, {:.1}% of T2-arm CU) | ns/1kCU={:.1}",
                promoted_t2_hits.calls,
                hit_pct,
                hit_cu_pct,
                promoted_t2_hits.ns_per_1k_cu(),
            );
        }

        // Top 35 Promoted Programs Table
        let _ = writeln!(
            txt,
            "--------------------------------------------------------------------------------------------------------"
        );
        let _ = writeln!(
            txt,
            "TOP PROMOTED PROGRAMS (warm A/B arms only, self_ns excl. nested CPIs):"
        );
        let _ = writeln!(
            txt,
            "{:<14} {:>8} {:>8} {:>9} {:>9} {:>7} {:>9} {:>7} {:>7} {:>7}",
            "PROGRAM", "CALLS", "M_CU", "T0 ns/kCU", "T1 ns/kCU", "T1/T0", "T2 ns/kCU", "T2/T0", "T2/T1", "T2 hit%"
        );

        let mut progs: Vec<(&Pubkey, &ProgramAbStats, u64)> = self
            .programs
            .iter()
            .filter_map(|(pk, st)| {
                let cu = st.t1_ready_arms[0].cu + st.t1_ready_arms[1].cu + st.t1_ready_arms[2].cu;
                if cu > 0 { Some((pk, st, cu)) } else { None }
            })
            .collect();
        progs.sort_by(|a, b| b.2.cmp(&a.2));

        let mut json_progs = Vec::new();
        for (rank, (pk, st, total_cu)) in progs.iter().take(100).enumerate() {
            let pk_s = pk.to_string();
            let short = &pk_s[..pk_s.len().min(12)];
            let t0 = &st.t1_ready_arms[0];
            let t1 = &st.t1_ready_arms[1];
            let calls = t0.calls + t1.calls + st.t1_ready_arms[2].calls;
            let sp_10 = speedup(t0, t1);
            // When T2 specs are compiled, compare T2 against T0/T1 strictly on the post-T2
            // window (`t2_ready_arms`) so T2 ratios are not diluted by pre-T2 warmup calls.
            let (t2_show, sp_20, sp_21) = if st.t2_ready_arms[2].calls >= 16 {
                (
                    &st.t2_ready_arms[2],
                    speedup(&st.t2_ready_arms[0], &st.t2_ready_arms[2]),
                    speedup(&st.t2_ready_arms[1], &st.t2_ready_arms[2]),
                )
            } else {
                (
                    &st.t1_ready_arms[2],
                    speedup(t0, &st.t1_ready_arms[2]),
                    speedup(t1, &st.t1_ready_arms[2]),
                )
            };
            let hit_pct = if st.t2_ready_arms[2].calls > 0 {
                100.0 * st.t2_pure_hits.calls as f64 / st.t2_ready_arms[2].calls as f64
            } else {
                0.0
            };
            if rank < 35 {
                let _ = writeln!(
                    txt,
                    "{:<14} {:>8} {:>8.1} {:>9.1} {:>9.1} {:>6.2}x {:>9.1} {:>6.2}x {:>6.2}x {:>6.1}%",
                    short,
                    calls,
                    *total_cu as f64 / 1e6,
                    t0.ns_per_1k_cu(),
                    t1.ns_per_1k_cu(),
                    sp_10,
                    t2_show.ns_per_1k_cu(),
                    sp_20,
                    sp_21,
                    hit_pct,
                );
            }
            json_progs.push(JsonProgRow {
                program_id: pk_s,
                t0: *t0,
                t1: *t1,
                t2: *t2_show,
                t2_pure_hits: st.t2_pure_hits,
                t1_vs_t0: sp_10,
                t2_vs_t0: sp_20,
                t2_vs_t1: sp_21,
                t2_hit_pct: hit_pct,
            });
        }

        // Top Matched (Program, Disc8) Peregrine-Specialized Discriminators
        let mut matched_discs: Vec<(&ProgDiscKey, &DiscAbStats, u64)> = self
            .discs
            .iter()
            .filter_map(|(k, d)| {
                if d.t2_hits >= 10 && d.arms[0].calls >= 10 {
                    let cu = d.arms[0].cu + d.arms[1].cu + d.arms[2].cu;
                    Some((k, d, cu))
                } else {
                    None
                }
            })
            .collect();
        matched_discs.sort_by(|a, b| b.2.cmp(&a.2));
        let mut json_discs = Vec::new();
        if !matched_discs.is_empty() {
            let _ = writeln!(
                txt,
                "--------------------------------------------------------------------------------------------------------"
            );
            let _ = writeln!(
                txt,
                "TOP PEREGRINE-SPECIALIZED (PROGRAM, DISC8) MATCHED A/B (exact same ix discriminator!):"
            );
            let _ = writeln!(
                txt,
                "{:<12} {:<16} {:>7} {:>8} {:>9} {:>9} {:>7} {:>9} {:>7} {:>7}",
                "PROGRAM", "DISC8", "T2HITS", "M_CU", "T0 ns/kCU", "T1 ns/kCU", "T1/T0", "T2 ns/kCU", "T2/T0", "T2/T1"
            );
            for (rank, (k, d, cu)) in matched_discs.iter().take(60).enumerate() {
                let pk_s = k.program_id.to_string();
                let short = &pk_s[..pk_s.len().min(10)];
                let mut hex = String::with_capacity(16);
                for b in &k.disc8[..k.disc_len as usize] {
                    let _ = write!(hex, "{:02x}", b);
                }
                let s10 = speedup(&d.arms[0], &d.arms[1]);
                let s20 = speedup(&d.arms[0], &d.arms[2]);
                let s21 = speedup(&d.arms[1], &d.arms[2]);
                if rank < 25 {
                    let _ = writeln!(
                        txt,
                        "{:<12} {:<16} {:>7} {:>8.1} {:>9.1} {:>9.1} {:>6.2}x {:>9.1} {:>6.2}x {:>6.2}x",
                        short,
                        hex,
                        d.t2_hits,
                        *cu as f64 / 1e6,
                        d.arms[0].ns_per_1k_cu(),
                        d.arms[1].ns_per_1k_cu(),
                        s10,
                        d.arms[2].ns_per_1k_cu(),
                        s20,
                        s21,
                    );
                }
                json_discs.push(JsonDiscRow {
                    program_id: pk_s,
                    disc_hex: hex,
                    t2_hits: d.t2_hits,
                    t0: d.arms[0],
                    t1: d.arms[1],
                    t2: d.arms[2],
                    t1_vs_t0: s10,
                    t2_vs_t0: s20,
                    t2_vs_t1: s21,
                });
            }
        }
        let _ = writeln!(
            txt,
            "========================================================================================================"
        );

        let txt_tmp = out_dir.join("report_latest.txt.tmp");
        let txt_dst = out_dir.join("report_latest.txt");
        if fs::write(&txt_tmp, &txt).is_ok() {
            let _ = fs::rename(&txt_tmp, &txt_dst);
        }

        let json_report = JsonReport {
            elapsed_secs: elapsed_s,
            unix_ts,
            total_events: self.total_events,
            programs_seen: self.programs.len(),
            dropped_batches: DROPPED_BATCHES.load(Ordering::Relaxed),
            pgo_samples: self.pgo_samples,
            ab_mode: format!("{:?}", cfg.ab_mode),
            ab_window_secs: cfg.ab_window_secs,
            compile_threads: cfg.compile_threads,
            max_t1: cfg.max_t1_programs,
            t1_ready: pool.t1_ready,
            t1_compiling: pool.t1_compiling,
            t1_queued: pool.t1_queued,
            t1_failed: pool.t1_failed,
            t1_avg_ms,
            t2_ready: pool.t2_ready,
            t2_compiling: pool.t2_compiling,
            t2_queued: pool.t2_queued,
            t2_failed: pool.t2_failed,
            t2_avg_ms,
            actual_t0_parrot: by_actual[0],
            actual_t0_legacy: by_actual[1],
            actual_t1_condor: by_actual[2],
            actual_t2_peregrine: by_actual[3],
            whole,
            promoted_t1,
            promoted_t2,
            promoted_t2_hits,
            programs: json_progs,
            matched_discs: json_discs,
        };
        if let Ok(json_s) = serde_json::to_string_pretty(&json_report) {
            let j_tmp = out_dir.join("report_latest.json.tmp");
            let j_dst = out_dir.join("report_latest.json");
            if fs::write(&j_tmp, &json_s).is_ok() {
                let _ = fs::rename(&j_tmp, &j_dst);
            }
        }
    }
}

#[derive(Serialize)]
struct JsonProgRow {
    program_id: String,
    t0: TierBucket,
    t1: TierBucket,
    t2: TierBucket,
    t2_pure_hits: TierBucket,
    t1_vs_t0: f64,
    t2_vs_t0: f64,
    t2_vs_t1: f64,
    t2_hit_pct: f64,
}

#[derive(Serialize)]
struct JsonDiscRow {
    program_id: String,
    disc_hex: String,
    t2_hits: u64,
    t0: TierBucket,
    t1: TierBucket,
    t2: TierBucket,
    t1_vs_t0: f64,
    t2_vs_t0: f64,
    t2_vs_t1: f64,
}

#[derive(Serialize)]
struct JsonReport {
    elapsed_secs: f64,
    unix_ts: u64,
    total_events: u64,
    programs_seen: usize,
    dropped_batches: u64,
    pgo_samples: u64,
    ab_mode: String,
    ab_window_secs: u64,
    compile_threads: usize,
    max_t1: usize,
    t1_ready: u64,
    t1_compiling: u64,
    t1_queued: u64,
    t1_failed: u64,
    t1_avg_ms: f64,
    t2_ready: u64,
    t2_compiling: u64,
    t2_queued: u64,
    t2_failed: u64,
    t2_avg_ms: f64,
    actual_t0_parrot: TierBucket,
    actual_t0_legacy: TierBucket,
    actual_t1_condor: TierBucket,
    actual_t2_peregrine: TierBucket,
    whole: [TierBucket; 3],
    promoted_t1: [TierBucket; 3],
    promoted_t2: [TierBucket; 3],
    promoted_t2_hits: TierBucket,
    programs: Vec<JsonProgRow>,
    matched_discs: Vec<JsonDiscRow>,
}

fn aggregator_loop(rx: mpsc::Receiver<Vec<SampleEvent>>, out_dir: PathBuf, flush_interval: Duration) {
    let mut agg = Aggregator::new();
    let mut last_flush = Instant::now();
    loop {
        let timeout = flush_interval.saturating_sub(last_flush.elapsed());
        match rx.recv_timeout(timeout) {
            Ok(batch) => {
                agg.ingest(batch);
                while let Ok(more) = rx.try_recv() {
                    agg.ingest(more);
                }
                if last_flush.elapsed() >= flush_interval {
                    agg.write_reports(&out_dir);
                    last_flush = Instant::now();
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                agg.write_reports(&out_dir);
                last_flush = Instant::now();
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                agg.write_reports(&out_dir);
                break;
            }
        }
    }
}
