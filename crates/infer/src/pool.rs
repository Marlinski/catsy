//! A small spinning thread pool for inference.
//!
//! One token runs ~250 matrix products of about a millisecond each. A normal
//! pool puts its threads to sleep between them; waking 8 threads then costs as
//! much as the work, and idle cores drop to their lowest clock. Here workers
//! spin while jobs keep coming (picking up the next one within microseconds)
//! and only sleep after a few milliseconds without work, so nothing burns
//! battery between turns. Items are handed out from a shared counter, so slow
//! little cores simply take fewer of them.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

type Task = dyn Fn(usize) + Sync;

struct Job {
    /// Lifetime-erased: `run` does not return until every worker has dropped
    /// its handle to this job, so the closure outlives every call.
    f: *const Task,
    next: AtomicUsize,
    total: usize,
    done: AtomicUsize,
}

// SAFETY: `f` points to a `Sync` closure kept alive by `run` (see above).
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Shared {
    generation: AtomicU64,
    job: Mutex<Option<Arc<Job>>>,
    sleepers: AtomicUsize,
    wake: Condvar,
    wake_lock: Mutex<()>,
    stop: AtomicBool,
}

pub struct Pool {
    shared: Arc<Shared>,
    threads: usize,
    /// Cores the pool runs on; the first is for the calling thread.
    cores: Vec<usize>,
}

/// The performance cores: everything except the slowest cluster (little
/// in-order cores make every parallel step wait for them). Fastest first.
pub fn performance_cores() -> Vec<usize> {
    // all configured CPUs, not the calling thread's affinity mask
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: sysconf has no preconditions.
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_CONF) }.max(1) as usize;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let n = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let freq = |c: usize| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")).ok().and_then(|s| s.trim().parse::<u64>().ok());
    let f: Vec<Option<u64>> = (0..n).map(freq).collect();
    if f.iter().any(Option::is_none) {
        return (0..n).collect();
    }
    let f: Vec<u64> = f.into_iter().map(Option::unwrap).collect();
    let min = *f.iter().min().unwrap();
    let mut fast: Vec<usize> = (0..n).filter(|&c| f[c] > min).collect();
    if fast.is_empty() {
        fast = (0..n).collect();
    }
    fast.sort_by_key(|&c| std::cmp::Reverse(f[c]));
    fast
}

/// Pin the current thread to one core (best effort).
pub fn pin_to(core: usize) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: plain syscall on a zeroed, locally owned cpu_set_t.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(core, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let _ = core;
}

/// Profiling: total time spent in `run` and number of dispatches.
pub static RUN_NS: AtomicU64 = AtomicU64::new(0);
pub static RUNS: AtomicU64 = AtomicU64::new(0);

/// How long an idle worker spins before sleeping.
const SPIN: Duration = Duration::from_millis(5);

impl Pool {
    /// A pool on the given cores (one thread each, the caller takes the first).
    pub fn on_cores(cores: Vec<usize>) -> Self {
        let mut p = Pool::new_inner(cores.len(), Some(&cores));
        p.cores = cores;
        p
    }

    pub fn new(threads: usize) -> Self {
        Pool::new_inner(threads, None)
    }

    fn new_inner(threads: usize, cores: Option<&[usize]>) -> Self {
        let shared = Arc::new(Shared {
            generation: AtomicU64::new(0),
            job: Mutex::new(None),
            sleepers: AtomicUsize::new(0),
            wake: Condvar::new(),
            wake_lock: Mutex::new(()),
            stop: AtomicBool::new(false),
        });
        for i in 1..threads.max(1) {
            let s = shared.clone();
            let core = cores.map(|c| c[i]);
            thread::Builder::new()
                .name(format!("catsy-infer-{i}"))
                .spawn(move || {
                    if let Some(c) = core {
                        pin_to(c);
                    }
                    worker(&s)
                })
                .expect("spawn inference worker");
        }
        Pool { shared, threads: threads.max(1), cores: vec![] }
    }

    /// The process-wide pool: one pinned thread per performance core
    /// (CATSY_THREADS=n limits it to the n fastest).
    pub fn global() -> &'static Pool {
        static POOL: OnceLock<Pool> = OnceLock::new();
        POOL.get_or_init(|| {
            let mut cores = performance_cores();
            if let Some(n) = std::env::var("CATSY_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
                cores.truncate(n.max(1));
            }
            Pool::on_cores(cores)
        })
    }

    /// Pin the calling (inference) thread to the pool's first core. Call once
    /// from the thread that runs the model.
    pub fn pin_caller(&self) {
        if let Some(&c) = self.cores.first() {
            pin_to(c);
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Run `f(0..n)` across the pool (the caller works too) and wait for all of it.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        let t = Instant::now();
        self.run_inner(n, f);
        RUN_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        RUNS.fetch_add(1, Ordering::Relaxed);
    }

    fn run_inner(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 {
            return;
        }
        if n == 1 || self.threads == 1 {
            (0..n).for_each(f);
            return;
        }
        // SAFETY: erase the lifetime; we wait below until no worker holds the job.
        let f: *const Task = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static Task>(f) };
        let job = Arc::new(Job { f, next: AtomicUsize::new(0), total: n, done: AtomicUsize::new(0) });
        *self.shared.job.lock().unwrap() = Some(job.clone());
        self.shared.generation.fetch_add(1, Ordering::Release);
        if self.shared.sleepers.load(Ordering::Acquire) > 0 {
            let _g = self.shared.wake_lock.lock().unwrap();
            self.shared.wake.notify_all();
        }
        work(&job);
        while job.done.load(Ordering::Acquire) < n {
            std::hint::spin_loop();
        }
        // no new worker can pick it up; wait for the ones that did to let go
        self.shared.job.lock().unwrap().take();
        while Arc::strong_count(&job) > 1 {
            std::hint::spin_loop();
        }
    }
}

fn work(job: &Job) {
    loop {
        let i = job.next.fetch_add(1, Ordering::Relaxed);
        if i >= job.total {
            return;
        }
        // SAFETY: see `Job::f`.
        unsafe { (*job.f)(i) };
        job.done.fetch_add(1, Ordering::Release);
    }
}

fn worker(s: &Shared) {
    let mut seen = s.generation.load(Ordering::Acquire);
    loop {
        // spin for new work, then sleep
        let t = Instant::now();
        loop {
            if s.stop.load(Ordering::Relaxed) {
                return;
            }
            let g = s.generation.load(Ordering::Acquire);
            if g != seen {
                seen = g;
                break;
            }
            if t.elapsed() < SPIN {
                std::hint::spin_loop();
                continue;
            }
            let guard = s.wake_lock.lock().unwrap();
            s.sleepers.fetch_add(1, Ordering::AcqRel);
            // re-check under the lock so a notify can't slip between check and wait
            let guard = if s.generation.load(Ordering::Acquire) == seen { s.wake.wait_timeout(guard, Duration::from_secs(1)).unwrap().0 } else { guard };
            s.sleepers.fetch_sub(1, Ordering::AcqRel);
            drop(guard);
        }
        let job = s.job.lock().unwrap().clone();
        if let Some(job) = job {
            work(&job);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        let _g = self.shared.wake_lock.lock().unwrap();
        self.shared.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_item_once_across_many_jobs() {
        let pool = Pool::new(4);
        for round in 0..500 {
            let n = 1 + round % 37;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {round}");
        }
        // and after workers have gone to sleep
        std::thread::sleep(Duration::from_millis(20));
        let sum = AtomicUsize::new(0);
        pool.run(100, &|i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 4950);
    }
}
