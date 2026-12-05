//! Deteccao de hardware CPU (arquitetura, threads e recursos SIMD) e pool persistente de threads
//! com escalonamento dinamico (work-stealing por `AtomicUsize` para CPUs hibridas P+E cores).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuInfo {
    pub arch: &'static str,
    pub threads: usize,
    pub neon: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub avx2: bool,
    pub fma: bool,
}

impl CpuInfo {
    pub fn detect() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        #[cfg(target_arch = "aarch64")]
        let (dotprod, i8mm) = (
            std::arch::is_aarch64_feature_detected!("dotprod"),
            std::arch::is_aarch64_feature_detected!("i8mm"),
        );
        #[cfg(not(target_arch = "aarch64"))]
        let (dotprod, i8mm) = (false, false);

        #[cfg(target_arch = "x86_64")]
        let (avx2, fma) = (
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("fma"),
        );
        #[cfg(not(target_arch = "x86_64"))]
        let (avx2, fma) = (false, false);

        Self {
            arch: std::env::consts::ARCH,
            threads,
            neon: cfg!(target_arch = "aarch64"),
            dotprod,
            i8mm,
            avx2,
            fma,
        }
    }
}

/// Estado compartilhado entre a thread chamadora e os workers persistentes.
struct Job {
    gen: u64,
    active: usize,
    func: usize,
    call: fn(usize, usize, usize),
    shutdown: bool,
}

struct Shared {
    job: Mutex<Job>,
    wake: Condvar,
    done: AtomicUsize,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

/// Pool persistente de threads (zero deps, zero spawn por chamada).
/// A thread chamadora executa o indice `0`; `num_threads - 1` workers executam `1..num_threads`.
pub struct ThreadPool {
    num_threads: usize,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    dispatch_lock: Mutex<()>,
}

fn noop(_: usize, _: usize, _: usize) {}

impl ThreadPool {
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let shared = Arc::new(Shared {
            job: Mutex::new(Job {
                gen: 0,
                active: 0,
                func: 0,
                call: noop,
                shutdown: false,
            }),
            wake: Condvar::new(),
            done: AtomicUsize::new(0),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(num_threads - 1);
        for tid in 1..num_threads {
            let sh = Arc::clone(&shared);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("atlantico-w{tid}"))
                    .spawn(move || worker_loop(tid, &sh))
                    .expect("falha ao criar worker do ThreadPool"),
            );
        }
        Self {
            num_threads,
            shared,
            handles,
            dispatch_lock: Mutex::new(()),
        }
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Executa `f(tid, active)` em `active = max_workers.clamp(1, self.num_threads)` threads.
    /// Nao faz alocacao de heap nem cria threads.
    pub fn parallel<F>(&self, max_workers: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let active = max_workers.clamp(1, self.num_threads);
        if active <= 1 {
            f(0, 1);
            return;
        }
        fn trampoline<F: Fn(usize, usize) + Sync>(ptr: usize, tid: usize, total: usize) {
            // SAFETY: `ptr` aponta para `&F` na stack de `parallel`, viva ate `done == active - 1`.
            let f = unsafe { &*(ptr as *const F) };
            f(tid, total);
        }

        let _guard = self.dispatch_lock.lock().unwrap();
        let workers = active - 1;
        self.shared.done.store(0, Ordering::Release);
        {
            let mut j = self.shared.job.lock().unwrap();
            j.active = active;
            j.func = (&f as *const F) as usize;
            j.call = trampoline::<F>;
            j.gen = j.gen.wrapping_add(1);
            self.shared.wake.notify_all();
        }

        f(0, active);

        let mut spins = 0u32;
        while self.shared.done.load(Ordering::Acquire) < workers {
            if spins < 512 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                let g = self.shared.done_lock.lock().unwrap();
                if self.shared.done.load(Ordering::Acquire) < workers {
                    drop(self.shared.done_cv.wait(g).unwrap());
                }
            }
        }
    }

    /// Escalonamento dinamico por blocos (`AtomicUsize::fetch_add`): nucleos mais rapidos (P-cores)
    /// consomem mais blocos automaticamente sem esperar nucleos lentos (E-cores) na barreira.
    pub fn parallel_chunks<F>(&self, total: usize, chunk: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total == 0 {
            return;
        }
        let chunk = chunk.max(1);
        let n_chunks = total.div_ceil(chunk);
        if n_chunks <= 1 || self.num_threads <= 1 {
            f(0, total);
            return;
        }
        let next = AtomicUsize::new(0);
        self.parallel(n_chunks, |_, _| loop {
            let start = next.fetch_add(chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            f(start, (start + chunk).min(total));
        });
    }
}

fn worker_loop(tid: usize, sh: &Shared) {
    let mut last_gen = 0u64;
    loop {
        let (active, func, call) = {
            let mut j = sh.job.lock().unwrap();
            while j.gen == last_gen && !j.shutdown {
                j = sh.wake.wait(j).unwrap();
            }
            if j.shutdown {
                return;
            }
            last_gen = j.gen;
            (j.active, j.func, j.call)
        };
        if tid < active {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                call(func, tid, active);
            }));
            let prev = sh.done.fetch_add(1, Ordering::AcqRel);
            if prev + 1 == active - 1 {
                let _g = sh.done_lock.lock().unwrap();
                sh.done_cv.notify_one();
            }
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        {
            let mut j = self.shared.job.lock().unwrap();
            j.shutdown = true;
            self.shared.wake.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_valid_cpu_info() {
        let info = CpuInfo::detect();
        assert!(!info.arch.is_empty());
        assert!(info.threads >= 1);
    }

    #[test]
    fn thread_pool_runs_repeated_parallel_jobs_correctly() {
        let pool = ThreadPool::new(4);
        let mut buf = vec![0usize; 257];
        for round in 1..=20 {
            let out_ptr = buf.as_mut_ptr() as usize;
            pool.parallel_chunks(buf.len(), 7, |lo, hi| {
                for i in lo..hi {
                    // SAFETY: intervalos [lo..hi) sao disjuntos pelo fetch_add atomico.
                    unsafe {
                        *(out_ptr as *mut usize).add(i) = i + round;
                    }
                }
            });
            for (i, &v) in buf.iter().enumerate() {
                assert_eq!(v, i + round);
            }
        }
    }

    #[test]
    fn thread_pool_handles_single_thread_and_subset() {
        let pool = ThreadPool::new(4);
        let sum = AtomicUsize::new(0);
        pool.parallel(2, |tid, nt| {
            assert_eq!(nt, 2);
            sum.fetch_add(tid + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 3);

        let pool1 = ThreadPool::new(1);
        let hit = AtomicUsize::new(0);
        pool1.parallel_chunks(10, 3, |lo, hi| {
            assert_eq!((lo, hi), (0, 10));
            hit.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hit.load(Ordering::Relaxed), 1);
    }
}
