//! Deteccao de hardware CPU (arquitetura, threads e recursos SIMD) e pool persistente de threads
//! com escalonamento dinamico (work-stealing por `AtomicUsize` para CPUs hibridas P+E cores).

#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Condvar, Mutex};
#[cfg(not(target_arch = "wasm32"))]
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
        #[cfg(target_arch = "wasm32")]
        let threads = 1;
        #[cfg(not(target_arch = "wasm32"))]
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

#[cfg(target_arch = "wasm32")]
pub struct ThreadPool;

#[cfg(target_arch = "wasm32")]
impl ThreadPool {
    pub fn new(_num_threads: usize) -> Self {
        Self
    }

    pub fn num_threads(&self) -> usize {
        1
    }

    pub fn parallel<F>(&self, _max_workers: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        f(0, 1);
    }

    pub fn parallel_chunks<F>(&self, total: usize, _chunk: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total > 0 {
            f(0, total);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
const WORKER_SPINS: u32 = 1024;
#[cfg(not(target_arch = "wasm32"))]
const MAIN_SPINS: u32 = 2048;

/// Estado compartilhado lock-free no caminho quente (spin-then-park) entre a thread chamadora
/// e os workers persistentes. Em trabalho ocioso estaciona em `Condvar` (0% CPU).
#[cfg(not(target_arch = "wasm32"))]
struct Shared {
    active: AtomicUsize,
    func: AtomicUsize,
    call: AtomicPtr<()>,
    shutdown: AtomicBool,
    gen: AtomicU64,
    done: AtomicUsize,
    sleeping: AtomicUsize,
    park_lock: Mutex<()>,
    wake: Condvar,
    main_waiting: AtomicBool,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

/// Pool persistente de threads (zero deps, zero spawn por chamada, spin-then-park entre camadas).
/// A thread chamadora executa o indice `0`; `num_threads - 1` workers executam `1..num_threads`.
#[cfg(not(target_arch = "wasm32"))]
pub struct ThreadPool {
    num_threads: usize,
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    dispatch_lock: Mutex<()>,
}

#[cfg(not(target_arch = "wasm32"))]
fn noop(_: usize, _: usize, _: usize) {}

#[cfg(not(target_arch = "wasm32"))]
impl ThreadPool {
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let shared = Arc::new(Shared {
            active: AtomicUsize::new(0),
            func: AtomicUsize::new(0),
            call: AtomicPtr::new(noop as *mut ()),
            shutdown: AtomicBool::new(false),
            gen: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            park_lock: Mutex::new(()),
            wake: Condvar::new(),
            main_waiting: AtomicBool::new(false),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(num_threads - 1);
        let total_workers = num_threads - 1;
        for tid in 1..num_threads {
            let sh = Arc::clone(&shared);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("atlantico-w{tid}"))
                    .spawn(move || worker_loop(tid, total_workers, &sh))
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
    /// Nao faz alocacao de heap nem cria threads; no caminho quente evita mutex/syscall.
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
        let workers = self.num_threads - 1;
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.active.store(active, Ordering::Relaxed);
        self.shared
            .func
            .store((&f as *const F) as usize, Ordering::Relaxed);
        self.shared
            .call
            .store(trampoline::<F> as *mut (), Ordering::Relaxed);
        let next_gen = self.shared.gen.load(Ordering::Relaxed).wrapping_add(1);
        // SeqCst sincroniza com `sleeping.fetch_add(1, SeqCst)` para impedir lost wakeup.
        self.shared.gen.store(next_gen, Ordering::SeqCst);
        if self.shared.sleeping.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.park_lock.lock().unwrap();
            self.shared.wake.notify_all();
        }

        f(0, active);

        let mut spins = 0u32;
        while self.shared.done.load(Ordering::Acquire) < workers {
            if spins < MAIN_SPINS {
                std::hint::spin_loop();
                spins += 1;
            } else {
                self.shared.main_waiting.store(true, Ordering::SeqCst);
                let g = self.shared.done_lock.lock().unwrap();
                if self.shared.done.load(Ordering::SeqCst) < workers {
                    drop(self.shared.done_cv.wait(g).unwrap());
                }
                self.shared.main_waiting.store(false, Ordering::Relaxed);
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

#[cfg(not(target_arch = "wasm32"))]
fn worker_loop(tid: usize, total_workers: usize, sh: &Shared) {
    let mut last_gen = 0u64;
    loop {
        let mut spins = 0u32;
        let gen = loop {
            let g = sh.gen.load(Ordering::Acquire);
            if g != last_gen {
                break g;
            }
            if sh.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < WORKER_SPINS {
                std::hint::spin_loop();
                spins += 1;
            } else {
                sh.sleeping.fetch_add(1, Ordering::SeqCst);
                let mut guard = sh.park_lock.lock().unwrap();
                let found = loop {
                    let g2 = sh.gen.load(Ordering::Acquire);
                    if g2 != last_gen {
                        break Some(g2);
                    }
                    if sh.shutdown.load(Ordering::Acquire) {
                        break None;
                    }
                    guard = sh.wake.wait(guard).unwrap();
                };
                drop(guard);
                sh.sleeping.fetch_sub(1, Ordering::Relaxed);
                match found {
                    Some(g2) => break g2,
                    None => return,
                }
            }
        };
        last_gen = gen;

        let active = sh.active.load(Ordering::Relaxed);
        if tid < active {
            let func = sh.func.load(Ordering::Relaxed);
            let call_ptr = sh.call.load(Ordering::Relaxed);
            // SAFETY: `call_ptr` foi gravado com `trampoline::<F> as *mut ()` antes do `gen.store`.
            let call: fn(usize, usize, usize) = unsafe { std::mem::transmute(call_ptr) };
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                call(func, tid, active);
            }));
        }
        // Todos os workers (mesmo `tid >= active`) sinalizam conclusao para garantir que
        // nenhum worker leia `active`/`func`/`call` da geracao anterior na proxima chamada.
        let prev = sh.done.fetch_add(1, Ordering::SeqCst);
        if prev + 1 == total_workers && sh.main_waiting.load(Ordering::SeqCst) {
            let _g = sh.done_lock.lock().unwrap();
            sh.done_cv.notify_one();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.shared.park_lock.lock().unwrap();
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

    #[test]
    fn thread_pool_spin_and_park_transitions_are_race_free() {
        let pool = ThreadPool::new(4);
        for round in 0..200 {
            let max_w = if round % 3 == 0 { 2 } else { 4 };
            let sum = AtomicUsize::new(0);
            pool.parallel(max_w, |tid, nt| {
                assert_eq!(nt, max_w);
                sum.fetch_add(tid + 1, Ordering::Relaxed);
            });
            let want = max_w * (max_w + 1) / 2;
            assert_eq!(sum.load(Ordering::Relaxed), want, "round={round}");
            // Forca transicao spin -> park -> wake periodicamente
            if round % 50 == 49 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }
}
