//! Small shared helpers.
use std::sync::LazyLock;

/// Promotes the calling thread to interactive scheduling priority and queries the Performance-core
/// count on Apple Silicon so synchronous MCTS batch work does not straggle on Efficiency cores.
#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::c_int;

    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) -> c_int;
        fn sysctlbyname(
            name: *const u8,
            oldp: *mut u32,
            oldlenp: *mut usize,
            newp: *const u8,
            newlen: usize,
        ) -> c_int;
    }

    pub fn promote_current_thread() {
        // SAFETY: valid macOS QoS class constant for the calling pthread.
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        }
    }

    pub fn fast_cores() -> Option<usize> {
        let mut count: u32 = 0;
        let mut size = size_of::<u32>();
        // SAFETY: null-terminated sysctl key and valid u32 output buffer.
        let rc = unsafe {
            sysctlbyname(c"hw.perflevel0.logicalcpu".as_ptr().cast(), &mut count, &mut size, std::ptr::null(), 0)
        };
        (rc == 0 && count > 0).then_some(count as usize)
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    pub fn promote_current_thread() {}
    pub fn fast_cores() -> Option<usize> {
        None
    }
}

pub use platform::promote_current_thread;

/// Dedicated worker pool sized to the machine's Performance cores so synchronous leaf preparation
/// and policy post-processing never stall waiting on slower Efficiency cores.
pub fn fast_pool() -> &'static rayon::ThreadPool {
    static POOL: LazyLock<rayon::ThreadPool> = LazyLock::new(|| {
        let threads = platform::fast_cores()
            .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
            .unwrap_or(4);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("valkyrie-p{i}"))
            .start_handler(|_| promote_current_thread())
            .build()
            .expect("building worker pool")
    });
    &POOL
}

/// xoshiro256++ generator, enough for self-play randomness without an extra dependency.
#[derive(Clone)]
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed;
        Rng(std::array::from_fn(|_| {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }))
    }
    pub fn from_time() -> Rng {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        Rng::new(t.map_or(1, |d| d.as_nanos() as u64))
    }
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }
    /// Uniform integer in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }
    /// Uniform float in `[0, 1)`.
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let u = 1.0 - self.f64();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * self.f64()).cos()
    }
    /// Gamma(alpha, 1) sample (Marsaglia and Tsang).
    pub fn gamma(&mut self, alpha: f64) -> f64 {
        if alpha < 1.0 {
            let u = 1.0 - self.f64();
            return self.gamma(alpha + 1.0) * u.powf(1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v > 0.0 && (1.0 - self.f64()).ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }
}
