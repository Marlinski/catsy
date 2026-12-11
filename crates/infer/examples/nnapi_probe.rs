//! Can an ordinary process use the phone's NPU (Pixel: Edge TPU) through
//! NNAPI, and how fast is one of Gemma's matrix products there?
//!
//! Builds `y = x · Wᵀ` (FULLY_CONNECTED, 64 tokens × 1536 → 6144) in float32
//! (relaxed to fp16) and in int8, asks each NNAPI device which operations it
//! supports, compiles for that device alone, and times the execution.
//! Compare with `catsy-bench` (CPU i8mm: ~2.8 ms for the same product).

#[cfg(not(target_os = "android"))]
fn main() {
    eprintln!("android only");
}

#[cfg(target_os = "android")]
fn main() {
    android::run();
}

#[cfg(target_os = "android")]
mod android {
    use std::ffi::{CStr, c_char, c_void};
    use std::time::Instant;

    #[repr(C)]
    struct OperandType {
        ty: i32,
        dim_count: u32,
        dims: *const u32,
        scale: f32,
        zero_point: i32,
    }

    const TENSOR_FLOAT32: i32 = 3;
    const TENSOR_INT32: i32 = 4;
    const INT32: i32 = 1;
    const TENSOR_QUANT8_ASYMM: i32 = 5;
    const TENSOR_QUANT8_ASYMM_SIGNED: i32 = 14;
    const FULLY_CONNECTED: i32 = 9;

    type P = *mut c_void;

    struct Nn {
        get_device_count: unsafe extern "C" fn(*mut u32) -> i32,
        get_device: unsafe extern "C" fn(u32, *mut P) -> i32,
        device_name: unsafe extern "C" fn(P, *mut *const c_char) -> i32,
        device_type: unsafe extern "C" fn(P, *mut i32) -> i32,
        device_version: unsafe extern "C" fn(P, *mut *const c_char) -> i32,
        device_level: unsafe extern "C" fn(P, *mut i64) -> i32,
        model_create: unsafe extern "C" fn(*mut P) -> i32,
        model_free: unsafe extern "C" fn(P),
        add_operand: unsafe extern "C" fn(P, *const OperandType) -> i32,
        set_value: unsafe extern "C" fn(P, i32, *const c_void, usize) -> i32,
        add_operation: unsafe extern "C" fn(P, i32, u32, *const u32, u32, *const u32) -> i32,
        identify: unsafe extern "C" fn(P, u32, *const u32, u32, *const u32) -> i32,
        relax: unsafe extern "C" fn(P, bool) -> i32,
        model_finish: unsafe extern "C" fn(P) -> i32,
        supported: unsafe extern "C" fn(P, *const P, u32, *mut bool) -> i32,
        comp_create: unsafe extern "C" fn(P, *const P, u32, *mut P) -> i32,
        comp_pref: unsafe extern "C" fn(P, i32) -> i32,
        comp_finish: unsafe extern "C" fn(P) -> i32,
        comp_free: unsafe extern "C" fn(P),
        exec_create: unsafe extern "C" fn(P, *mut P) -> i32,
        exec_input: unsafe extern "C" fn(P, i32, *const OperandType, *const c_void, usize) -> i32,
        exec_output: unsafe extern "C" fn(P, i32, *const OperandType, *mut c_void, usize) -> i32,
        exec_timing: unsafe extern "C" fn(P, bool) -> i32,
        exec_compute: unsafe extern "C" fn(P) -> i32,
        exec_duration: unsafe extern "C" fn(P, i32, *mut u64) -> i32,
        exec_free: unsafe extern "C" fn(P),
    }

    unsafe fn sym<T: Copy>(lib: *mut c_void, name: &CStr) -> T {
        let p = unsafe { libc::dlsym(lib, name.as_ptr()) };
        assert!(!p.is_null(), "missing {name:?}");
        unsafe { std::mem::transmute_copy(&p) }
    }

    fn load() -> Nn {
        unsafe {
            let lib = libc::dlopen(c"libneuralnetworks.so".as_ptr(), libc::RTLD_NOW);
            assert!(!lib.is_null(), "no libneuralnetworks.so");
            Nn {
                get_device_count: sym(lib, c"ANeuralNetworks_getDeviceCount"),
                get_device: sym(lib, c"ANeuralNetworks_getDevice"),
                device_name: sym(lib, c"ANeuralNetworksDevice_getName"),
                device_type: sym(lib, c"ANeuralNetworksDevice_getType"),
                device_version: sym(lib, c"ANeuralNetworksDevice_getVersion"),
                device_level: sym(lib, c"ANeuralNetworksDevice_getFeatureLevel"),
                model_create: sym(lib, c"ANeuralNetworksModel_create"),
                model_free: sym(lib, c"ANeuralNetworksModel_free"),
                add_operand: sym(lib, c"ANeuralNetworksModel_addOperand"),
                set_value: sym(lib, c"ANeuralNetworksModel_setOperandValue"),
                add_operation: sym(lib, c"ANeuralNetworksModel_addOperation"),
                identify: sym(lib, c"ANeuralNetworksModel_identifyInputsAndOutputs"),
                relax: sym(lib, c"ANeuralNetworksModel_relaxComputationFloat32toFloat16"),
                model_finish: sym(lib, c"ANeuralNetworksModel_finish"),
                supported: sym(lib, c"ANeuralNetworksModel_getSupportedOperationsForDevices"),
                comp_create: sym(lib, c"ANeuralNetworksCompilation_createForDevices"),
                comp_pref: sym(lib, c"ANeuralNetworksCompilation_setPreference"),
                comp_finish: sym(lib, c"ANeuralNetworksCompilation_finish"),
                comp_free: sym(lib, c"ANeuralNetworksCompilation_free"),
                exec_create: sym(lib, c"ANeuralNetworksExecution_create"),
                exec_input: sym(lib, c"ANeuralNetworksExecution_setInput"),
                exec_output: sym(lib, c"ANeuralNetworksExecution_setOutput"),
                exec_timing: sym(lib, c"ANeuralNetworksExecution_setMeasureTiming"),
                exec_compute: sym(lib, c"ANeuralNetworksExecution_compute"),
                exec_duration: sym(lib, c"ANeuralNetworksExecution_getDuration"),
                exec_free: sym(lib, c"ANeuralNetworksExecution_free"),
            }
        }
    }

    fn cstr(p: *const c_char) -> String {
        if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
    }

    fn env(n: &str, d: u32) -> u32 {
        std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
    }
    static mut M: u32 = 64;
    static mut K: u32 = 1536;
    static mut N: u32 = 6144;
    /// Products chained in one model (x → FC → FC … with square layers), to
    /// separate per-call overhead from compute.
    static mut DEPTH: u32 = 1;

    /// Buffers that must outlive the model (NNAPI keeps pointers to large constants).
    struct Built {
        model: P,
        _w: Vec<u8>,
        _b: Vec<u8>,
        in_bytes: usize,
        out_bytes: usize,
    }

    fn build(nn: &Nn, quant: Option<i32>) -> Built {
        unsafe {
            let (m, k, n, depth) = (M, K, N, DEPTH);
            let mut model: P = std::ptr::null_mut();
            assert_eq!((nn.model_create)(&mut model), 0);
            let (ty, esz, sx, sw) = match quant {
                Some(t) => (t, 1usize, 0.05f32, 0.01f32),
                None => (TENSOR_FLOAT32, 4usize, 0.0, 0.0),
            };
            let zp = if quant == Some(TENSOR_QUANT8_ASYMM) { 128 } else { 0 };
            let mut next = 0u32;
            let mut add = |t: &OperandType| {
                assert_eq!((nn.add_operand)(model, t), 0);
                next += 1;
                next - 1
            };
            let din = [m, k];
            let t_in = OperandType { ty, dim_count: 2, dims: din.as_ptr(), scale: sx, zero_point: zp };
            let input = add(&t_in);
            let act_t = OperandType { ty: INT32, dim_count: 0, dims: std::ptr::null(), scale: 0.0, zero_point: 0 };
            let act = add(&act_t);
            let zero: i32 = 0;
            assert_eq!((nn.set_value)(model, act as i32, (&zero as *const i32).cast(), 4), 0);
            let mut bufs = vec![];
            let mut cur = input;
            let mut cur_k = k;
            for _ in 0..depth {
                let dw = [n, cur_k];
                let db = [n];
                let dout = [m, n];
                let t_w = OperandType { ty, dim_count: 2, dims: dw.as_ptr(), scale: sw, zero_point: zp };
                let t_b = OperandType { ty: if quant.is_some() { TENSOR_INT32 } else { TENSOR_FLOAT32 }, dim_count: 1, dims: db.as_ptr(), scale: sx * sw, zero_point: 0 };
                let t_out = OperandType { ty, dim_count: 2, dims: dout.as_ptr(), scale: if quant.is_some() { sx } else { 0.0 }, zero_point: zp };
                let (wi, bi, oi) = (add(&t_w), add(&t_b), add(&t_out));
                let mut w = vec![0u8; (n * cur_k) as usize * esz];
                if esz == 1 {
                    for (i, b) in w.iter_mut().enumerate() {
                        *b = ((i * 7 % 23) as i32 - 11 + zp) as u8;
                    }
                } else {
                    for (i, c) in w.chunks_mut(4).enumerate() {
                        c.copy_from_slice(&((((i * 7) % 23) as f32 - 11.0) / 100.0).to_le_bytes());
                    }
                }
                let b = vec![0u8; n as usize * 4];
                assert_eq!((nn.set_value)(model, wi as i32, w.as_ptr().cast(), w.len()), 0);
                assert_eq!((nn.set_value)(model, bi as i32, b.as_ptr().cast(), b.len()), 0);
                let ins = [cur, wi, bi, act];
                let outs = [oi];
                assert_eq!((nn.add_operation)(model, FULLY_CONNECTED, 4, ins.as_ptr(), 1, outs.as_ptr()), 0);
                bufs.push(w);
                bufs.push(b);
                cur = oi;
                cur_k = n;
            }
            let mi = [input];
            let mo = [cur];
            assert_eq!((nn.identify)(model, 1, mi.as_ptr(), 1, mo.as_ptr()), 0);
            if quant.is_none() {
                (nn.relax)(model, true);
            }
            assert_eq!((nn.model_finish)(model), 0);
            let flat: Vec<u8> = vec![];
            std::mem::forget(bufs); // must outlive every execution; this is a probe
            Built { model, _w: flat, _b: vec![], in_bytes: (m * k) as usize * esz, out_bytes: (m * n) as usize * esz }
        }
    }

    fn try_device(nn: &Nn, dev: P, name: &str, label: &str, quant: Option<i32>) {
        unsafe {
            let built = build(nn, quant);
            let mut ok = [false];
            let r = (nn.supported)(built.model, &dev, 1, ok.as_mut_ptr());
            print!("  {label:<14} supported={} ", if r == 0 { ok[0].to_string() } else { format!("err {r}") });
            if r != 0 || !ok[0] {
                println!();
                (nn.model_free)(built.model);
                return;
            }
            let mut comp: P = std::ptr::null_mut();
            let r = (nn.comp_create)(built.model, &dev, 1, &mut comp);
            (nn.comp_pref)(comp, 1); // sustained speed
            let t = Instant::now();
            let r2 = if r == 0 { (nn.comp_finish)(comp) } else { r };
            if r2 != 0 {
                println!("compile failed ({r2})");
                (nn.model_free)(built.model);
                return;
            }
            print!("compiled in {} ms; ", t.elapsed().as_millis());
            let input = vec![1u8; built.in_bytes];
            let mut out = vec![0u8; built.out_bytes];
            let mut best_wall = f64::MAX;
            let mut best_hw = u64::MAX;
            for _ in 0..20 {
                let mut ex: P = std::ptr::null_mut();
                assert_eq!((nn.exec_create)(comp, &mut ex), 0);
                (nn.exec_timing)(ex, true);
                (nn.exec_input)(ex, 0, std::ptr::null(), input.as_ptr().cast(), input.len());
                (nn.exec_output)(ex, 0, std::ptr::null(), out.as_mut_ptr().cast(), out.len());
                let t = Instant::now();
                let r = (nn.exec_compute)(ex);
                let wall = t.elapsed().as_secs_f64() * 1e3;
                if r != 0 {
                    println!("execute failed ({r})");
                    (nn.exec_free)(ex);
                    break;
                }
                let mut d = u64::MAX;
                (nn.exec_duration)(ex, 1, &mut d); // on hardware
                best_hw = best_hw.min(d);
                best_wall = best_wall.min(wall);
                (nn.exec_free)(ex);
            }
            let gmac = (M as f64 * N as f64 * (K as f64 + (DEPTH - 1) as f64 * N as f64)) / (best_wall * 1e6);
            let hw = if best_hw == u64::MAX { "n/a".into() } else { format!("{:.3} ms", best_hw as f64 / 1e6) };
            println!("best {best_wall:.3} ms wall ({gmac:.0} GMAC/s), on-device {hw}  [{name}]");
            (nn.comp_free)(comp);
            (nn.model_free)(built.model);
        }
    }

    pub fn run() {
        let nn = load();
        unsafe {
            M = env("M", 64);
            K = env("K", 1536);
            N = env("N", 6144);
            DEPTH = env("DEPTH", 1);
            let mut n = 0;
            (nn.get_device_count)(&mut n);
            let (m, k, nn_, d) = (M, K, N, DEPTH);
            println!("FC {m}x{k} -> {nn_}, depth {d}");
            for i in 0..n {
                let mut dev: P = std::ptr::null_mut();
                (nn.get_device)(i, &mut dev);
                let (mut name, mut ver, mut ty, mut lvl) = (std::ptr::null(), std::ptr::null(), 0i32, 0i64);
                (nn.device_name)(dev, &mut name);
                (nn.device_version)(dev, &mut ver);
                (nn.device_type)(dev, &mut ty);
                (nn.device_level)(dev, &mut lvl);
                let name = cstr(name);
                let kind = ["unknown", "other", "cpu", "gpu", "accelerator"].get(ty as usize).copied().unwrap_or("?");
                println!("device {i}: {name} ({kind}, version {}, feature level {lvl})", cstr(ver));
                if !name.contains("edgetpu") {
                    continue;
                }
                if std::env::var_os("FP").is_some() {
                    try_device(&nn, dev, &name, "fp32→fp16", None);
                }
                try_device(&nn, dev, &name, "int8", Some(TENSOR_QUANT8_ASYMM_SIGNED));
            }
        }
    }
}
