//! Zero-dependency #![no_std] WASM core exporting Iron Atoms A1, A2, A4 with zero-trust memory validation.
#![no_std]
#![allow(clippy::too_many_arguments)]

mod arena;
mod atom1;
mod atom2;
mod atom4;
mod math;

use core::cell::UnsafeCell;
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicUsize, Ordering};

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    #[cfg(target_arch = "wasm32")]
    core::arch::wasm32::unreachable();
    #[cfg(not(target_arch = "wasm32"))]
    loop {}
}

pub const ABI_VERSION: u32 = 0x0001_0000;
pub const IO_CAP: usize = 2 * 1024 * 1024; // 2 MiB host I/O arena (0 bytes in .wasm binary)
pub const SCRATCH_CAP: usize = 4 * 1024 * 1024; // 4 MiB internal compute scratch (0 bytes in .wasm binary)

pub const OK: i32 = 0;
pub const ERR_INVALID_PTR: i32 = -1;
pub const ERR_OOM: i32 = -2;
pub const ERR_INVALID_ARG: i32 = -3;
pub const ERR_NAN_INF: i32 = -4;
pub const ERR_OVERFLOW: i32 = -5;
pub const ERR_DIM_LIMIT: i32 = -6;
pub const ERR_ALIASING: i32 = -7;

#[repr(C, align(16))]
struct AlignedArena<const N: usize> {
    data: UnsafeCell<[u8; N]>,
}

unsafe impl<const N: usize> Sync for AlignedArena<N> {}

static IO_ARENA: AlignedArena<IO_CAP> = AlignedArena {
    data: UnsafeCell::new([0u8; IO_CAP]),
};
static SCRATCH_ARENA: AlignedArena<SCRATCH_CAP> = AlignedArena {
    data: UnsafeCell::new([0u8; SCRATCH_CAP]),
};
static IO_POS: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn io_bounds() -> (usize, usize) {
    let base = IO_ARENA.data.get() as usize;
    (base, base + IO_CAP)
}

#[inline]
fn get_scratch_slice() -> &'static mut [u8] {
    unsafe { &mut *SCRATCH_ARENA.data.get() }
}

#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
}

#[inline]
fn validate_span(ptr: u32, count: usize, elem_size: usize, align: usize) -> Result<Span, i32> {
    if count == 0 {
        return Ok(Span { start: 0, end: 0 });
    }
    if ptr == 0 {
        return Err(ERR_INVALID_PTR);
    }
    let start = ptr as usize;
    if (start & (align - 1)) != 0 {
        return Err(ERR_INVALID_PTR);
    }
    let bytes = count.checked_mul(elem_size).ok_or(ERR_OVERFLOW)?;
    let end = start.checked_add(bytes).ok_or(ERR_OVERFLOW)?;
    let (io_base, io_end) = io_bounds();
    if start < io_base || end > io_end {
        return Err(ERR_INVALID_PTR);
    }
    Ok(Span { start, end })
}

#[inline]
fn spans_overlap(a: Span, b: Span) -> bool {
    a.end > a.start && b.end > b.start && a.start < b.end && b.start < a.end
}

fn check_no_aliasing(inputs: &[Span], outputs: &[Span]) -> Result<(), i32> {
    for i in 0..outputs.len() {
        let o = outputs[i];
        if o.end == o.start {
            continue;
        }
        for &inp in inputs {
            if spans_overlap(o, inp) {
                return Err(ERR_ALIASING);
            }
        }
        for j in (i + 1)..outputs.len() {
            if spans_overlap(o, outputs[j]) {
                return Err(ERR_ALIASING);
            }
        }
    }
    Ok(())
}

unsafe fn slice_in<T>(ptr: u32, count: i32) -> Result<(&'static [T], Span), i32> {
    if count < 0 {
        return Err(ERR_INVALID_ARG);
    }
    let cnt = count as usize;
    let span = validate_span(ptr, cnt, core::mem::size_of::<T>(), core::mem::align_of::<T>())?;
    if cnt == 0 {
        return Ok((&[], span));
    }
    Ok((core::slice::from_raw_parts(span.start as *const T, cnt), span))
}

unsafe fn slice_out<T>(ptr: u32, count: i32) -> Result<(&'static mut [T], Span), i32> {
    if count < 0 {
        return Err(ERR_INVALID_ARG);
    }
    let cnt = count as usize;
    let span = validate_span(ptr, cnt, core::mem::size_of::<T>(), core::mem::align_of::<T>())?;
    if cnt == 0 {
        return Ok((&mut [], span));
    }
    Ok((core::slice::from_raw_parts_mut(span.start as *mut T, cnt), span))
}

// ============================================================================
// Memory & ABI Exports
// ============================================================================

#[no_mangle]
pub extern "C" fn wasm_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn wasm_io_ptr() -> u32 {
    IO_ARENA.data.get() as u32
}

#[no_mangle]
pub extern "C" fn wasm_io_cap() -> u32 {
    IO_CAP as u32
}

#[no_mangle]
pub extern "C" fn wasm_scratch_cap() -> u32 {
    SCRATCH_CAP as u32
}

#[no_mangle]
pub extern "C" fn wasm_used_bytes() -> u32 {
    IO_POS.load(Ordering::Relaxed) as u32
}

#[no_mangle]
pub extern "C" fn wasm_reset() {
    let used = IO_POS.swap(0, Ordering::Relaxed).min(IO_CAP);
    if used > 0 {
        // Zero previously allocated host I/O prefix to prevent cross-request data leaks.
        unsafe {
            core::ptr::write_bytes(IO_ARENA.data.get() as *mut u8, 0, used);
        }
    }
}

#[no_mangle]
pub extern "C" fn wasm_alloc(byte_len: u32, align: u32) -> u32 {
    if byte_len == 0 || !align.is_power_of_two() || align > 4096 {
        return 0;
    }
    let (io_base, _) = io_bounds();
    let pos = IO_POS.load(Ordering::Relaxed);
    let cur_addr = match io_base.checked_add(pos) {
        Some(v) => v,
        None => return 0,
    };
    let mask = (align as usize) - 1;
    let aligned_addr = match cur_addr.checked_add(mask) {
        Some(v) => v & !mask,
        None => return 0,
    };
    let new_off = match aligned_addr.checked_sub(io_base) {
        Some(v) => v,
        None => return 0,
    };
    let end_off = match new_off.checked_add(byte_len as usize) {
        Some(v) => v,
        None => return 0,
    };
    if end_off > IO_CAP {
        return 0;
    }
    IO_POS.store(end_off, Ordering::Relaxed);
    aligned_addr as u32
}

// ============================================================================
// WASM-A1 Exports
// ============================================================================

#[no_mangle]
pub extern "C" fn a1_bisect_cliffs(
    fn_kind: i32,
    fn_params_ptr: u32,
    fn_params_len: i32,
    lo: f64,
    hi: f64,
    tol: f64,
    coarse_probes: i32,
    max_cliffs: i32,
    jump_ratio: f64,
    kink_ratio: f64,
    optimize: i32,
    out_summary_ptr: u32,
    out_cliffs_ptr: u32,
    out_cliffs_cap: i32,
) -> i32 {
    let (params, sp_params) = match unsafe { slice_in::<f64>(fn_params_ptr, fn_params_len) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_sum, sp_sum) = match unsafe { slice_out::<f64>(out_summary_ptr, 5) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    if out_cliffs_cap < 0 || out_cliffs_cap > 64 {
        return ERR_INVALID_ARG;
    }
    let cliffs_f64_len = (out_cliffs_cap as i32) * 8;
    let (out_cliffs, sp_cliffs) = match unsafe { slice_out::<f64>(out_cliffs_ptr, cliffs_f64_len) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    if let Err(e) = check_no_aliasing(&[sp_params], &[sp_sum, sp_cliffs]) {
        return e;
    }
    atom1::bisect_cliffs(
        fn_kind,
        params,
        lo,
        hi,
        tol,
        coarse_probes,
        max_cliffs,
        jump_ratio,
        kink_ratio,
        optimize != 0,
        out_sum,
        out_cliffs,
        get_scratch_slice(),
    )
}

#[no_mangle]
pub extern "C" fn a1_dispatch_neg_price(
    prices_ptr: u32,
    n: i32,
    power_kw: f64,
    battery_kwh: f64,
    min_run_slots: i32,
    fee_per_kwh: f64,
    slot_hours: f64,
    price_scale: f64,
    compute_rev_per_kwh: f64,
    startup_cost: f64,
    discharge_eff: f64,
    max_soc_steps: i32,
    out_summary_ptr: u32,
    out_schedule_ptr: u32,
) -> i32 {
    let (prices, sp_prices) = match unsafe { slice_in::<f64>(prices_ptr, n) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_sum, sp_sum) = match unsafe { slice_out::<f64>(out_summary_ptr, 16) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_sched, sp_sched) = match unsafe { slice_out::<u8>(out_schedule_ptr, n) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    if let Err(e) = check_no_aliasing(&[sp_prices], &[sp_sum, sp_sched]) {
        return e;
    }
    atom1::dispatch_neg_price(
        prices,
        power_kw,
        battery_kwh,
        min_run_slots,
        fee_per_kwh,
        slot_hours,
        price_scale,
        compute_rev_per_kwh,
        startup_cost,
        discharge_eff,
        max_soc_steps,
        out_sum,
        out_sched,
        get_scratch_slice(),
    )
}

// ============================================================================
// WASM-A2 Exports
// ============================================================================

#[no_mangle]
pub extern "C" fn a2_audit_policy_fsm(
    n_states: i32,
    n_alpha: i32,
    n_outputs: i32,
    initial_state: i32,
    trans_next_ptr: u32,
    trans_out_ptr: u32,
    act_flags_ptr: u32,
    out_flags_ptr: u32,
    spend_weights_ptr: u32,
    out_summary_ptr: u32,
    out_violations_ptr: u32,
    out_violations_cap: i32,
    out_witnesses_ptr: u32,
    out_witnesses_cap: i32,
    out_witness_used_ptr: u32,
) -> i32 {
    if n_states <= 0 || n_alpha <= 0 || n_outputs <= 0 || out_violations_cap < 0 || out_witnesses_cap < 0 {
        return ERR_INVALID_ARG;
    }
    let trans_cnt = match n_states.checked_mul(n_alpha) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };
    let viol_i32_cnt = match out_violations_cap.checked_mul(10) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };

    let (t_next, sp_tn) = match unsafe { slice_in::<u32>(trans_next_ptr, trans_cnt) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (t_out, sp_to) = match unsafe { slice_in::<u32>(trans_out_ptr, trans_cnt) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (a_flags, sp_af) = match unsafe { slice_in::<u8>(act_flags_ptr, n_alpha) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (o_flags, sp_of) = match unsafe { slice_in::<u8>(out_flags_ptr, n_outputs) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (s_weights, sp_sw) = match unsafe { slice_in::<f64>(spend_weights_ptr, n_outputs) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_sum, sp_sum) = match unsafe { slice_out::<i32>(out_summary_ptr, 8) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_viol, sp_viol) = match unsafe { slice_out::<i32>(out_violations_ptr, viol_i32_cnt) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_wit, sp_wit) = match unsafe { slice_out::<u32>(out_witnesses_ptr, out_witnesses_cap) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_wu, sp_wu) = match unsafe { slice_out::<i32>(out_witness_used_ptr, 1) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    if let Err(e) = check_no_aliasing(
        &[sp_tn, sp_to, sp_af, sp_of, sp_sw],
        &[sp_sum, sp_viol, sp_wit, sp_wu],
    ) {
        return e;
    }

    atom2::audit_policy_fsm(
        n_states,
        n_alpha,
        n_outputs,
        initial_state,
        t_next,
        t_out,
        a_flags,
        o_flags,
        s_weights,
        out_sum,
        out_viol,
        out_wit,
        out_wu,
        get_scratch_slice(),
    )
}

// ============================================================================
// WASM-A4 Exports
// ============================================================================

#[no_mangle]
pub extern "C" fn a4_eprocess_regime_break(
    series_ptr: u32,
    n: i32,
    alpha: f64,
    baseline_window: i32,
    tau: f64,
    min_gap: i32,
    use_known: i32,
    known_mu: f64,
    known_sigma: f64,
    out_summary_ptr: u32,
    out_breaks_ptr: u32,
    out_breaks_cap: i32,
    out_segments_ptr: u32,
    out_segments_cap: i32,
) -> i32 {
    if out_breaks_cap < 0 || out_segments_cap < 0 {
        return ERR_INVALID_ARG;
    }
    let seg_f64_cnt = match out_segments_cap.checked_mul(5) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };
    let (series, sp_ser) = match unsafe { slice_in::<f64>(series_ptr, n) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_sum, sp_sum) = match unsafe { slice_out::<f64>(out_summary_ptr, 9) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_brk, sp_brk) = match unsafe { slice_out::<i32>(out_breaks_ptr, out_breaks_cap) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_seg, sp_seg) = match unsafe { slice_out::<f64>(out_segments_ptr, seg_f64_cnt) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    if let Err(e) = check_no_aliasing(&[sp_ser], &[sp_sum, sp_brk, sp_seg]) {
        return e;
    }

    atom4::eprocess_regime_break(
        series,
        alpha,
        baseline_window,
        tau,
        min_gap,
        use_known != 0,
        known_mu,
        known_sigma,
        out_sum,
        out_brk,
        out_seg,
    )
}

#[no_mangle]
pub extern "C" fn a4_evt_contagion_shield(
    losses_ptr: u32,
    m_assets: i32,
    n_obs: i32,
    threshold_q: f64,
    alpha: f64,
    contagion_boost: f64,
    hedge_budget: f64,
    out_summary_ptr: u32,
    out_assets_ptr: u32,
    out_dep_ptr: u32,
) -> i32 {
    if m_assets <= 0 || n_obs <= 0 {
        return ERR_INVALID_ARG;
    }
    let total_losses = match m_assets.checked_mul(n_obs) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };
    let assets_len = match m_assets.checked_mul(9) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };
    let dep_len = match m_assets.checked_mul(m_assets) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };

    let (losses, sp_loss) = match unsafe { slice_in::<f64>(losses_ptr, total_losses) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_sum, sp_sum) = match unsafe { slice_out::<f64>(out_summary_ptr, 5) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_assets, sp_assets) = match unsafe { slice_out::<f64>(out_assets_ptr, assets_len) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    let (out_dep, sp_dep) = match unsafe { slice_out::<f64>(out_dep_ptr, dep_len) } {
        Ok(v) => v,
        Err(e) => return e,
    };
    if let Err(e) = check_no_aliasing(&[sp_loss], &[sp_sum, sp_assets, sp_dep]) {
        return e;
    }

    atom4::evt_contagion_shield(
        losses,
        m_assets,
        n_obs,
        threshold_q,
        alpha,
        contagion_boost,
        hedge_budget,
        out_sum,
        out_assets,
        out_dep,
        get_scratch_slice(),
    )
}
