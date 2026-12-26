/// PTX assembly for the AdamW optimizer kernel.
///
/// Elementwise: 1 thread per parameter. Each thread updates one (param, m, v) triple.
/// A step that overflows in f32 is computed again in f64, and a result outside the range of
/// f32 is stored as the nearest finite f32, as in `adamw_step_scalar`. The caller checks the
/// hyperparameters and the gradients, and computes `bc1` and `bc2`.
pub fn adamw_step_ptx() -> &'static str {
    r#".version 8.5
.target sm_90
.address_size 64

// AdamW kernel: 1 thread per parameter.
// Params: params_ptr, grads_ptr, m_ptr, v_ptr, lr, beta1, beta2, eps, wd, bc1, bc2, n
.visible .entry adamw_kernel(
    .param .u64 params_ptr,
    .param .u64 grads_ptr,
    .param .u64 m_ptr,
    .param .u64 v_ptr,
    .param .f32 lr,
    .param .f32 beta1,
    .param .f32 beta2,
    .param .f32 eps,
    .param .f32 wd,
    .param .f32 bc1,
    .param .f32 bc2,
    .param .u32 n
)
{
    .reg .u32 %tid, %ntid, %ctaid, %idx, %n;
    .reg .u64 %p_base, %g_base, %m_base, %v_base, %off;
    .reg .f32 %p, %g, %mi, %vi, %lr, %b1, %b2, %eps, %wd, %bc1, %bc2;
    .reg .f32 %one_minus_b1, %one_minus_b2, %g_sq;
    .reg .f32 %new_m, %new_v, %m_hat, %v_hat, %sqrt_v, %denom;
    .reg .f32 %adaptive, %decay, %update, %delta, %new_p;
    .reg .f32 %k_one;
    .reg .pred %pred, %ok, %ok_v, %ok_p;
    .reg .f64 %dp, %dg, %dm, %dv, %db, %dc, %dt, %dn, %max, %min;

    mov.u32 %tid, %tid.x;
    mov.u32 %ntid, %ntid.x;
    mov.u32 %ctaid, %ctaid.x;
    mad.lo.u32 %idx, %ctaid, %ntid, %tid;
    ld.param.u32 %n, [n];
    setp.ge.u32 %pred, %idx, %n;
    @%pred bra DONE;

    ld.param.u64 %p_base, [params_ptr];
    ld.param.u64 %g_base, [grads_ptr];
    ld.param.u64 %m_base, [m_ptr];
    ld.param.u64 %v_base, [v_ptr];
    ld.param.f32 %lr, [lr];
    ld.param.f32 %b1, [beta1];
    ld.param.f32 %b2, [beta2];
    ld.param.f32 %eps, [eps];
    ld.param.f32 %wd, [wd];
    ld.param.f32 %bc1, [bc1];
    ld.param.f32 %bc2, [bc2];

    mov.f32 %k_one, 0f3F800000;
    sub.f32 %one_minus_b1, %k_one, %b1;
    sub.f32 %one_minus_b2, %k_one, %b2;

    mul.wide.u32 %off, %idx, 4;

    // Load param, grad, m, v
    add.u64 %p_base, %p_base, %off;
    add.u64 %g_base, %g_base, %off;
    add.u64 %m_base, %m_base, %off;
    add.u64 %v_base, %v_base, %off;

    ld.global.f32 %p, [%p_base];
    ld.global.f32 %g, [%g_base];
    ld.global.f32 %mi, [%m_base];
    ld.global.f32 %vi, [%v_base];

    // m = beta1*m + (1-beta1)*g
    mul.f32 %new_m, %b1, %mi;
    fma.rn.f32 %new_m, %one_minus_b1, %g, %new_m;

    // v = beta2*v + (1-beta2)*g^2
    mul.f32 %g_sq, %g, %g;
    mul.f32 %new_v, %b2, %vi;
    fma.rn.f32 %new_v, %one_minus_b2, %g_sq, %new_v;

    // Bias correction
    mul.f32 %m_hat, %new_m, %bc1;
    mul.f32 %v_hat, %new_v, %bc2;

    // param -= lr * (m_hat / (sqrt(v_hat) + eps) + wd * param)
    sqrt.approx.f32 %sqrt_v, %v_hat;
    add.f32 %denom, %sqrt_v, %eps;
    div.approx.f32 %adaptive, %m_hat, %denom;
    fma.rn.f32 %update, %wd, %p, %adaptive;
    mul.f32 %delta, %lr, %update;
    sub.f32 %new_p, %p, %delta;

    // An overflow leaves one of these three infinite or NaN
    testp.finite.f32 %ok, %m_hat;
    testp.finite.f32 %ok_v, %v_hat;
    testp.finite.f32 %ok_p, %new_p;
    and.pred %ok, %ok, %ok_v;
    and.pred %ok, %ok, %ok_p;
    @%ok bra STORE;

    // The same step in f64, clamped to the range of f32
    mov.f64 %max, 0d47EFFFFFE0000000;
    mov.f64 %min, 0dC7EFFFFFE0000000;
    cvt.f64.f32 %dp, %p;
    cvt.f64.f32 %dg, %g;
    cvt.f64.f32 %dm, %mi;
    cvt.f64.f32 %dv, %vi;

    // m
    mov.f64 %dc, 0d3FF0000000000000;
    cvt.f64.f32 %db, %b1;
    mul.f64 %dm, %db, %dm;
    sub.f64 %dc, %dc, %db;
    mul.f64 %dt, %dc, %dg;
    add.f64 %dm, %dm, %dt;
    min.f64 %dn, %dm, %max;
    max.f64 %dn, %dn, %min;
    cvt.rn.f32.f64 %new_m, %dn;

    // v
    mov.f64 %dc, 0d3FF0000000000000;
    cvt.f64.f32 %db, %b2;
    mul.f64 %dv, %db, %dv;
    sub.f64 %dc, %dc, %db;
    mul.f64 %dt, %dc, %dg;
    mul.f64 %dt, %dt, %dg;
    add.f64 %dv, %dv, %dt;
    min.f64 %dn, %dv, %max;
    cvt.rn.f32.f64 %new_v, %dn;

    // m_hat / (sqrt(v_hat) + eps)
    cvt.f64.f32 %db, %bc1;
    mul.f64 %dm, %dm, %db;
    cvt.f64.f32 %db, %bc2;
    mul.f64 %dv, %dv, %db;
    sqrt.rn.f64 %dv, %dv;
    cvt.f64.f32 %db, %eps;
    add.f64 %dv, %dv, %db;
    div.rn.f64 %dm, %dm, %dv;

    // param
    cvt.f64.f32 %db, %wd;
    mul.f64 %dt, %db, %dp;
    add.f64 %dm, %dm, %dt;
    cvt.f64.f32 %db, %lr;
    mul.f64 %dm, %db, %dm;
    sub.f64 %dp, %dp, %dm;
    min.f64 %dn, %dp, %max;
    max.f64 %dn, %dn, %min;
    cvt.rn.f32.f64 %new_p, %dn;

STORE:
    st.global.f32 [%m_base], %new_m;
    st.global.f32 [%v_base], %new_v;
    st.global.f32 [%p_base], %new_p;

DONE:
    ret;
}
"#
}
