//! FP32 matrix multiply, for the one contraction that cannot be narrowed.
//!
//! PI0-FAST's SigLIP patch embedding is FP32 in the reference: the projection
//! is the raw `[-1, 1]` pixels against the checkpoint's FP32 patch weights. The
//! rest of the port is BF16, so this is the only FP32 GEMM the model asks for,
//! and it runs on cuBLAS/MUBLAS's f32 path rather than a tile kernel.
//!
//! Nothing here is new device code: the backend already exposes a strided
//! batched f32 GEMM for the vision attention's scores. This wraps it as a plain
//! row-major `A @ W` by reading the three operands as their column-major
//! transposes, which is exact -- the bytes of a row-major `[m, k]` matrix *are*
//! a column-major `[k, m]` one, with the leading dimension naming the row count
//! either way.

use apxinf_core::{DType, Error, Result, Tensor};

use crate::context::MusaContext;
#[cfg(apxinf_musa_available)]
use crate::ffi;
#[cfg(apxinf_musa_available)]
use crate::ffi::mublas::check_mublas;
#[cfg(apxinf_musa_available)]
use crate::kernels::contracts::{checked_i32, tensor_ptr};
#[cfg(not(apxinf_musa_available))]
use crate::kernels::native_unavailable;

/// `out = a @ weight`, all FP32 and row-major: `a` is `[rows, k]`, `weight` is
/// `[k, cols]`, `out` is `[rows, cols]`.
pub fn matmul_f32_into(
    ctx: &MusaContext,
    a: &Tensor,
    weight: &Tensor,
    out: &Tensor,
) -> Result<()> {
    let (rows, k) = require_f32_matrix(ctx, a, "matmul_f32", "a")?;
    let (weight_rows, cols) = require_f32_matrix(ctx, weight, "matmul_f32", "weight")?;
    if weight_rows != k {
        return Err(Error::Other(format!(
            "MUSA matmul_f32 contracts {rows}x{k} with {weight_rows}x{cols}"
        )));
    }
    let out_dims = out.shape().dims();
    if out.dtype() != DType::F32
        || out.device() != apxinf_core::Device::Musa(ctx.device_id())
        || out_dims != [rows, cols]
    {
        return Err(Error::Other(format!(
            "MUSA matmul_f32 expects an F32 [{rows}, {cols}] output, got {} {:?} on {}",
            out.dtype(),
            out_dims,
            out.device()
        )));
    }
    launch(ctx, a, weight, out, rows, cols, k)
}

fn require_f32_matrix(
    ctx: &MusaContext,
    tensor: &Tensor,
    operation: &str,
    name: &str,
) -> Result<(usize, usize)> {
    let dims = tensor.shape().dims();
    let [rows, cols] = dims else {
        return Err(Error::Other(format!(
            "MUSA {operation} {name} expects a 2-D tensor, got {dims:?}"
        )));
    };
    if tensor.dtype() != DType::F32
        || tensor.device() != apxinf_core::Device::Musa(ctx.device_id())
    {
        return Err(Error::Other(format!(
            "MUSA {operation} {name} expects F32 on MUSA{}, got {} on {}",
            ctx.device_id(),
            tensor.dtype(),
            tensor.device()
        )));
    }
    Ok((*rows, *cols))
}

#[cfg(apxinf_musa_available)]
fn launch(
    ctx: &MusaContext,
    a: &Tensor,
    weight: &Tensor,
    out: &Tensor,
    rows: usize,
    cols: usize,
    k: usize,
) -> Result<()> {
    let rows = checked_i32("matmul_f32", "rows", rows)?;
    let cols = checked_i32("matmul_f32", "cols", cols)?;
    let k = checked_i32("matmul_f32", "k", k)?;
    // `W^T @ A^T` in column-major: `weight` (`[k, cols]` row-major) is the
    // column-major `[cols, k]`, `a` (`[rows, k]` row-major) is the column-major
    // `[k, rows]`, and the result is the column-major `[cols, rows]` whose bytes
    // are `out`'s row-major `[rows, cols]`. So the MUBLAS `m` is our `cols`, its
    // `n` is our `rows`, and every leading dimension is the row count of the
    // column-major matrix it belongs to.
    //
    // SAFETY: all three operands are contiguous F32 allocations on this device
    // with the extents checked above and outlive the asynchronous launch.
    unsafe {
        check_mublas(ffi::mublas::apxinf_musa_f32_gemm_batched_colmajor(
            tensor_ptr(weight)?,
            tensor_ptr(a)?,
            tensor_ptr(out)?,
            cols,
            rows,
            k,
            0, // TRANSA: `weight` is already [cols, k] in column-major
            0, // TRANSB: `a` is already [k, rows] in column-major
            cols,
            k,
            cols,
            0,
            0,
            0,
            1,
            1.0,
            ctx.stream().handle(),
        ))
        .map_err(|message| crate::error::musa_error(format!("matmul_f32: {message}")))
    }
}

#[cfg(not(apxinf_musa_available))]
fn launch(
    _ctx: &MusaContext,
    _a: &Tensor,
    _weight: &Tensor,
    _out: &Tensor,
    _rows: usize,
    _cols: usize,
    _k: usize,
) -> Result<()> {
    Err(native_unavailable("gemm::matmul_f32"))
}

#[cfg(all(test, apxinf_musa_available))]
mod tests {
    //! Device tests for the FP32 GEMM seam.
    //!
    //! This is a MUBLAS call, not a hand-written kernel, so the comparison is a
    //! relative-L2 bound against a host sum rather than bit equality: the
    //! accumulation order is MUBLAS's to choose. The gate is far tighter than
    //! the 1%-of-peak used for reductions -- an FP32 GEMM over a handful of
    //! terms must agree to a few ulps -- so a transposed operand or a wrong
    //! leading dimension fails loudly.
    //!
    //! Needs a MUSA device, so they are `#[ignore]`d:
    //! `cargo test -p apxinf-musa --lib -- --ignored --nocapture`.

    use apxinf_core::{DType, Shape};

    use crate::buffer::MusaBuffer;
    use crate::context::MusaContext;
    use crate::kernels::gemm::f32::matmul_f32_into;
    use crate::kernels::test_support::{relative_l2, values};

    fn upload_f32(ctx: &MusaContext, host: &[f32], dims: &[usize]) -> apxinf_core::Tensor {
        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        let buffer = MusaBuffer::alloc_on(ctx, bytes.len()).expect("allocate f32 operand");
        buffer.copy_from_host(&bytes).expect("upload f32 operand");
        buffer
            .as_tensor(Shape::new(dims.to_vec()), DType::F32)
            .expect("view as f32")
    }

    fn read_f32(tensor: &apxinf_core::Tensor) -> Vec<f32> {
        let buffer = MusaBuffer::from_tensor(tensor).expect("device tensor");
        let mut bytes = vec![0u8; tensor.size_in_bytes()];
        buffer.copy_to_host(&mut bytes).expect("read back");
        bytes
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect()
    }

    #[test]
    #[ignore = "needs a MUSA device"]
    fn matmul_f32_contracts_the_last_and_first_axes() {
        let ctx = MusaContext::new(0).expect("MUSA device 0");
        let (rows, k, cols) = (3usize, 7usize, 5usize);
        let a = values(rows * k, 0x0a0a_1234);
        let weight = values(k * cols, 0x0b0b_5678);
        let a_device = upload_f32(&ctx, &a, &[rows, k]);
        let weight_device = upload_f32(&ctx, &weight, &[k, cols]);
        let out_buffer = MusaBuffer::alloc_zeros(rows * cols * 4, ctx.device_id())
            .expect("allocate output");
        let out = out_buffer
            .as_tensor(Shape::new(vec![rows, cols]), DType::F32)
            .expect("view output as f32");

        matmul_f32_into(&ctx, &a_device, &weight_device, &out).expect("native f32 GEMM");
        ctx.stream().synchronize().expect("synchronise");

        let mut expected = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            for col in 0..cols {
                let mut sum = 0.0f32;
                for inner in 0..k {
                    sum += a[row * k + inner] * weight[inner * cols + col];
                }
                expected.push(sum);
            }
        }
        let got = read_f32(&out);
        let error = relative_l2(&got, &expected);
        println!("  matmul_f32 relative L2: {error:.3e}");
        assert!(error <= 1e-5, "relative L2 {error:.3e} > 1e-5");

        let wrong = upload_f32(&ctx, &values(k * cols, 0x0b0b_5678), &[cols, k]);
        assert!(matmul_f32_into(&ctx, &a_device, &wrong, &out).is_err());
    }

    /// Pins the reason π0-FAST's prepared plan runs this GEMM eagerly: muBLAS's
    /// FP32 path rejects stream capture on this stack, and the failure leaves
    /// the stream invalidated. If a future stack starts capturing it, the
    /// assertion below points at the split that can then be collapsed.
    #[test]
    #[ignore = "needs a MUSA device"]
    fn fp32_gemm_is_not_stream_capturable() {
        let ctx = std::sync::Arc::new(MusaContext::new(0).expect("MUSA device 0"));
        let (rows, k, cols) = (512usize, 1152usize, 1152usize);
        let a = upload_f32(&ctx, &values(rows * k, 0x0a0a_1234), &[rows, k]);
        let weight = upload_f32(&ctx, &values(k * cols, 0x0b0b_5678), &[k, cols]);
        let out_buffer =
            MusaBuffer::alloc_zeros(rows * cols * 4, ctx.device_id()).expect("allocate output");
        let out = out_buffer
            .as_tensor(Shape::new(vec![rows, cols]), DType::F32)
            .expect("view output as f32");
        let probe = |ctx: &MusaContext| matmul_f32_into(ctx, &a, &weight, &out);
        probe(&ctx).expect("warm");
        ctx.synchronize().expect("sync");
        match crate::capture(std::sync::Arc::clone(&ctx), || probe(&ctx)) {
            Ok(_) => panic!(
                "FP32 muBLAS GEMM is capturable now; the π0-FAST plan can capture the whole \
                 traversal instead of running the projection eagerly"
            ),
            Err(error) => println!("FP32 GEMM capture rejected as expected: {error}"),
        }
    }
}
