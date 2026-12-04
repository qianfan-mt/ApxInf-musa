//! Native-BF16 π0-FAST transformer-layer execution on MUSA.
//!
//! This is `pi0fast::bf16_executor` retargeted at `apxinf-musa`'s operator
//! surface. The layer math, the fusion points and the allocation pattern are the
//! CUDA runtime's; what changes is that each operator is one of this backend's
//! names — `rms_norm`/`layer_norm` instead of `NormArgs::kind`,
//! `bias_residual_*_norm` instead of `fused_add_norm`, `bias_residual` with no
//! bias instead of `residual_add` — and that the two FP32 pieces of the SigLIP
//! patch embedding go through this backend's FP32 seams (`gemm::matmul_f32`,
//! `embedding::add_position_f32_bf16`) rather than cuBLAS.

use super::backend::{ops, Context};
use apxinf_core::{DType, Error, Result, Shape, Tensor};

use super::{
    Bf16DeviceLanguageLayer, Bf16DeviceVisionBlock, Pi0FastLanguageConfig, VisionPatchEmbeddingF32,
};

pub struct Bf16LanguageLayerOutput {
    pub hidden: Tensor,
    pub key: Tensor,
    pub value: Tensor,
}

pub(super) fn plain_gemm(ctx: &Context, input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let a = input.shape().dims();
    let b = weight.shape().dims();
    if a.len() != 2 || b.len() != 2 || a[1] != b[0] {
        return Err(Error::Other(format!(
            "PI0-FAST GEMM shape mismatch: {a:?} @ {b:?}"
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1]]), DType::BF16)?;
    ops::gemm(ctx, ops::GemmArgs::new(input, weight, &mut output))?;
    Ok(output)
}

fn bias_activation(
    ctx: &Context,
    input: &Tensor,
    bias: Option<&Tensor>,
    activation: ops::PointwiseActivation,
) -> Result<Tensor> {
    let mut output = ctx.allocate_output(input.shape().clone(), input.dtype())?;
    let mut args =
        ops::PointwiseArgs::new(ops::PointwiseSemantic::BiasActivation, input, &mut output);
    args.bias = bias;
    args.activation = activation;
    ops::pointwise(ctx, args)?;
    Ok(output)
}

fn geglu(ctx: &Context, gate_up: &Tensor) -> Result<Tensor> {
    let dims = gate_up.shape().dims();
    if dims.len() != 2 || dims[1] % 2 != 0 {
        return Err(Error::Other(
            "PI0-FAST GeGLU requires [rows,2*cols] input".into(),
        ));
    }
    let mut output =
        ctx.allocate_output(Shape::new(vec![dims[0], dims[1] / 2]), gate_up.dtype())?;
    let args = ops::PointwiseArgs::new(ops::PointwiseSemantic::Geglu, gate_up, &mut output);
    ops::pointwise(ctx, args)?;
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn split_qkv_rope(
    ctx: &Context,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let tokens =
        qkv.shape().dims().first().copied().ok_or_else(|| {
            Error::Other("PI0-FAST packed QKV must have a token dimension".into())
        })?;
    let mut query =
        ctx.allocate_output(Shape::new(vec![tokens, q_heads, head_dim]), qkv.dtype())?;
    let kv_shape = Shape::new(vec![tokens, kv_heads, head_dim]);
    let mut key = ctx.allocate_output(kv_shape.clone(), qkv.dtype())?;
    let mut value = ctx.allocate_output(kv_shape, qkv.dtype())?;
    ops::rope(
        ctx,
        ops::RopeArgs {
            semantic: ops::RopeSemantic::SplitQkvRope,
            qkv,
            bias,
            q: &mut query,
            k: &mut key,
            v: &mut value,
            q_heads,
            kv_heads,
            head_dim,
            theta,
            position_offset,
            kv_output_offset: 0,
        },
    )?;
    Ok((query, key, value))
}

#[allow(clippy::too_many_arguments)]
fn split_qkv_rope_into_cache(
    ctx: &Context,
    qkv: &Tensor,
    bias: Option<&Tensor>,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    theta: f32,
    position_offset: usize,
    key_cache: &Tensor,
    value_cache: &Tensor,
    output_offset: usize,
) -> Result<Tensor> {
    let tokens =
        qkv.shape().dims().first().copied().ok_or_else(|| {
            Error::Other("PI0-FAST packed QKV must have a token dimension".into())
        })?;
    let mut query =
        ctx.allocate_output(Shape::new(vec![tokens, q_heads, head_dim]), qkv.dtype())?;
    let mut key = key_cache.clone();
    let mut value = value_cache.clone();
    ops::rope(
        ctx,
        ops::RopeArgs {
            semantic: ops::RopeSemantic::SplitQkvRope,
            qkv,
            bias,
            q: &mut query,
            k: &mut key,
            v: &mut value,
            q_heads,
            kv_heads,
            head_dim,
            theta,
            position_offset,
            kv_output_offset: output_offset,
        },
    )?;
    Ok(query)
}

fn geglu_gemm(ctx: &Context, input: &Tensor, packed_weight: &Tensor) -> Result<Tensor> {
    let a = input.shape().dims();
    let b = packed_weight.shape().dims();
    if a.len() != 2 || b.len() != 2 || a[1] != b[0] || b[1] % 2 != 0 {
        return Err(Error::Other(format!(
            "PI0-FAST GeGLU GEMM shape mismatch: {a:?} @ {b:?}"
        )));
    }
    let mut output = ctx.allocate_output(Shape::new(vec![a[0], b[1] / 2]), DType::BF16)?;
    let gemm = ops::GemmArgs::new(input, packed_weight, &mut output);
    ops::gemm_geglu(ctx, ops::GemmGegluArgs::new(gemm))?;
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
pub fn language_layer_bf16(
    ctx: &Context,
    config: Pi0FastLanguageConfig,
    weights: &Bf16DeviceLanguageLayer,
    input: &Tensor,
    position_offset: usize,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<Bf16LanguageLayerOutput> {
    let mut normalized = ctx.allocate_output(input.shape().clone(), input.dtype())?;
    ops::rms_norm(
        ctx,
        ops::RmsNormArgs::new(input, &weights.input_norm_scale, &mut normalized, rms_eps),
    )?;
    let qkv = plain_gemm(ctx, &normalized, &weights.qkv.weight)?;
    let (query, key, value) = split_qkv_rope(
        ctx,
        &qkv,
        weights.qkv.bias.as_ref(),
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        rope_theta,
        position_offset,
    )?;
    let tokens = input.shape().dims()[0];
    let attention = super::attention_mqa(ctx, &query, &key, &value, tokens)?
        .reshape(vec![tokens, config.num_heads * config.head_dim])?;
    let projected = plain_gemm(ctx, &attention, &weights.output.weight)?;
    let mut residual = ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
    ops::bias_residual_rms_norm(
        ctx,
        ops::BiasResidualRmsNormArgs::new(
            &projected,
            weights.output.bias.as_ref(),
            input,
            &weights.post_attention_norm_scale,
            &mut residual,
            &mut normalized,
            rms_eps,
        ),
    )?;
    let activated = geglu_gemm(ctx, &normalized, &weights.gate_up.weight)?;
    let projected = plain_gemm(ctx, &activated, &weights.down.weight)?;
    let mut hidden = ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
    ops::bias_residual(
        ctx,
        ops::BiasResidualArgs::new(
            &projected,
            weights.down.bias.as_ref(),
            &residual,
            &mut hidden,
        ),
    )?;
    Ok(Bf16LanguageLayerOutput {
        hidden,
        key: key.reshape(vec![tokens, config.head_dim])?,
        value: value.reshape(vec![tokens, config.head_dim])?,
    })
}

/// SigLIP patch embedding: FP32 projection, FP32 bias/position add, BF16 output.
///
/// PaliGemma's `SiglipVisionEmbeddings` upcasts the pixels to the projection
/// dtype, convolves in FP32, adds the learned position embedding in FP32, and
/// only then lets `SiglipVisionTransformer` cast into the BF16 encoder. Keeping
/// that split matters numerically: doing the projection in BF16 changes the
/// autoregressive action tokens. On this backend the projection is one muBLAS
/// FP32 GEMM and the epilogue one custom kernel.
pub fn vision_patch_projection_f32(
    ctx: &Context,
    weights: &VisionPatchEmbeddingF32,
    patches: &Tensor,
) -> Result<Tensor> {
    let dims = patches.shape().dims();
    let weight_dims = weights.weight.shape().dims();
    if dims.len() != 2 || weight_dims.len() != 2 || dims[1] != weight_dims[0] {
        return Err(Error::Other(format!(
            "PI0-FAST FP32 patch GEMM shape mismatch: {dims:?} @ {weight_dims:?}"
        )));
    }
    let projection = ctx.allocate_output(Shape::new(vec![dims[0], weight_dims[1]]), DType::F32)?;
    ops::matmul_f32(ctx, patches, &weights.weight, &projection)?;
    Ok(projection)
}

/// The FP32 position/bias epilogue, separate from the muBLAS GEMM above.
///
/// The split exists because muBLAS's FP32 GEMM is not stream-capturable on this
/// stack, so a caller that wants to capture a region has to end it before this
/// kernel -- which is also why the pair stays two functions rather than one.
pub fn vision_patch_position_f32_bf16(
    ctx: &Context,
    weights: &VisionPatchEmbeddingF32,
    projection: &Tensor,
    patches_per_view: usize,
) -> Result<Tensor> {
    ops::add_position_f32_bf16(
        ctx,
        projection,
        weights.bias.as_ref(),
        &weights.position,
        patches_per_view,
    )
}

pub fn vision_patch_embed_f32_bf16(
    ctx: &Context,
    weights: &VisionPatchEmbeddingF32,
    patches: &Tensor,
    patches_per_view: usize,
) -> Result<Tensor> {
    let projection = vision_patch_projection_f32(ctx, weights, patches)?;
    vision_patch_position_f32_bf16(ctx, weights, &projection, patches_per_view)
}

#[allow(clippy::too_many_arguments)]
pub fn vision_layer_bf16(
    ctx: &Context,
    weights: &Bf16DeviceVisionBlock,
    input: &Tensor,
    patches_per_view: usize,
    heads: usize,
    head_dim: usize,
    layer_norm_eps: f32,
) -> Result<Tensor> {
    let mut normalized = ctx.allocate_output(input.shape().clone(), input.dtype())?;
    ops::layer_norm(
        ctx,
        ops::LayerNormArgs::new(
            input,
            &weights.norm1.weight,
            &weights.norm1.bias,
            &mut normalized,
            layer_norm_eps,
        ),
    )?;
    let qkv = plain_gemm(ctx, &normalized, &weights.qkv.weight)?;
    let qkv = super::split_qkv_bias(ctx, &qkv, weights.qkv.bias.as_ref(), heads, head_dim)?;
    let attention = super::attention_mha(ctx, &qkv.q, &qkv.k, &qkv.v, patches_per_view)?
        .reshape(vec![input.shape().dims()[0], heads * head_dim])?;
    let projection = plain_gemm(ctx, &attention, &weights.output.weight)?;
    let mut hidden = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    ops::bias_residual_layer_norm(
        ctx,
        ops::BiasResidualLayerNormArgs::new(
            &projection,
            weights.output.bias.as_ref(),
            input,
            &weights.norm2.weight,
            &weights.norm2.bias,
            &mut hidden,
            &mut normalized,
            layer_norm_eps,
        ),
    )?;
    let activation = plain_gemm(ctx, &normalized, &weights.fc1.weight)?;
    let activation = bias_activation(
        ctx,
        &activation,
        weights.fc1.bias.as_ref(),
        ops::PointwiseActivation::Gelu,
    )?;
    let projection = plain_gemm(ctx, &activation, &weights.fc2.weight)?;
    let mut output = ctx.allocate_output(projection.shape().clone(), DType::BF16)?;
    ops::bias_residual(
        ctx,
        ops::BiasResidualArgs::new(
            &projection,
            weights.fc2.bias.as_ref(),
            &hidden,
            &mut output,
        ),
    )?;
    Ok(output)
}

/// One cached (single-token) language layer.
///
/// Same norms, RoPE, fused residual paths and `gelu(gate) * up` epilogue as the
/// prefill layer; the only difference is that K/V land in the persistent cache
/// instead of a fresh buffer. Keeping the GeGLU as a matmul followed by
/// `pointwise::geglu` instead of the fused epilogue costs a few tens of
/// kilobytes of traffic at one token, against a hundred megabytes of weights.
#[allow(clippy::too_many_arguments)]
pub fn language_layer_cached_decode_bf16(
    ctx: &Context,
    config: Pi0FastLanguageConfig,
    weights: &Bf16DeviceLanguageLayer,
    input: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    position_offset: usize,
    rms_eps: f32,
    rope_theta: f32,
) -> Result<Tensor> {
    let tokens = input.shape().dims()[0];
    let mut normalized = ctx.allocate_output(input.shape().clone(), input.dtype())?;
    ops::rms_norm(
        ctx,
        ops::RmsNormArgs::new(input, &weights.input_norm_scale, &mut normalized, rms_eps),
    )?;
    let qkv = plain_gemm(ctx, &normalized, &weights.qkv.weight)?;
    let q = split_qkv_rope_into_cache(
        ctx,
        &qkv,
        weights.qkv.bias.as_ref(),
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        rope_theta,
        position_offset,
        key_cache,
        value_cache,
        position_offset,
    )?;
    let attention =
        super::attention_mqa(ctx, &q, key_cache, value_cache, position_offset + tokens)?
            .reshape(vec![tokens, config.num_heads * config.head_dim])?;
    let projected = plain_gemm(ctx, &attention, &weights.output.weight)?;
    let mut residual = ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
    let mut normalized = ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
    ops::bias_residual_rms_norm(
        ctx,
        ops::BiasResidualRmsNormArgs::new(
            &projected,
            weights.output.bias.as_ref(),
            input,
            &weights.post_attention_norm_scale,
            &mut residual,
            &mut normalized,
            rms_eps,
        ),
    )?;
    let gate_up = plain_gemm(ctx, &normalized, &weights.gate_up.weight)?;
    let activated = geglu(ctx, &gate_up)?;
    let projected = plain_gemm(ctx, &activated, &weights.down.weight)?;
    let mut hidden = ctx.allocate_output(projected.shape().clone(), DType::BF16)?;
    ops::bias_residual(
        ctx,
        ops::BiasResidualArgs::new(
            &projected,
            weights.down.bias.as_ref(),
            &residual,
            &mut hidden,
        ),
    )?;
    Ok(hidden)
}
