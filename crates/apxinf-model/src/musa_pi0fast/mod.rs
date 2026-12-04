//! Physical Intelligence π0-FAST on MUSA.
//!
//! π0-FAST shares the PaliGemma backbone (SigLIP So400m/14 vision + Gemma-2B
//! text) with π0.5 but replaces flow-matching action generation with
//! autoregressive FAST action-token decoding: the same LM head emits discrete
//! action tokens that a FAST tokenizer maps back to continuous actions.
//!
//! This is the MUSA port. As with `musa_pi05`, the model keeps its own
//! architecture code instead of reaching across the backend boundary into
//! `pi0fast`: the config, checkpoint layout and host weight packing are
//! backend-neutral and are carried here, while the executor, the scratch
//! allocator and the VLA runtime are written against `apxinf-musa`'s operator
//! contracts. The math, the fusion points, the decode loop and the prompt
//! layout are the CUDA runtime's; see `pi0fast` for the derivation and
//! `doc/musa-backend.md` for why the seams look the way they do.
//!
//! Two pieces of the model are FP32 in the reference and stay FP32 here, both
//! on the SigLIP patch embedding: the projection itself (`gemm::matmul_f32`,
//! one muBLAS FP32 GEMM) and its bias/position epilogue
//! (`embedding::add_position_f32_bf16`). Everything else is BF16.

mod backend;
mod bf16_executor;
mod bf16_runtime;
mod bf16_weights;
mod config;
mod device_weights;
mod static_bf16_weights;
mod vla_runtime;
mod weights;

pub use bf16_executor::{
    language_layer_bf16, language_layer_cached_decode_bf16, vision_layer_bf16,
    vision_patch_embed_f32_bf16, Bf16LanguageLayerOutput,
};
pub use bf16_runtime::Pi0FastBf16Runtime;
pub use bf16_weights::{bf16_to_device, f32_to_device, Bf16LinearWeights};
pub use config::{Pi0FastConfig, Pi0FastLanguageConfig, Pi0FastPerformanceProfile};
pub use static_bf16_weights::{
    Bf16DeviceLanguageLayer, Bf16DeviceLayerNorm, Bf16DeviceVisionBlock,
    StaticBf16Pi0FastWeights, VisionPatchEmbeddingF32,
};
pub use vla_runtime::{load, Pi0FastVlaRuntime};
pub use weights::{LinearWeights, Pi0FastWeights};

/// Device table mapping each pruned LM-head column back to a global token id.
///
/// The decode loop, the tied embedding lookup and the caller's `stop_token` all
/// speak global token ids, so the argmax kernel writes through this table
/// instead of handing back a local column index.
pub(super) fn action_head_remap(
    config: &Pi0FastConfig,
    ctx: &backend::Context,
) -> apxinf_core::Result<apxinf_core::Tensor> {
    let columns = config.action_head_columns()?;
    let bytes: Vec<u8> = columns
        .iter()
        .flat_map(|column| (*column as u32).to_ne_bytes())
        .collect();
    let buffer = backend::DeviceBuffer::alloc(bytes.len(), ctx.device_id())
        .map_err(apxinf_core::Error::Other)?;
    buffer
        .copy_from_host(&bytes)
        .map_err(apxinf_core::Error::Other)?;
    buffer
        .as_tensor(
            apxinf_core::Shape::new(vec![columns.len()]),
            apxinf_core::DType::I32,
        )
        .map_err(apxinf_core::Error::Other)
}

fn attention_rank3(tensor: &apxinf_core::Tensor, what: &str) -> apxinf_core::Result<[usize; 3]> {
    let shape = tensor.shape().dims();
    if shape.len() != 3 || shape.contains(&0) {
        return Err(apxinf_core::Error::Other(format!(
            "PI0-FAST {what} requires non-empty [tokens,heads,head_dim] storage"
        )));
    }
    Ok([shape[0], shape[1], shape[2]])
}

fn attention_mqa_kv_shape(
    tensor: &apxinf_core::Tensor,
    what: &str,
) -> apxinf_core::Result<[usize; 3]> {
    let shape = tensor.shape().dims();
    match shape {
        [tokens, head_dim] if *tokens != 0 && *head_dim != 0 => Ok([*tokens, 1, *head_dim]),
        [tokens, heads, head_dim] if *tokens != 0 && *heads != 0 && *head_dim != 0 => {
            Ok([*tokens, *heads, *head_dim])
        }
        _ => Err(apxinf_core::Error::Other(format!(
            "PI0-FAST {what} requires non-empty [tokens,head_dim] or [tokens,heads,head_dim] storage"
        ))),
    }
}

/// A view of the first `valid_rows` of a KV cache.
///
/// PI0-FAST reserves the decode cache at full sequence capacity and fills it one
/// token at a time, while MUSA's attention reads exactly the rows it is handed.
/// Narrowing the buffer is what keeps the two consistent: `reserve_prefix`
/// deliberately leaves the tail holding whatever the arena had, so handing the
/// whole capacity to attention would attend over garbage. This is a view, not a
/// copy -- the decode step runs once per token and nothing here should move the
/// cache.
fn cache_rows(
    tensor: &apxinf_core::Tensor,
    valid_rows: usize,
    head_dim: usize,
    what: &str,
) -> apxinf_core::Result<apxinf_core::Tensor> {
    let bytes = valid_rows
        .checked_mul(head_dim)
        .and_then(|elements| elements.checked_mul(apxinf_core::DType::BF16.size_in_bytes()))
        .ok_or_else(|| apxinf_core::Error::Other(format!("PI0-FAST {what} view overflow")))?;
    let buffer = backend::DeviceBuffer::from_tensor(tensor).map_err(apxinf_core::Error::Other)?;
    let view = buffer
        .view(0, bytes)
        .map_err(apxinf_core::Error::Other)?;
    view.as_tensor(
        apxinf_core::Shape::new(vec![valid_rows, head_dim]),
        apxinf_core::DType::BF16,
    )
    .map_err(apxinf_core::Error::Other)
}

pub(super) struct AttentionQkv {
    pub q: apxinf_core::Tensor,
    pub k: apxinf_core::Tensor,
    pub v: apxinf_core::Tensor,
}

pub(super) fn split_qkv_bias(
    ctx: &backend::Context,
    qkv: &apxinf_core::Tensor,
    bias: Option<&apxinf_core::Tensor>,
    heads: usize,
    head_dim: usize,
) -> apxinf_core::Result<AttentionQkv> {
    let dims = qkv.shape().dims();
    if dims.len() != 2
        || dims[0] == 0
        || heads == 0
        || head_dim == 0
        || dims[1] != 3 * heads * head_dim
    {
        return Err(apxinf_core::Error::Other(
            "PI0-FAST packed QKV split shape mismatch".into(),
        ));
    }
    let shape = apxinf_core::Shape::new(vec![dims[0], heads, head_dim]);
    let mut q = ctx.allocate_output(shape.clone(), qkv.dtype())?;
    let mut k = ctx.allocate_output(shape.clone(), qkv.dtype())?;
    let mut v = ctx.allocate_output(shape, qkv.dtype())?;
    backend::ops::rope(
        ctx,
        backend::ops::RopeArgs {
            semantic: backend::ops::RopeSemantic::SplitQkvBias,
            qkv,
            bias,
            q: &mut q,
            k: &mut k,
            v: &mut v,
            q_heads: heads,
            kv_heads: heads,
            head_dim,
            theta: 0.0,
            position_offset: 0,
            kv_output_offset: 0,
        },
    )?;
    Ok(AttentionQkv { q, k, v })
}

/// MQA over a KV cache that may be longer than the valid prefix.
///
/// The CUDA runtime passes `valid_key_tokens` to `kv_cache_attention`; MUSA's
/// attention derives the key extent from the tensor it is given, so the same
/// call is expressed by narrowing the cache to the valid rows first.
pub(super) fn attention_mqa(
    ctx: &backend::Context,
    query: &apxinf_core::Tensor,
    key: &apxinf_core::Tensor,
    value: &apxinf_core::Tensor,
    valid_key_tokens: usize,
) -> apxinf_core::Result<apxinf_core::Tensor> {
    let [query_tokens, query_heads, head_dim] = attention_rank3(query, "MQA query")?;
    let [key_capacity, kv_heads, key_head_dim] = attention_mqa_kv_shape(key, "MQA key")?;
    if value.shape() != key.shape()
        || query.dtype() != apxinf_core::DType::BF16
        || key.dtype() != query.dtype()
        || value.dtype() != query.dtype()
        || kv_heads != 1
        || query_heads % kv_heads != 0
        || key_head_dim != head_dim
        || valid_key_tokens == 0
        || valid_key_tokens > key_capacity
    {
        return Err(apxinf_core::Error::Other(
            "PI0-FAST MQA contract mismatch".into(),
        ));
    }
    let key = cache_rows(key, valid_key_tokens, head_dim, "MQA key")?
        .reshape(vec![1, valid_key_tokens, 1, head_dim])?;
    let value = cache_rows(value, valid_key_tokens, head_dim, "MQA value")?
        .reshape(vec![1, valid_key_tokens, 1, head_dim])?;
    let query = query.reshape(vec![1, query_tokens, query_heads, head_dim])?;
    let mut output = ctx.allocate_output(
        apxinf_core::Shape::new(vec![1, query_tokens, query_heads, head_dim]),
        apxinf_core::DType::BF16,
    )?;
    let args = backend::ops::AttentionArgs::new(&query, &key, &value, &mut output);
    backend::ops::attention(ctx, args)?;
    output.reshape(vec![query_tokens, query_heads, head_dim])
}

pub(super) fn attention_mha(
    ctx: &backend::Context,
    query: &apxinf_core::Tensor,
    key: &apxinf_core::Tensor,
    value: &apxinf_core::Tensor,
    tokens_per_batch: usize,
) -> apxinf_core::Result<apxinf_core::Tensor> {
    let [tokens, heads, head_dim] = attention_rank3(query, "MHA query")?;
    if key.shape() != query.shape()
        || value.shape() != query.shape()
        || query.dtype() != apxinf_core::DType::BF16
        || key.dtype() != query.dtype()
        || value.dtype() != query.dtype()
        || tokens_per_batch == 0
        || tokens % tokens_per_batch != 0
    {
        return Err(apxinf_core::Error::Other(
            "PI0-FAST MHA contract mismatch".into(),
        ));
    }
    let batches = tokens / tokens_per_batch;
    let query = query.reshape(vec![batches, tokens_per_batch, heads, head_dim])?;
    let key = key.reshape(vec![batches, tokens_per_batch, heads, head_dim])?;
    let value = value.reshape(vec![batches, tokens_per_batch, heads, head_dim])?;
    let mut output = ctx.allocate_output(query.shape().clone(), apxinf_core::DType::BF16)?;
    let args = backend::ops::AttentionArgs::new(&query, &key, &value, &mut output);
    backend::ops::attention(ctx, args)?;
    output.reshape(vec![tokens, heads, head_dim])
}
