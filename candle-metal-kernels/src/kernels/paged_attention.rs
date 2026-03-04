// Paged Attention for vLLM-style KV cache management

use crate::utils::EncoderProvider;
use crate::{
    Buffer, ComputeCommandEncoder, Device, EncoderParam, Kernels, MetalKernelError, Source,
};
use objc2_metal::MTLSize;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum PagedAttnDType {
    BF16,
    F16,
    F32,
}

#[repr(C)]
#[derive(Debug)]
struct PagedAttnParams {
    batch_size: i32,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    block_size: i32,
    max_num_blocks: i32,
    scale: f32,
    softcapping: f32,
}

/// Paged attention for decode (1 query token per sequence)
#[allow(clippy::too_many_arguments)]
pub fn call_paged_attention_decode(
    device: &Device,
    encoder_provider: impl EncoderProvider,
    kernels: &Kernels,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_tables: &Buffer,
    seq_lens: &Buffer,
    output: &Buffer,
    batch_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    max_blocks_per_seq: usize,
    scale: f32,
    itype: PagedAttnDType,
) -> Result<(), MetalKernelError> {
    let params = PagedAttnParams {
        batch_size: batch_size as i32,
        num_heads: num_heads as i32,
        num_kv_heads: num_kv_heads as i32,
        head_dim: head_dim as i32,
        block_size: block_size as i32,
        max_num_blocks: max_blocks_per_seq as i32,
        scale,
        softcapping: 1.0,
    };

    let itype_str = match itype {
        PagedAttnDType::BF16 => "bfloat16",
        PagedAttnDType::F16 => "float16",
        PagedAttnDType::F32 => "float32",
    };

    let kernel_name = format!("paged_attention_decode_{}_hd{}", itype_str, head_dim);
    let pipeline = kernels.load_pipeline(device, Source::PagedAttention, &kernel_name)?;

    let encoder = encoder_provider.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    // Bind buffers
    encoder.set_bytes(0, std::mem::size_of::<PagedAttnParams>(), &params as *const _ as *const _);
    encoder.set_buffer(1, q, 0);
    encoder.set_buffer(2, k_cache, 0);
    encoder.set_buffer(3, v_cache, 0);
    encoder.set_buffer(4, block_tables, 0);
    encoder.set_buffer(5, seq_lens, 0);
    encoder.set_buffer(6, output, 0);

    let grid_size = MTLSize {
        width: batch_size as u64,
        height: num_heads as u64,
        depth: 1,
    };

    let thread_group_size = MTLSize {
        width: 32,
        height: 1,
        depth: 1,
    };

    encoder.dispatch_thread_groups(grid_size, thread_group_size);
    Ok(())
}

/// Paged attention for prefill (multiple query tokens)
#[allow(clippy::too_many_arguments)]
pub fn call_paged_attention_prefill(
    device: &Device,
    encoder_provider: impl EncoderProvider,
    kernels: &Kernels,
    q: &Buffer,
    k_cache: &Buffer,
    v_cache: &Buffer,
    block_tables: &Buffer,
    seq_lens: &Buffer,
    q_starts: &Buffer,
    output: &Buffer,
    batch_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    max_blocks_per_seq: usize,
    scale: f32,
    itype: PagedAttnDType,
) -> Result<(), MetalKernelError> {
    let params = PagedAttnParams {
        batch_size: batch_size as i32,
        num_heads: num_heads as i32,
        num_kv_heads: num_kv_heads as i32,
        head_dim: head_dim as i32,
        block_size: block_size as i32,
        max_num_blocks: max_blocks_per_seq as i32,
        scale,
        softcapping: 1.0,
    };

    let itype_str = match itype {
        PagedAttnDType::BF16 => "bfloat16",
        PagedAttnDType::F16 => "float16",
        PagedAttnDType::F32 => "float32",
    };

    let kernel_name = format!("paged_attention_prefill_{}_hd{}", itype_str, head_dim);
    let pipeline = kernels.load_pipeline(device, Source::PagedAttention, &kernel_name)?;

    let encoder = encoder_provider.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    encoder.set_bytes(0, std::mem::size_of::<PagedAttnParams>(), &params as *const _ as *const _);
    encoder.set_buffer(1, q, 0);
    encoder.set_buffer(2, k_cache, 0);
    encoder.set_buffer(3, v_cache, 0);
    encoder.set_buffer(4, block_tables, 0);
    encoder.set_buffer(5, seq_lens, 0);
    encoder.set_buffer(6, output, 0);
    encoder.set_buffer(7, q_starts, 0);

    let grid_size = MTLSize {
        width: batch_size as u64,
        height: (num_heads * 32) as u64,
        depth: 1,
    };

    let thread_group_size = MTLSize {
        width: 32,
        height: 4,
        depth: 1,
    };

    encoder.dispatch_thread_groups(grid_size, thread_group_size);
    Ok(())
}
