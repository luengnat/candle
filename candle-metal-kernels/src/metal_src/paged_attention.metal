// Paged Attention for vLLM-style KV cache management
// Based on vLLM's paged attention with block-based KV storage
//
// Key concepts:
// - KV cache is stored in blocks (fixed size, e.g., 16 tokens per block)
// - block_tables maps sequence positions to physical block indices
// - Supports variable sequence lengths with shared prefix caching

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// Constants for kernel configuration
constant constexpr int BLOCK_SIZE = 16;        // tokens per block
constant constexpr int HEAD_DIM = 128;         // typical head dimension
constant constexpr int MAX_SEQ_LEN = 4096;     // max sequence length
constant constexpr float NEG_INF = -1e20f;

// Paged attention parameters struct (must match Rust side)
struct PagedAttnParams {
    int32_t batch_size;      // number of sequences in batch
    int32_t num_heads;       // number of query heads
    int32_t num_kv_heads;    // number of KV heads (for GQA)
    int32_t head_dim;        // dimension per head
    int32_t block_size;      // tokens per block
    int32_t max_num_blocks;  // max blocks per sequence
    float scale;             // attention scale (1/sqrt(head_dim))
    float softcapping;       // logit softcap (1.0 = disabled)
};

// Block table entry - maps logical block to physical block
// block_tables[seq_id][logical_block_idx] = physical_block_idx

/// Paged attention kernel for decode (single query token per sequence)
/// Each threadgroup processes one (batch, head) pair
///
/// Q shape: [batch, num_heads, 1, head_dim]
/// K cache shape: [num_blocks, block_size, num_kv_heads, head_dim]
/// V cache shape: [num_blocks, block_size, num_kv_heads, head_dim]
/// Output shape: [batch, num_heads, 1, head_dim]
kernel void paged_attention_decode(
    device const PagedAttnParams& params [[buffer(0)]],
    device const float* q [[buffer(1)]],              // [batch, num_heads, head_dim]
    device const float* k_cache [[buffer(2)]],        // [num_blocks, block_size, num_kv_heads, head_dim]
    device const float* v_cache [[buffer(3)]],        // [num_blocks, block_size, num_kv_heads, head_dim]
    device const int32_t* block_tables [[buffer(4)]], // [batch, max_blocks_per_seq]
    device const int32_t* seq_lens [[buffer(5)]],     // [batch] - actual sequence lengths
    device float* output [[buffer(6)]],               // [batch, num_heads, head_dim]
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint simd_group_size [[threads_per_simdgroup]]
) {
    const int batch_idx = tid.x;
    const int head_idx = tid.y;
    const int kv_head_idx = head_idx / (params.num_heads / params.num_kv_heads);  // GQA mapping

    const int seq_len = seq_lens[batch_idx];
    if (seq_len == 0) return;

    const int head_dim = params.head_dim;
    const int block_size = params.block_size;

    // Each thread handles a portion of head_dim
    const int thread_idx = lid.x;
    const int threads_per_group = simd_group_size * 32;  // typical SIMD width

    // Threadgroup memory for reduction
    threadgroup float shared_qk[MAX_SEQ_LEN];
    threadgroup float shared_weights[MAX_SEQ_LEN];
    threadgroup float shared_max;
    threadgroup float shared_sum;

    // Load query vector (each thread loads part of head_dim)
    const int q_offset = batch_idx * params.num_heads * head_dim + head_idx * head_dim;
    thread float q_local[4] = {0, 0, 0, 0};  // each thread loads 4 elements

    for (int i = 0; i < 4 && (thread_idx * 4 + i) < head_dim; i++) {
        q_local[i] = q[q_offset + thread_idx * 4 + i];
    }

    // Iterate over KV blocks
    float max_score = NEG_INF;
    int num_valid_tokens = 0;

    for (int block_idx = 0; block_idx < (seq_len + block_size - 1) / block_size; block_idx++) {
        const int physical_block = block_tables[batch_idx * params.max_num_blocks + block_idx];
        if (physical_block < 0) continue;  // invalid block

        const int tokens_in_block = min(block_size, seq_len - block_idx * block_size);

        for (int token_offset = 0; token_offset < tokens_in_block; token_offset++) {
            const int kv_pos = block_idx * block_size + token_offset;
            if (kv_pos >= seq_len) break;

            // Compute Q·K for this position
            const int k_offset = physical_block * block_size * params.num_kv_heads * head_dim
                               + token_offset * params.num_kv_heads * head_dim
                               + kv_head_idx * head_dim;

            float qk = 0.0f;
            for (int i = 0; i < 4 && (thread_idx * 4 + i) < head_dim; i++) {
                qk += q_local[i] * k_cache[k_offset + thread_idx * 4 + i];
            }

            // SIMD reduction for QK
            qk = simd_sum(qk);
            qk *= params.scale;

            if (params.softcapping != 1.0f) {
                qk = tanh(qk / params.softcapping) * params.softcapping;
            }

            if (thread_idx == 0) {
                shared_qk[num_valid_tokens] = qk;
                max_score = max(max_score, qk);
            }
            num_valid_tokens++;
        }
    }

    // Reduce max across threadgroup
    if (thread_idx == 0) {
        shared_max = max_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float global_max = shared_max;

    // Compute softmax weights
    float sum_weights = 0.0f;
    for (int i = 0; i < num_valid_tokens; i++) {
        if (thread_idx == 0) {
            float weight = exp(shared_qk[i] - global_max);
            shared_weights[i] = weight;
            sum_weights += weight;
        }
    }

    if (thread_idx == 0) {
        shared_sum = sum_weights;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_sum = 1.0f / shared_sum;

    // Weighted sum of V
    thread float out_local[4] = {0, 0, 0, 0};
    int token_idx = 0;

    for (int block_idx = 0; block_idx < (seq_len + block_size - 1) / block_size; block_idx++) {
        const int physical_block = block_tables[batch_idx * params.max_num_blocks + block_idx];
        if (physical_block < 0) continue;

        const int tokens_in_block = min(block_size, seq_len - block_idx * block_size);

        for (int token_offset = 0; token_offset < tokens_in_block; token_offset++) {
            const float weight = shared_weights[token_idx] * inv_sum;

            const int v_offset = physical_block * block_size * params.num_kv_heads * head_dim
                               + token_offset * params.num_kv_heads * head_dim
                               + kv_head_idx * head_dim;

            for (int i = 0; i < 4 && (thread_idx * 4 + i) < head_dim; i++) {
                out_local[i] += weight * v_cache[v_offset + thread_idx * 4 + i];
            }
            token_idx++;
        }
    }

    // Write output
    const int out_offset = batch_idx * params.num_heads * head_dim + head_idx * head_dim;
    for (int i = 0; i < 4 && (thread_idx * 4 + i) < head_dim; i++) {
        output[out_offset + thread_idx * 4 + i] = out_local[i];
    }
}

/// Paged attention kernel for prefill (multiple query tokens per sequence)
/// Uses flash attention-style tiling for efficiency
///
/// Q shape: [batch, num_heads, q_len, head_dim]
/// Output shape: [batch, num_heads, q_len, head_dim]
kernel void paged_attention_prefill(
    device const PagedAttnParams& params [[buffer(0)]],
    device const float* q [[buffer(1)]],              // [batch, num_heads, q_len, head_dim]
    device const float* k_cache [[buffer(2)]],
    device const float* v_cache [[buffer(3)]],
    device const int32_t* block_tables [[buffer(4)]],
    device const int32_t* seq_lens [[buffer(5)]],
    device float* output [[buffer(6)]],
    device const int32_t* q_starts [[buffer(7)]],     // [batch] - start position of query in KV cache
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    // Similar to decode but handles multiple query positions
    // with causal masking based on q_starts

    const int batch_idx = tid.x;
    const int head_idx = tid.y / 32;  // 32 query positions per threadgroup
    const int q_block = tid.y % 32;   // which block of query positions

    const int seq_len = seq_lens[batch_idx];
    const int q_start = q_starts[batch_idx];
    const int q_len = min(32, seq_len - q_block * 32);

    if (q_len <= 0) return;

    const int kv_head_idx = head_idx / (params.num_heads / params.num_kv_heads);

    // Threadgroup memory for flash attention tiles
    threadgroup float q_tile[32 * HEAD_DIM];
    threadgroup float k_tile[16 * HEAD_DIM];
    threadgroup float v_tile[16 * HEAD_DIM];

    // Load Q tile
    // ... (similar flash attention pattern)

    // Process KV blocks with causal masking
    // ... (flash attention loop)

    // Write output
    // ...
}

/// Copy KV cache blocks for prefix caching
/// Used when multiple sequences share a common prefix
kernel void copy_kv_blocks(
    device const float* src_cache [[buffer(0)]],
    device float* dst_cache [[buffer(1)]],
    device const int32_t* block_mapping [[buffer(2)]],  // [num_blocks] src -> dst mapping
    device const int32_t num_blocks [[buffer(3)]],
    device const int32_t block_size [[buffer(4)]],
    device const int32_t num_kv_heads [[buffer(5)]],
    device const int32_t head_dim [[buffer(6)]],
    uint3 tid [[thread_position_in_grid]]
) {
    const int block_idx = tid.x;
    if (block_idx >= num_blocks) return;

    const int src_block = block_mapping[block_idx * 2];
    const int dst_block = block_mapping[block_idx * 2 + 1];

    const int elements_per_block = block_size * num_kv_heads * head_dim;

    for (int i = tid.y; i < elements_per_block; i += 32) {
        const int src_offset = src_block * elements_per_block + i;
        const int dst_offset = dst_block * elements_per_block + i;
        dst_cache[dst_offset] = src_cache[src_offset];
    }
}

/// Scatter KV cache updates into blocks
/// Used during prefill to write new KV entries
kernel void scatter_kv_blocks(
    device const float* kv_src [[buffer(0)]],         // [batch, seq_len, num_kv_heads, head_dim]
    device float* kv_cache [[buffer(1)]],             // [num_blocks, block_size, num_kv_heads, head_dim]
    device const int32_t* block_tables [[buffer(2)]],
    device const int32_t* kv_starts [[buffer(3)]],    // [batch] - where to start writing
    device const int32_t* seq_lens [[buffer(4)]],
    device const int32_t block_size [[buffer(5)]],
    device const int32_t num_kv_heads [[buffer(6)]],
    device const int32_t head_dim [[buffer(7)]],
    uint3 tid [[thread_position_in_grid]]
) {
    const int batch_idx = tid.x;
    const int kv_head = tid.y;
    const int token_idx = tid.z;

    const int seq_len = seq_lens[batch_idx];
    if (token_idx >= seq_len) return;

    const int kv_start = kv_starts[batch_idx];
    const int global_token = kv_start + token_idx;

    const int logical_block = global_token / block_size;
    const int block_offset = global_token % block_size;

    const int physical_block = block_tables[batch_idx * 256 + logical_block];  // assuming max 256 blocks
    if (physical_block < 0) return;

    // Copy K and V
    const int src_offset = (batch_idx * seq_len + token_idx) * num_kv_heads * head_dim * 2
                         + kv_head * head_dim;
    const int dst_k_offset = physical_block * block_size * num_kv_heads * head_dim
                           + block_offset * num_kv_heads * head_dim
                           + kv_head * head_dim;
    const int dst_v_offset = dst_k_offset + block_size * num_kv_heads * head_dim;

    for (int d = 0; d < head_dim; d++) {
        kv_cache[dst_k_offset + d] = kv_src[src_offset + d];                    // K
        kv_cache[dst_v_offset + d] = kv_src[src_offset + head_dim + d];        // V
    }
}
