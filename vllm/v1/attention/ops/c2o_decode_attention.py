# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# C2O v0.0.3-dev: decode-only specialized split-KV attention kernel.
#
# Fast path for the Qwen3.8-27B full-attention decode shape on
# 8x MI250 GCD (gfx90a), TP8: 1 query token, 3 Q heads, 1 KV head,
# head_size=256, paged KV block_size=16, bf16, causal (no triangle needed:
# the decode token is last, so only a tail mask is required).
#
# Stripped vs kernel_unified_attention (3D decode branch): no alibi/sinks/
# softcap/qq_bias/sliding-window/mm-prefix/rswa/quant/TD/2D-path machinery,
# scalar block-index path, exp2 online softmax, standard (M, L, acc)
# per-segment contract consumed by reduce_segments (bit-compatible format).
#
# Enabled via env C2O_DECODE_KERNEL=1 in triton_attn.forward; the launcher
# asserts the shape preconditions and falls back to the stock path otherwise.

import os

import torch
import triton
import triton.language as tl

from vllm.v1.attention.ops.triton_unified_attention import reduce_segments

_LN2 = 0.6931471805599453


@triton.jit
def c2o_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    segm_out_ptr,
    segm_max_ptr,
    segm_exp_ptr,
    block_tables_ptr,
    seq_lens_ptr,  # [num_seqs] int32; this fast path uses seq 0
    score_scale_log2e,  # softmax_scale * log2(e)
    NUM_SEGS: tl.constexpr,
    TILE: tl.constexpr,  # KV tokens per tile (must be a multiple of BLOCK_SIZE)
    BLOCK_SIZE: tl.constexpr,  # KV page size (16)
    NUM_Q: tl.constexpr,  # query heads per rank (3)
    HEAD: tl.constexpr,  # 256
    BLOCK_M: tl.constexpr,  # 16 (tl.dot minimum; rows >= NUM_Q padded)
    STAGES: tl.constexpr,
):
    seq_len = tl.load(seq_lens_ptr).to(tl.int32)

    segm_idx = tl.program_id(0).to(tl.int64)
    tiles_total = (seq_len + TILE - 1) // TILE
    tpt = (tiles_total + NUM_SEGS - 1) // NUM_SEGS
    tile_lo = segm_idx * tpt
    tile_hi = tl.minimum(tile_lo + tpt, tiles_total)
    if tile_lo >= tile_hi:
        return  # inactive segment: reduce_segments masks it out

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD)
    q_row_mask = offs_m < NUM_Q

    # Q: (BLOCK_M, HEAD); rows >= NUM_Q are masked to 0
    Q = tl.load(
        q_ptr + offs_m[:, None] * HEAD + offs_d[None, :],
        mask=q_row_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    M2 = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)  # log2-scale max
    L = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD], dtype=tl.float32)

    offs_t = tl.arange(0, TILE)
    # block-table reads must stay inside the allocated table:
    n_blocks_valid = ((seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE

    for t in tl.range(tile_lo, tile_hi, num_stages=STAGES):
        tok = t * TILE + offs_t
        tok_ok = tok < n_blocks_valid
        blk = tl.load(
            block_tables_ptr + tok // BLOCK_SIZE, mask=tok_ok, other=0
        ).to(tl.int64)
        blk_off = blk * (BLOCK_SIZE * HEAD)
        slot_off = (tok % BLOCK_SIZE) * HEAD

        # K: (HEAD, TILE), coalesced 512 B rows
        K = tl.load(
            k_ptr + blk_off[None, :] + slot_off[None, :] + offs_d[:, None],
            mask=tok_ok[None, :],
            other=0.0,
        )
        # V: (TILE, HEAD)
        V = tl.load(
            v_ptr + blk_off[:, None] + slot_off[:, None] + offs_d[None, :],
            mask=tok_ok[:, None],
            other=0.0,
        )

        S = tl.dot(Q, K) * score_scale_log2e  # (BLOCK_M, TILE), log2 scale
        S = tl.where(tok_ok[None, :], S, float("-inf"))

        m_new = tl.maximum(M2, tl.max(S, 1))
        alpha = tl.math.exp2(M2 - m_new)
        P = tl.math.exp2(S - m_new[:, None])
        L = L * alpha + tl.sum(P, 1)
        acc = acc * alpha[:, None] + tl.dot(P.to(V.dtype), V)
        M2 = m_new

    # ---- epilogue: standard per-segment contract for reduce_segments ----
    # segm layout: out [1, NUM_Q, NUM_SEGS, HEAD], max/exp [1, NUM_Q, NUM_SEGS]
    head_idx = tl.arange(0, BLOCK_M)
    segm_off = head_idx[:, None] * (NUM_SEGS * HEAD) + segm_idx * HEAD + offs_d[None, :]
    tl.store(segm_out_ptr + segm_off, acc, mask=q_row_mask[:, None])
    scal_off = head_idx * NUM_SEGS + segm_idx
    tl.store(segm_max_ptr + scal_off, M2 * _LN2, mask=q_row_mask)  # natural scale
    tl.store(segm_exp_ptr + scal_off, L, mask=q_row_mask)


def c2o_unified_attention_decode(
    q,  # [1, num_heads_q, head_size]
    k,  # [num_blocks, block_size, num_kv_heads, head_size]
    v,
    out,  # [1, num_heads_q, head_size]
    cu_seqlens_q,  # [0, 1]
    seqused_k,  # [1]
    block_table,  # [1, max_blocks]
    softmax_scale,
    num_par_softmax_segments,
    softmax_segm_output,  # [1, num_heads_q, segs, head_size]
    softmax_segm_max,
    softmax_segm_expsum,
    tile_size: int,
    num_warps: int,
    num_stages: int,
):
    """Launch the specialized decode kernel + the stock reduce_segments."""
    num_heads_q = q.shape[1]
    head_size = q.shape[2]
    block_size = k.shape[1]
    log2e = 1.4426950408889634
    c2o_decode_kernel[(num_par_softmax_segments,)](
        q, k, v,
        softmax_segm_output, softmax_segm_max, softmax_segm_expsum,
        block_table,
        seqused_k,
        softmax_scale * log2e,
        NUM_SEGS=num_par_softmax_segments,
        TILE=tile_size,
        BLOCK_SIZE=block_size,
        NUM_Q=num_heads_q,
        HEAD=head_size,
        BLOCK_M=16,
        STAGES=num_stages,
        num_warps=num_warps,
    )
    reduce_segments[(q.shape[0], num_heads_q)](
        output_ptr=out,
        segm_output_ptr=softmax_segm_output,
        segm_max_ptr=softmax_segm_max,
        segm_expsum_ptr=softmax_segm_expsum,
        seq_lens_ptr=seqused_k,
        num_seqs=1,
        num_query_heads=num_heads_q,
        out_scale_inv=1.0,
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        block_table_stride=block_table.stride(0),
        TILE_SIZE=tile_size,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=head_size,
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=5,
        NUM_SEGMENTS_PER_SEQ=num_par_softmax_segments,
        USE_FP8=False,
    )


def c2o_decode_kernel_enabled() -> bool:
    return os.environ.get("C2O_DECODE_KERNEL", "0") == "1"
