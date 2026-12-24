import torch
import triton
import triton.language as tl
import pytest
import os
import numpy as np
import random
from triton.testing import do_bench
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../../utils"))
from utils import get_soc_info

@triton.jit
def softmax_single_block(
    x_ptr,
    x_stride,
    y_ptr,
    y_stride,
    n_rows, n_cols,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr
):
    row_start = tl.program_id(0)
    row_steps = tl.num_programs(0)
    rows_loop = tl.cdiv(n_rows, BLOCK_ROWS)
    for mBlockIdx in tl.range(row_start, rows_loop, row_steps):
        row_idx = mBlockIdx * BLOCK_ROWS
        offs_m = row_idx + tl.arange(0, BLOCK_ROWS)
        mask_m = offs_m < n_rows
        offs_n = tl.arange(0, BLOCK_COLS)
        mask_n = offs_n < n_cols
        x = tl.load(
            x_ptr + offs_m[:, None] * x_stride + offs_n[None, :] ,
            mask=mask_m[:, None] & mask_n[None, :],
            other=-float('inf')
        ).to(tl.float32)
        m = tl.max(x, axis=1)
        e = tl.exp(x - m[:, None])
        d = tl.sum(e, axis=1)
        y = e / d[:, None]
        tl.store(
            y_ptr + offs_m[:, None] * y_stride + offs_n[None, :],
            y.to(y_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :]
        )

@triton.jit
def softmax_multi_block(
    x_ptr,
    x_stride,
    y_ptr,
    y_stride,
    n_rows, n_cols,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr
):
    row_start = tl.program_id(0)
    row_steps = tl.num_programs(0)
    rows_loop = tl.cdiv(n_rows, BLOCK_ROWS)

    for mBlockIdx in tl.range(row_start, rows_loop, row_steps):
        m_i = tl.full([BLOCK_ROWS], -float('inf'), dtype=tl.float32)
        l_i = tl.full([BLOCK_ROWS], 1.0, dtype=tl.float32)

        row_idx = mBlockIdx * BLOCK_ROWS
        offs_m = row_idx + tl.arange(0, BLOCK_ROWS)
        mask_m = offs_m < n_rows

        for start in tl.range(0, n_cols, BLOCK_COLS):
            offs_n = start + tl.arange(0, BLOCK_COLS)
            mask_n = offs_n < n_cols

            xblk = tl.load(
                x_ptr + offs_m[:, None] * x_stride + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :],
                other=-float('inf')
            ).to(tl.float32)

            m_ij = tl.max(xblk, axis=1)
            m_j = tl.maximum(m_i, m_ij)
            m_j = tl.where(m_j > float("-inf"), m_j, 0.0)
            P = tl.exp(xblk - m_j[:, None])
            l_ij = tl.sum(P, axis=1)
            alpha = tl.exp(m_i - m_j)
            l_i = l_i * alpha + l_ij
            m_i = m_j

        for start in tl.range(0, n_cols, BLOCK_COLS):
            offs_n = start + tl.arange(0, BLOCK_COLS)
            mask_n = offs_n < n_cols

            xblk = tl.load(
                x_ptr + offs_m[:, None] * x_stride + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :],
                other=-float('inf')
            ).to(tl.float32)

            yblk = tl.exp(xblk - m_i[:, None]) / l_i[:, None]
            tl.store(
                y_ptr + offs_m[:, None] * y_stride + offs_n[None, :],
                yblk.to(y_ptr.dtype.element_ty),
                mask=mask_m[:, None] & mask_n[None, :]
            )

@torch.inference_mode()
def softmax(x):
    dtype = x.dtype
    device = x.device
    y = torch.empty_like(x).to(device)
    prop = get_soc_info()
    num_aicore = prop["num_aicore"]
    num_vectorcore = prop["num_vectorcore"]
    n_rows, n_cols = x.shape
    # 30720
    UB_SIZE = 30720  # 256KB UB大小
    elem_size = x.element_size()
    max_block_elems = UB_SIZE // elem_size
    # BLOCK_ROWS = triton.next_power_of_2(int(math.sqrt(max_block_elems)))
    # BLOCK_COLS = triton.next_power_of_2(int(triton.cdiv(max_block_elems, BLOCK_ROWS)))

    # 之后调试这个切分的策略 选择到最优的切分块大小
    # ===== V2 =====
    # 这个切分策略应该是最好的了
    align_block_size = 32 // elem_size
    if n_rows == 1:
        BLOCK_ROWS = 1
        BLOCK_COLS = min(n_cols, max_block_elems)
    elif n_rows < 256:
        if n_cols < 6656:
            # 多读几行
            BLOCK_ROWS = min(4, n_rows)
            BLOCK_COLS = min(triton.cdiv(max_block_elems, BLOCK_ROWS), n_cols)
        else:
            # 少读几行
            BLOCK_ROWS = min(2, n_rows)
            BLOCK_COLS = min(triton.cdiv(max_block_elems, BLOCK_ROWS), n_cols)
    else:
        if n_cols < 4096:
            # 多读几行
            BLOCK_ROWS = min(8, n_rows)
            BLOCK_COLS = min(triton.cdiv(max_block_elems, BLOCK_ROWS), n_cols)
        else:
            # 少读几行
            BLOCK_ROWS = min(4, n_rows)
            BLOCK_COLS = min(triton.cdiv(max_block_elems, BLOCK_ROWS), n_cols)
    
    align_block_size = align_block_size // BLOCK_ROWS
    BLOCK_COLS = (BLOCK_COLS + align_block_size - 1) // align_block_size * align_block_size

    # grid_rows = (n_rows + BLOCK_ROWS - 1) // BLOCK_ROWS
    grid = (num_vectorcore, 1, 1)
    # 这里分成两个函数来处理
    if n_cols < triton.cdiv(max_block_elems, BLOCK_ROWS):
        softmax_single_block[grid](
            x, x.stride(0),
            y, y.stride(0),
            n_rows, n_cols,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLS=BLOCK_COLS,
        )
    else:
        softmax_multi_block[grid](
            x, x.stride(0),
            y, y.stride(0),
            n_rows, n_cols,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLS=BLOCK_COLS,
        )
    return y