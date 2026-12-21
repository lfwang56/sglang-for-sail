"""Opt-in DeepGEMM output projection for SAIL V4.1 MegaAttention."""

from typing import NamedTuple

import torch

from sglang.srt.runtime_context import get_platform


class ProjectedOutput(NamedTuple):
    """The local Wv and O projections have both completed."""

    tensor: torch.Tensor


def try_deepgemm_project(attn, x, sx, a, sa):
    """Select DeepGEMM's opt-in Wv/O path without changing the weight layout."""
    if (
        not x.is_cuda
        or get_platform().device_sm != 89
        or attn.attn_tp_size != 1
        or x.ndim != 3
    ):
        return None
    m = x.shape[0]
    # DeepGEMM indexes the [M, 8192] intermediate with signed int32.
    if not 0 < m <= (2**31 - 1) // 8192:
        return None

    # W8A8 FP8 stores a K,N view. Undo the metadata transpose without a copy.
    b0 = attn.wo_b
    sb = getattr(b0, "weight_scale", None)
    if (
        getattr(b0, "input_scale", None) is not None
        or getattr(b0, "bias", None) is not None
        or sb is None
        or sb.numel() != 5120
    ):
        return None
    b = b0.weight.t() if b0.weight.shape == (8192, 5120) else b0.weight
    if sx.shape == (m, 8):
        sx = sx.unsqueeze(-1)
    if not sb.is_contiguous():
        return None
    sb = sb.view(5120, 1)

    fp8 = torch.float8_e4m3fn
    f32 = torch.float32
    operands = (
        (x, (m, 8, 4096), fp8),
        (sx, (m, 8, 1), f32),
        (a, (8, 1024, 4096), fp8),
        (sa, (8, 1024, 1), f32),
        (b, (5120, 8192), fp8),
        (sb, (5120, 1), f32),
    )
    if any(
        t.shape != shape
        or t.dtype != dtype
        or t.device != x.device
        or not t.is_contiguous()
        or t.data_ptr() % 16
        for t, shape, dtype in operands
    ):
        return None

    import deep_gemm

    fuse = getattr(getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None)
    if fuse is None:
        return None
    y = x.new_empty((m, 5120), dtype=torch.bfloat16)
    fuse((x, sx), (a, sa), (b, sb), y)
    return ProjectedOutput(y)
