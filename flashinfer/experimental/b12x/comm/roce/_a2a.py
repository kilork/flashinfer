"""RoCE all-to-all dispatch runtime (POC, milestone 1).

Compiles the ``_a2a_cute`` kernel and exposes ``all_to_all`` on an established
``RoceOneshotAllReduce`` runtime, reusing its pinned region, control record,
counter pool, and rail routing. The dispatch is a pure peer-targeted exchange:
no reduction, no arithmetic.

Expert-parallel enablement; see EP-A2A-DESIGN.md. This is a POC path for the
2-rank correctness test, not yet a published prepared-call contract.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.distributed as dist
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32

from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr

from ._a2a_cute import PACK_BYTES, RoceAllToAllDispatch

_DUMMY_ALIGN = 16


def _dummy(dtype, alignment: int):
    return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=alignment)


def get_launcher(
    world_size: int,
    rank: int,
    threads: int,
    slots: int,
    flag_stride: int,
    hca_count: int,
) -> Callable[..., None]:
    """Compile the all-to-all dispatch launcher once and return it."""
    process_key = (int(world_size), int(rank), int(threads), int(slots),
                   int(flag_stride), int(hca_count))
    launch = RoceAllToAllDispatch(
        world_size=world_size, rank=rank, hca_count=hca_count,
        slots=slots, flag_stride=flag_stride, threads=threads,
    )
    cache_key = process_key
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=cache_key)
    raw = b12x_compile(
        launch,
        _dummy(cutlass.Uint32, _DUMMY_ALIGN),
        _dummy(cutlass.Uint32, _DUMMY_ALIGN),
        1,            # size_packs
        16,           # nbytes
        16, 16, 16, 16, 16,   # recv/flag/send/ctrl_base, slot_bytes
        16, 16, 16, 16,       # epoch/stage/tail/poison
        1,            # spin_limit
        1,            # grid_x
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key("comm.roce.a2a", 1, cache_key),
    )

    def run(
        input_address: int,
        output_address: int,
        size_packs: int,
        nbytes: int,
        recv_base: int,
        flag_base: int,
        send_base: int,
        ctrl_base: int,
        slot_bytes: int,
        epoch_address: int,
        stage_counter_address: int,
        tail_counter_address: int,
        poison_address: int,
        spin_limit: int,
        grid_x: int,
    ) -> None:
        launch_stream = current_cuda_stream()
        require_min_compute_sms(int(grid_x), stream=launch_stream, owner="RoCE a2a")
        raw(
            make_ptr(cutlass.Uint32, input_address, cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(cutlass.Uint32, output_address, cute.AddressSpace.gmem, assumed_align=16),
            int(size_packs), int(nbytes), int(recv_base), int(flag_base),
            int(send_base), int(ctrl_base), int(slot_bytes), int(epoch_address),
            int(stage_counter_address), int(tail_counter_address),
            int(poison_address), int(spin_limit), int(grid_x), launch_stream,
        )

    return run


def all_to_all(
    runtime,
    inp: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    stream: object = None,
) -> torch.Tensor:
    """Dispatch ``inp`` ([world, slice]) per-peer and return the gathered result.

    ``inp`` row ``p`` is the payload for peer ``p``; the returned tensor's row
    ``p`` is what peer ``p`` sent to this rank. Pure exchange, no reduction.
    """
    from contextlib import nullcontext

    world = runtime.world_size
    rank = runtime.rank
    if inp.dim() != 2 or inp.shape[0] != world:
        raise ValueError(f"all-to-all input must be [world={world}, slice], got {tuple(inp.shape)}")
    if not inp.is_contiguous() or inp.data_ptr() % PACK_BYTES != 0:
        raise ValueError("all-to-all input must be contiguous and 16-byte aligned")
    nbytes = inp.numel() * inp.element_size()
    if nbytes % (world * PACK_BYTES) != 0:
        raise ValueError("all-to-all payload must be a multiple of world*16 bytes")
    if nbytes > runtime._slot_bytes:
        raise ValueError(f"all-to-all payload {nbytes} exceeds slot capacity {runtime._slot_bytes}")

    if out is None:
        out = torch.empty_like(inp)
    elif out.shape != inp.shape or out.dtype != inp.dtype or not out.is_contiguous():
        raise ValueError("out must match the input shape/dtype and be contiguous")

    size_packs = nbytes // PACK_BYTES
    grid_blocks = 1 if nbytes <= 16384 else min(4, runtime._blocks)
    stage_counter, tail_counter = runtime._counter_addresses(grid_blocks)

    launcher = get_launcher(
        world, rank, runtime._threads, runtime._layout.slots,
        runtime._layout.flag_stride, runtime.rail_count,
    )
    context = torch.cuda.stream(stream) if stream is not None else nullcontext()
    with torch.cuda.device(runtime.device), context:
        launcher(
            inp.data_ptr(), out.data_ptr(), size_packs, nbytes,
            runtime._recv_base, runtime._flag_base, runtime._send_base,
            runtime._ctrl_base, runtime._slot_bytes, runtime._epoch_address,
            stage_counter, tail_counter, runtime._poison_address,
            runtime.spin_limit, grid_blocks,
        )
    return out
