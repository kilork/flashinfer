"""2-rank RoCE all-to-all dispatch POC (milestone 1).

Validates the riskiest assumption before the full runtime + 8-rank EP build: that
the RoCE proxy can post a per-peer slice (send[p*slice] -> peer p's recv row) via
the new KIND_A2A, and that each rank receives every peer's slice in the right row.

Runs under torchrun with 2 ranks on two GB10 nodes. Skips without RDMA support.
See EP-A2A-DESIGN.md.
"""
from __future__ import annotations

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist


def _world_and_rank():
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(seconds=60))
    return dist.get_world_size(), dist.get_rank()


@pytest.mark.skipif(
    os.environ.get("ROCE_A2A_POC") != "1",
    reason="set ROCE_A2A_POC=1 and run under torchrun --nproc_per_node=1 on two nodes",
)
def test_roce_a2a_two_rank_exchange():
    """Each rank sends a distinct per-peer slice; both must receive the peer's slice."""
    from b12x.comm import roce

    if not roce.is_supported():
        pytest.skip("RoCE all-to-all needs an integrated GPU with an active RDMA device")

    world, rank = _world_and_rank()
    if world != 2:
        pytest.skip("POC validates the 2-rank case first")

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    # Build the runtime over the 2-rank world (same path as the oneshot test).
    rt = roce.AllReduce.from_exchange_group(
        exchange_group=dist.group.WORLD,
        device=device,
        max_size=1 << 20,
        max_gather_bytes=4 << 20,
    )
    try:
        # POC: drive the a2a kernel directly against the runtime's region/ctrl.
        # Each rank builds a [world, slice] input where row p is identifiable,
        # dispatches, and asserts it received the peer's row.
        from flashinfer.experimental.b12x.comm.roce._a2a_cute import (
            RoceAllToAllDispatch,
            _KIND_A2A,
        )

        slice_packs = 64  # 64 * 16 bytes = 1 KiB per peer
        world_size = rt.world_size
        nbytes = slice_packs * 16 * world_size

        # row p carries a value identifying peer p: rank r sends row p = r*100 + p
        inp = torch.full((world_size, slice_packs * 16 // 4), 0, dtype=torch.float32, device=device)
        for p in range(world_size):
            inp[p].fill_(float(rank * 100 + p))
        out = torch.zeros_like(inp)

        # TODO(milestone-1 POC): wire RoceAllToAllDispatch to the runtime region,
        # launch with kind=KIND_A2A, then assert out[p] == peer p's row.
        # This test currently documents the intended contract; the launch wiring
        # lands with the runtime wrapper (roce_oneshot.py / api.py export).
        pytest.skip("a2a runtime wrapper not yet wired; contract documented above")
    finally:
        rt.close()
        dist.barrier()
