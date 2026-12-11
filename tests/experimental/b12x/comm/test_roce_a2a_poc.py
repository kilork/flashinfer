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


def _setup():
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=timedelta(seconds=60))
    return dist.get_world_size(), dist.get_rank()


@pytest.mark.skipif(
    os.environ.get("ROCE_A2A_POC") != "1",
    reason="set ROCE_A2A_POC=1 and run under torchrun on two nodes",
)
def test_roce_a2a_two_rank_exchange():
    """Each rank sends a distinct per-peer slice; both must receive the peer's slice."""
    from b12x.comm import roce
    from b12x.comm.roce import _a2a

    if not roce.is_supported():
        pytest.skip("RoCE all-to-all needs an integrated GPU with an active RDMA device")

    world, rank = _setup()
    if world != 2:
        pytest.skip("POC validates the 2-rank case first")

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    rt = roce.AllReduce.from_exchange_group(
        exchange_group=dist.group.WORLD,
        device=device,
        max_size=1 << 20,
        max_gather_bytes=4 << 20,
    )
    try:
        # [world, slice] input; row p carries a value identifying peer p:
        # rank r sends row p = r*100 + p, so rank 0 sends [0, 1] and rank 1 [100, 101].
        slice_bytes = 1024  # 1 KiB per peer, multiple of 16
        slice_packs = slice_bytes // 16
        inp = torch.zeros((world, slice_bytes // 4), dtype=torch.float32, device=device)
        for p in range(world):
            inp[p].fill_(float(rank * 100 + p))
        inp = inp.contiguous()

        out = _a2a.all_to_all(rt, inp)
        torch.cuda.synchronize()

        # After dispatch, rank r's out[p] must equal what peer p sent to r,
        # i.e. p*100 + r. Rank 0 expects out[0]=0 (from rank0), out[1]=100 (from rank1).
        # Rank 1 expects out[0]=1 (from rank0), out[1]=101 (from rank1).
        expected = torch.zeros_like(inp)
        for p in range(world):
            expected[p].fill_(float(p * 100 + rank))

        # Gather all ranks' outputs to verify both sides.
        gathered = [torch.zeros_like(out) for _ in range(world)]
        dist.all_gather(gathered, out)
        if rank == 0:
            for r in range(world):
                assert torch.equal(gathered[r], _expected_for(rank=r)), (
                    f"rank {r} output mismatch:\n{gathered[r][0, :4].tolist()}"
                )
        dist.barrier()
    finally:
        rt.close()
        dist.barrier()


def _expected_for(rank: int):
    """Reference output for `rank`: row p = p*100 + rank."""
    world = 2
    slice_bytes = 1024
    expected = torch.zeros((world, slice_bytes // 4), dtype=torch.float32)
    for p in range(world):
        expected[p].fill_(float(p * 100 + rank))
    return expected
