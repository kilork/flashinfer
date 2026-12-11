"""Standalone 2-rank RoCE all-to-all POC (no pytest). Run under torchrun on two nodes."""
import os, sys, torch, torch.distributed as dist
from datetime import timedelta

def main():
    dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    world, rank = dist.get_world_size(), dist.get_rank()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    print(f"[rank {rank}] world={world} device={device}", flush=True)

    from b12x.comm import roce
    from b12x.comm.roce import _a2a
    if not roce.is_supported():
        print(f"[rank {rank}] SKIP: RoCE not supported", flush=True)
        dist.destroy_process_group(); return
    if world != 2:
        print(f"[rank {rank}] SKIP: needs world=2, got {world}", flush=True)
        dist.destroy_process_group(); return

    rt = roce.AllReduce.from_exchange_group(
        exchange_group=dist.group.WORLD, device=device,
        max_size=1 << 20, max_gather_bytes=4 << 20)
    try:
        slice_bytes = 1024
        inp = torch.zeros((world, slice_bytes // 4), dtype=torch.float32, device=device)
        for p in range(world):
            inp[p].fill_(float(rank * 100 + p))
        inp = inp.contiguous()
        print(f"[rank {rank}] input row0[:2]={inp[0,:2].tolist()} row1[:2]={inp[1,:2].tolist()}", flush=True)

        out = _a2a.all_to_all(rt, inp)
        torch.cuda.synchronize()
        print(f"[rank {rank}] output row0[:2]={out[0,:2].tolist()} row1[:2]={out[1,:2].tolist()}", flush=True)

        # expected: out[p] = p*100 + rank
        exp = torch.zeros_like(inp)
        for p in range(world):
            exp[p].fill_(float(p * 100 + rank))
        ok = torch.equal(out, exp)
        print(f"[rank {rank}] exchange {'OK' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            for p in range(world):
                print(f"[rank {rank}]   row {p}: got {out[p,:2].tolist()} expected {exp[p,:2].tolist()}", flush=True)
        dist.barrier()
        print(f"[rank {rank}] DONE {'PASS' if ok else 'FAIL'}", flush=True)
    finally:
        rt.close()
        dist.barrier()
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
