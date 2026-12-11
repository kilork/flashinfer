# RoCE all-to-all for expert parallelism — design + POC plan

Status: design grounded in `_roce_proxy.c` @ eaffc568b. Branch `ep/roce-a2a` on all 8 nodes.

## Goal
Escape FLARE Ergo's pure-TP prefill ceiling (~250 tok/s) by enabling expert parallelism
(EP), which vLLM shows reaches ~1500 tok/s on the same 8xGB10 fleet. EP needs an
all-to-all over RoCE to dispatch tokens to the rank owning each expert. b12x has RoCE
all-reduce/gather/scatter but no all-to-all.

## Why pure-TP is the ceiling
Ergo MoE (256 experts, top_k=8, hidden=8192) at TP8 runs a `route_all_reduce` moving
`top_k*hidden = 73,728` values/token/layer over RoCE (moe.py route_reduce). At a 2048-token
prefill that is a large burst per MoE layer — measured ~6 GiB/s/node during prefill on the
RoCE RDMA counters. GPU spins at 96% util / ~22W (collective-wait, not compute). EP moves
only the routed tokens, not full activations.

## What the proxy already provides (verified in _roce_proxy.c)
- `recv[src][slot]`: receive region already indexed by source rank — the a2a receive layout.
- `post_striped(c, p, send, remote_off, packs, flag_off, seq, lane)`: `send` is a POINTER,
  `remote_off` per-peer. Per-peer source offsets are a natural extension.
- One-shot caller loop (post_op) passes the SAME `send` to all peers (broadcast). For a2a,
  pass `send + p*slice` instead.
- Rail/peer routing (`_routes.py`, `rail_hca[p][k]`, `peer_rkey`) already per-peer.
- Dispatch loop (line ~2426) is an if/else on `kind`; a new `KIND_A2A` slots in.
- Existing ctrl kinds: 0 oneshot, 1 twoshot, 2 varlen, 3 RS, 4 gather, 5/6 ring2, 7/8/9 ring.
  Free kind: 10.

## The gap
Varlen (kind 2) sends each rank's OWN row identically to every peer (all-gather shape).
EP dispatch needs rank R to send a DIFFERENT slice to each peer (token->expert routing).
So varlen alone cannot do EP dispatch; a per-peer-slice op is required.

## POC (milestone 1, first cut): 2-rank per-peer slice exchange
New ctrl kind `KIND_A2A` (10): stage a `[world, slice]` buffer in send[], post
`send + p*slice` to each peer's `recv[rank][slot]`. Verify bytes land correctly between
two GB10 nodes. This validates the riskiest assumption (proxy per-peer send) before the
full runtime + 8-rank EP build.

## Files to touch
- `flashinfer/experimental/b12x/comm/roce/_roce_proxy.c`: add KIND_A2A + post path.
- `flashinfer/experimental/b12x/comm/roce/roce_oneshot.py` (or new `_a2a.py`): runtime.
- `flashinfer/experimental/b12x/comm/roce/api.py`: export.
- `tests/experimental/b12x/comm/test_roce_a2a_poc.py`: 2-rank correctness test.

## Milestone 2 (later): EP MoE path in hyperflare-recipes ergo
Replace route_all_reduce with: router -> a2a dispatch -> local expert GEMM (kernels already
support expert_begin/expert_end/expert_map) -> a2a combine. Recipe change, not a knob.

## Milestone 2 design update (2026-12-11): ergo EP does NOT use the fixed-shape a2a

Investigation of vLLM's `--all2all-backend allgather_reducescatter` shows EP dispatch is
NOT per-token variable all-to-all. It is: allgather all tokens to every rank -> each rank
computes its expert SUBSET for all tokens -> reduce-scatter the results. FLARE/b12x already
has both primitives over RoCE (`_allgather_cute`, `_scatter_gather_cute`), and the ergo
recipe already uses `create_all_gather_runtime` for vocab + embedding collectives.

So the milestone-1 fixed-shape a2a is **not** the building block ergo EP needs. ergo EP
should replace `route_all_reduce` (top_k*hidden = 73728 vals/token/layer, the prefill
ceiling) with allgather-tokens (hidden = 8192) + reduce-scatter (hidden = 8192) ~= 16384
vals/token, ~4.5x less RoCE traffic.

ergo expert loading supports the EP subset: `prefixes = tuple(f"{prefix}.experts.{i}" for
i in range(count))` with count a parameter, so 32-of-256 prefixes per rank load. b12x
fused_moe has weight_E (local) != route_E (global) + global_to_local_expert for subsets.

Milestone 2 is therefore a substantial ergo recipe rewrite (weight loading + MoE forward +
collectives), not a tuning knob. The milestone-1 a2a remains a validated general RoCE
primitive and the proof that per-peer slice dispatch works on this fabric, but ergo EP
takes the allgather/reduce-scatter path instead.
