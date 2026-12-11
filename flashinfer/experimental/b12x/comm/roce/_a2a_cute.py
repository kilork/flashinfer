"""CuTe DSL kernel for the RoCE all-to-all dispatch (POC, milestone 1).

Expert-parallel dispatch needs each rank to send a DIFFERENT slice to each peer
(token -> expert-owner routing), which the one-shot all-reduce and the varlen
all-gather both lack: one-shot broadcasts one buffer, varlen broadcasts each
rank's own row. This kernel stages a ``[world, slice]`` layout into the pinned
send slot, rings the proxy doorbell with ``kind = KIND_A2A`` so the proxy posts
``send[p*slice]`` to peer ``p``, waits for every peer's stripe flags, and leaves
the received slices in the output laid out ``[world, slice]``. No arithmetic.

Mirrors ``_oneshot_cute`` staging/doorbell/wait/epoch but drops the reduce phase
and writes the all-to-all kind word. See EP-A2A-DESIGN.md.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass import Int32, Int64, Uint32, Uint64

from flashinfer.experimental.b12x.comm.roce._cute_intrinsics import (
    atomic_add_relaxed_gpu_u32,
    fence_sc_gpu,
    ld_global_v4_u32,
    ld_relaxed_sys_v4_u32,
    st_global_v4_u32,
    fence_sc_sys,
    ld_relaxed_gpu_u64,
    ld_relaxed_sys_u64,
    spin_until_eq_acquire_sys_u64,
    st_relaxed_sys_u32,
    st_relaxed_sys_u64,
    st_release_gpu_u64,
)

# CTRL layout (matches _roce_proxy.c): nbytes at 0x0010+slot*4, kind at
# 0x0018+slot*4, seq (doorbell) at 0x0000, error at 0x0008.
_CTRL_SEQ = 0x0000
_CTRL_ERROR = 0x0008
_CTRL_SLOT_NBYTES = 0x0010
_CTRL_SLOT_KIND = 0x0018
_CTRL_ERROR_PEER = 0x0030
_CTRL_ERROR_HCA = 0x0034
_CTRL_ERROR_KIND = 0x0038
# Must match KIND_A2A in _roce_proxy.c.
_KIND_A2A = 10

# 16-byte payload pack (matches _roce_proxy.c stripe granularity).
PACK_BYTES = 16


class RoceAllToAllDispatch:
    """Stage ``[world, slice]`` input, dispatch per-peer slices, gather results.

    ``input`` is ``[world, slice_packs]``: row ``p`` is the payload for peer ``p``.
    ``output`` is ``[world, slice_packs]``: row ``p`` receives peer ``p``'s slice.
    The kernel performs no reduction; it is a pure peer-targeted exchange.
    """

    def __init__(self, *, world_size: int, rank: int, hca_count: int, slots: int = 2,
                 flag_stride: int = 128, threads: int = 128):
        self._world_size = world_size
        self._rank = rank
        self._hca_count = hca_count
        self._slots = slots
        self._flag_stride = flag_stride
        self._threads = threads

    @cute.jit
    def __call__(
        self,
        input_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        size_packs: Int32,
        nbytes: Int32,
        recv_base: Int64,
        flag_base: Int64,
        send_base: Int64,
        ctrl_base: Int64,
        slot_bytes: Int64,
        epoch_ptr: Int64,
        stage_counter_ptr: Int64,
        tail_counter_ptr: Int64,
        poison_ptr: Int64,
        spin_limit: Uint32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            input_ptr, output_ptr, size_packs, nbytes, recv_base, flag_base,
            send_base, ctrl_base, slot_bytes, epoch_ptr, stage_counter_ptr,
            tail_counter_ptr, poison_ptr, spin_limit,
        ).launch(grid=(grid_x, 1, 1), block=[self._threads, 1, 1], cluster=(1, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        input_ptr: cute.Pointer,
        output_ptr: cute.Pointer,
        size_packs: Int32,
        nbytes: Int32,
        recv_base: Int64,
        flag_base: Int64,
        send_base: Int64,
        ctrl_base: Int64,
        slot_bytes: Int64,
        epoch_ptr: Int64,
        stage_counter_ptr: Int64,
        tail_counter_ptr: Int64,
        poison_ptr: Int64,
        spin_limit: Uint32,
    ) -> None:
        """Stage [world, slice], doorbell(kind=A2A), wait peer flags, copy recv->out, epoch."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        input_base = Int64(input_ptr.toint())
        output_base = Int64(output_ptr.toint())
        epoch = ld_relaxed_gpu_u64(epoch_ptr)
        seq = epoch + Uint64(1)
        slot = Int64(seq & Uint64(1))
        send_slot = send_base + slot * slot_bytes

        index = Int32(bidx) * Int32(self._threads) + Int32(tidx)
        stride = Int32(gdim) * Int32(self._threads)

        poisoned = ld_relaxed_gpu_u64(poison_ptr)
        if poisoned == Uint64(0):
            # 1. stage the [world, slice] input into the pinned send slot (raw copy).
            stage_index = index
            while stage_index < size_packs:
                offset = Int64(stage_index) * Int64(PACK_BYTES)
                words = ld_relaxed_sys_v4_u32(input_base + offset)
                st_global_v4_u32(send_slot + offset, words[0], words[1], words[2], words[3])
                stage_index += stride
            cute.arch.sync_threads()

            # 2. the last block to finish staging rings the proxy doorbell.
            if Int32(tidx) == Int32(0):
                last_stager = Int32(gdim) == Int32(1)
                if Int32(gdim) != Int32(1):
                    fence_sc_sys()
                    prior = atomic_add_relaxed_gpu_u32(stage_counter_ptr, Uint32(1))
                    last_stager = (prior + Uint32(1)) % Uint32(gdim) == Uint32(0)
                if last_stager:
                    st_relaxed_sys_u32(ctrl_base + Int64(_CTRL_SLOT_NBYTES) + slot * Int64(4), Uint32(nbytes))
                    # kind[slot] = KIND_A2A: per-peer slice dispatch.
                    st_relaxed_sys_u32(ctrl_base + Int64(_CTRL_SLOT_KIND) + slot * Int64(4), Uint32(_KIND_A2A))
                    fence_sc_sys()
                    st_relaxed_sys_u64(ctrl_base, seq)

            # 3. wait for every peer's payload-stripe flags.
            if Int32(tidx) < Int32(self._world_size * self._hca_count):
                peer = Int32(tidx) // Int32(self._hca_count)
                hca = Int32(tidx) - peer * Int32(self._hca_count)
                if peer != Int32(self._rank):
                    flag_addr = flag_base + (
                        (Int64(peer) * Int64(self._slots) + slot) * Int64(self._hca_count)
                        + Int64(hca)
                    ) * Int64(self._flag_stride)
                    timed_out = spin_until_eq_acquire_sys_u64(flag_addr, seq, spin_limit)
                    if timed_out != Uint32(0):
                        st_relaxed_sys_u32(ctrl_base + Int64(_CTRL_ERROR_PEER), Uint32(peer))
                        st_relaxed_sys_u32(ctrl_base + Int64(_CTRL_ERROR_HCA), Uint32(hca))
                        st_relaxed_sys_u32(ctrl_base + Int64(_CTRL_ERROR_KIND), Uint32(0))
                        fence_sc_sys()
                        st_relaxed_sys_u64(ctrl_base + Int64(_CTRL_ERROR), seq)
                        st_release_gpu_u64(poison_ptr, seq)
            cute.arch.sync_threads()
            failed = ld_relaxed_gpu_u64(poison_ptr)
            if failed == Uint64(0):
                # 4. copy each peer's received slice from recv[peer][slot] into
                #    output row `peer` (no arithmetic; pure exchange).
                packs_per_peer = size_packs // Int32(self._world_size)
                # Own row is local: the proxy never sends to self, copy input -> output.
                self_begin = Int64(self._rank) * packs_per_peer
                self_index = index
                while self_index < packs_per_peer:
                    src_off = (self_begin + Int64(self_index)) * Int64(PACK_BYTES)
                    words = ld_global_v4_u32(input_base + src_off)
                    st_global_v4_u32(output_base + src_off, words[0], words[1], words[2], words[3])
                    self_index += stride
                # Peer rows: copy each peer's received slice from recv[peer][slot].
                peer_index = index
                while peer_index < size_packs:
                    peer = Int64(peer_index) // packs_per_peer
                    if peer != Int64(self._rank):
                        lane = Int64(peer_index) - peer * packs_per_peer
                        peer_slot = recv_base + (peer * Int64(self._slots) + slot) * slot_bytes
                        words = ld_relaxed_sys_v4_u32(peer_slot + lane * Int64(PACK_BYTES))
                        st_global_v4_u32(output_base + Int64(peer_index) * Int64(PACK_BYTES), words[0], words[1], words[2], words[3])
                    peer_index += stride

            # 5. the last block to finish publishes the next epoch.
            fence_sc_gpu()
            cute.arch.sync_threads()
            if Int32(tidx) == Int32(0):
                last_finisher = Int32(gdim) == Int32(1)
                if Int32(gdim) != Int32(1):
                    prior = atomic_add_relaxed_gpu_u32(tail_counter_ptr, Uint32(1))
                    last_finisher = (prior + Uint32(1)) % Uint32(gdim) == Uint32(0)
                if last_finisher:
                    fence_sc_gpu()
                    if ld_relaxed_sys_u64(ctrl_base + Int64(_CTRL_ERROR)) == Uint64(0):
                        st_release_gpu_u64(epoch_ptr, seq)
