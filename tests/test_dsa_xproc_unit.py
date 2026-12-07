# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import array
import ctypes
import multiprocessing as mp
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import torch

from lmcache_layerwise import _dsa


def set_cuda_sync_memops(device_ptr: int) -> None:
    from cuda.bindings import driver as cuda_driver

    flag = ctypes.c_int(1)
    result = cuda_driver.cuPointerSetAttribute(
        ctypes.addressof(flag),
        cuda_driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
        device_ptr,
    )
    err = result[0]
    if int(err) != 0:
        raise RuntimeError(f"cuPointerSetAttribute(SYNC_MEMOPS) failed: {err}")


def send_fd(sock: socket.socket, fd: int, payload: bytes) -> None:
    ancdata = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))]
    sock.sendmsg([payload], ancdata)


def recv_fd(sock: socket.socket, bufsize: int = 256) -> tuple[int, bytes]:
    fds = array.array("i")
    msg, ancdata, _flags, _addr = sock.recvmsg(
        bufsize, socket.CMSG_SPACE(fds.itemsize)
    )
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            fds.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)])
    if len(fds) != 1:
        raise RuntimeError(f"Expected 1 fd via SCM_RIGHTS, got {len(fds)}")
    return fds[0], msg


def apply_descriptors_cpu(
    dsts: list[int], srcs: list[int], sizes: list[int]
) -> None:
    for idx in range(len(sizes)):
        ctypes.memmove(dsts[idx], srcs[idx], sizes[idx])


def test_format_whitelist() -> None:
    always_supported = {1, 2, 3, 4, 5, 9, 11, 13, 18}
    single_head_hnd = {6, 7, 10, 12, 15, 19}
    never_supported = {0, 8, 14, 16, 17, 20, -1}

    for fmt in range(-1, 22):
        got_nh1 = _dsa.is_format_supported(fmt, 1)
        got_nh8 = _dsa.is_format_supported(fmt, 8)
        expected_nh1 = (fmt in always_supported) or (fmt in single_head_hnd)
        expected_nh8 = fmt in always_supported
        if got_nh1 != expected_nh1:
            raise AssertionError(
                f"format={fmt} num_heads=1: got {got_nh1}, expected {expected_nh1}"
            )
        if got_nh8 != expected_nh8:
            raise AssertionError(
                f"format={fmt} num_heads=8: got {got_nh8}, expected {expected_nh8}"
            )
        if fmt in never_supported and (got_nh1 or got_nh8):
            raise AssertionError(f"format={fmt} must not be supported")
    print("[PASS] test_format_whitelist")


def test_dry_run_qwen3_32b_layout() -> None:
    num_layers = 64
    num_blocks = 256
    block_size = 16
    num_heads = 1
    head_size = 256
    element_size = 2
    slots_per_chunk = 256
    blocks_per_window = slots_per_chunk // block_size
    block_bytes = block_size * num_heads * head_size * element_size
    layer_chunk_bytes = slots_per_chunk * num_heads * head_size * element_size
    num_chunks = 3

    torch.manual_seed(20261201)
    paged_pool = torch.randint(
        0,
        256,
        (num_layers, num_blocks, block_size, num_heads, head_size * element_size),
        dtype=torch.uint8,
    )
    paged_ref = paged_pool.clone()
    layer_bar_addrs = []
    layer_bar_ends = []
    layer_offsets = []
    for layer_idx in range(num_layers):
        layer_tensor = paged_pool[layer_idx]
        start_ptr = layer_tensor.data_ptr()
        layer_bar_addrs.append(start_ptr)
        layer_bar_ends.append(start_ptr + layer_tensor.nbytes)
        layer_offsets.append(layer_idx * layer_chunk_bytes)

    geo = _dsa.DsaGroupGeometry(
        engine_kv_format=13,
        kv_size=1,
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_heads=num_heads,
        head_size=head_size,
        element_size=element_size,
        block_stride_elems=block_size * num_heads * head_size,
        slots_per_chunk=slots_per_chunk,
        blocks_per_window=blocks_per_window,
        layer_bar_addrs=layer_bar_addrs,
        layer_bar_ends=layer_bar_ends,
        layer_offsets_in_object=layer_offsets,
    )
    assert geo.block_bytes == block_bytes
    assert geo.block_stride == block_bytes
    assert geo.kv_stride == 0

    rng = random.Random(12345)
    block_ids = rng.sample(range(num_blocks), num_chunks * blocks_per_window)
    obj_nbytes = num_layers * layer_chunk_bytes
    host_objs = []
    chunk_host_ptrs = []
    chunk_nbytes = []
    chunk_indices = []
    chunk_skip_blocks = []
    for c in range(num_chunks):
        buf = torch.zeros(obj_nbytes, dtype=torch.uint8)
        host_objs.append(buf)
        chunk_host_ptrs.append(buf.data_ptr())
        chunk_nbytes.append(obj_nbytes)
        chunk_indices.append(c)
        chunk_skip_blocks.append([0])

    all_groups = []
    all_layers = []
    for layer_idx in range(num_layers):
        all_groups.append(0)
        all_layers.append(layer_idx)

    dsts, srcs, sizes = _dsa.build_descriptors_dry_run(
        [geo],
        all_groups,
        all_layers,
        chunk_host_ptrs,
        chunk_nbytes,
        chunk_indices,
        [block_ids],
        chunk_skip_blocks,
        False,
    )
    expected_descs = num_chunks * num_layers * blocks_per_window
    assert len(sizes) == expected_descs
    apply_descriptors_cpu(dsts, srcs, sizes)

    for c in range(num_chunks):
        obj_view = host_objs[c].view(
            num_layers, blocks_per_window, block_size, num_heads, head_size * element_size
        )
        for layer_idx in range(num_layers):
            for b in range(blocks_per_window):
                bid = block_ids[c * blocks_per_window + b]
                if not torch.equal(obj_view[layer_idx, b], paged_ref[layer_idx, bid]):
                    raise AssertionError(
                        f"D2H mismatch chunk={c} layer={layer_idx} b={b} bid={bid}"
                    )

    skip_first_blocks = 5
    h2d_skip_blocks = [[skip_first_blocks], [0], [0]]
    sentinel = torch.full_like(paged_pool, 0x5A)
    paged_pool.copy_(sentinel)

    for batch_layers in (4, 1):
        paged_pool.copy_(sentinel)
        for batch_start in range(0, num_layers, batch_layers):
            batch_end = min(num_layers, batch_start + batch_layers)
            batch_g = []
            batch_l = []
            for layer_idx in range(batch_start, batch_end):
                batch_g.append(0)
                batch_l.append(layer_idx)
            h_dsts, h_srcs, h_sizes = _dsa.build_descriptors_dry_run(
                [geo],
                batch_g,
                batch_l,
                chunk_host_ptrs,
                chunk_nbytes,
                chunk_indices,
                [block_ids],
                h2d_skip_blocks,
                True,
            )
            apply_descriptors_cpu(h_dsts, h_srcs, h_sizes)

        for c in range(num_chunks):
            skip = h2d_skip_blocks[c][0]
            for b in range(blocks_per_window):
                bid = block_ids[c * blocks_per_window + b]
                for layer_idx in range(num_layers):
                    if b < skip:
                        expected = sentinel[layer_idx, bid]
                    else:
                        expected = paged_ref[layer_idx, bid]
                    if not torch.equal(paged_pool[layer_idx, bid], expected):
                        raise AssertionError(
                            f"H2D mismatch batch_layers={batch_layers} chunk={c} "
                            f"layer={layer_idx} b={b} bid={bid}"
                        )

    print("[PASS] test_dry_run_qwen3_32b_layout")


def test_dry_run_multi_layout_and_padding() -> None:
    torch.manual_seed(99)
    num_blocks = 64
    block_size = 16
    slots_per_chunk = 64
    blocks_per_window = slots_per_chunk // block_size

    # Case 1: NL_X_TWO_NB_BS_NH_HS (1), [2, NB, BS, NH, HS], kv_size=2
    num_layers_a = 4
    num_heads_a = 4
    head_size_a = 64
    elem_a = 2
    paged_a = torch.randint(
        0,
        256,
        (num_layers_a, 2, num_blocks, block_size, num_heads_a, head_size_a * elem_a),
        dtype=torch.uint8,
    )
    paged_a_ref = paged_a.clone()
    layer_bytes_a = 2 * slots_per_chunk * num_heads_a * head_size_a * elem_a

    # Case 2: NL_X_NB_BS_HS (3) with dim-0 padding, [NB, padded_elems], kv_size=1
    num_layers_b = 4
    head_size_b = 128
    elem_b = 2
    tight_elems_b = block_size * head_size_b
    padded_elems_b = tight_elems_b + 64
    paged_b = torch.randint(
        0,
        256,
        (num_layers_b, num_blocks, padded_elems_b * elem_b),
        dtype=torch.uint8,
    )
    paged_b_ref = paged_b.clone()
    layer_bytes_b = slots_per_chunk * head_size_b * elem_b

    # Interleave group A and group B by depth: depth d holds (A[d], B[d]).
    offsets_a = []
    offsets_b = []
    cursor = 0
    for depth in range(num_layers_a):
        offsets_a.append(cursor)
        cursor += layer_bytes_a
        offsets_b.append(cursor)
        cursor += layer_bytes_b
    obj_nbytes = cursor

    addrs_a = []
    ends_a = []
    addrs_b = []
    ends_b = []
    for idx in range(num_layers_a):
        pa = paged_a[idx]
        addrs_a.append(pa.data_ptr())
        ends_a.append(pa.data_ptr() + pa.nbytes)
        pb = paged_b[idx]
        addrs_b.append(pb.data_ptr())
        ends_b.append(pb.data_ptr() + pb.nbytes)

    geo_a = _dsa.DsaGroupGeometry(
        1,
        2,
        num_layers_a,
        num_blocks,
        block_size,
        num_heads_a,
        head_size_a,
        elem_a,
        0,
        slots_per_chunk,
        blocks_per_window,
        addrs_a,
        ends_a,
        offsets_a,
    )
    geo_b = _dsa.DsaGroupGeometry(
        3,
        1,
        num_layers_b,
        num_blocks,
        block_size,
        1,
        head_size_b,
        elem_b,
        padded_elems_b,
        slots_per_chunk,
        blocks_per_window,
        addrs_b,
        ends_b,
        offsets_b,
    )

    host_buf = torch.zeros(obj_nbytes, dtype=torch.uint8)
    bids_a = [3, 19, 41, 7]
    bids_b = [60, 2, 15, 33]
    entry_g = [0, 1, 0, 1, 0, 1, 0, 1]
    entry_l = [0, 0, 1, 1, 2, 2, 3, 3]

    d_dsts, d_srcs, d_sizes = _dsa.build_descriptors_dry_run(
        [geo_a, geo_b],
        entry_g,
        entry_l,
        [host_buf.data_ptr()],
        [obj_nbytes],
        [0],
        [bids_a, bids_b],
        [[0, 0]],
        False,
    )
    apply_descriptors_cpu(d_dsts, d_srcs, d_sizes)

    paged_a.zero_()
    paged_b.zero_()
    h_dsts, h_srcs, h_sizes = _dsa.build_descriptors_dry_run(
        [geo_a, geo_b],
        entry_g,
        entry_l,
        [host_buf.data_ptr()],
        [obj_nbytes],
        [0],
        [bids_a, bids_b],
        [[0, 0]],
        True,
    )
    apply_descriptors_cpu(h_dsts, h_srcs, h_sizes)

    for layer_idx in range(num_layers_a):
        for bid in bids_a:
            if not torch.equal(paged_a[layer_idx, :, bid], paged_a_ref[layer_idx, :, bid]):
                raise AssertionError(f"NL_X_TWO_NB_BS_NH_HS mismatch layer={layer_idx} bid={bid}")
        for bid in bids_b:
            got = paged_b[layer_idx, bid, : tight_elems_b * elem_b]
            ref = paged_b_ref[layer_idx, bid, : tight_elems_b * elem_b]
            pad = paged_b[layer_idx, bid, tight_elems_b * elem_b :]
            if not torch.equal(got, ref):
                raise AssertionError(f"Padded NL_X_NB_BS_HS mismatch layer={layer_idx} bid={bid}")
            if int(pad.sum().item()) != 0:
                raise AssertionError("Padding bytes were overwritten")

    # Case 3: NL_X_NB_TWO_BS_NH_HS (2), [NB, 2, BS, NH, HS]
    paged_fi = torch.randint(
        0, 256, (2, num_blocks, 2, block_size, 2, 64 * 2), dtype=torch.uint8
    )
    paged_fi_ref = paged_fi.clone()
    fi_layer_bytes = 2 * slots_per_chunk * 2 * 64 * 2
    fi_addrs = [paged_fi[0].data_ptr(), paged_fi[1].data_ptr()]
    fi_ends = [paged_fi[0].data_ptr() + paged_fi[0].nbytes, paged_fi[1].data_ptr() + paged_fi[1].nbytes]
    geo_fi = _dsa.DsaGroupGeometry(
        2, 2, 2, num_blocks, block_size, 2, 64, 2, 0, slots_per_chunk, blocks_per_window,
        fi_addrs, fi_ends, [0, fi_layer_bytes]
    )
    fi_host = torch.zeros(2 * fi_layer_bytes, dtype=torch.uint8)
    d2, s2, n2 = _dsa.build_descriptors_dry_run(
        [geo_fi], [0, 0], [0, 1], [fi_host.data_ptr()], [fi_host.nbytes], [0], [bids_a], [[0]], False
    )
    apply_descriptors_cpu(d2, s2, n2)
    paged_fi.zero_()
    d3, s3, n3 = _dsa.build_descriptors_dry_run(
        [geo_fi], [0, 0], [0, 1], [fi_host.data_ptr()], [fi_host.nbytes], [0], [bids_a], [[0]], True
    )
    apply_descriptors_cpu(d3, s3, n3)
    for layer_idx in range(2):
        for bid in bids_a:
            if not torch.equal(paged_fi[layer_idx, bid], paged_fi_ref[layer_idx, bid]):
                raise AssertionError(f"NL_X_NB_TWO_BS_NH_HS mismatch layer={layer_idx} bid={bid}")

    # Case 4: TWO_X_NL_X_NB_BS_NH_HS (9), kPerPlaneLayer (K then V tensors)
    k_tensors = torch.randint(0, 256, (2, num_blocks, block_size, 2, 64 * 2), dtype=torch.uint8)
    v_tensors = torch.randint(0, 256, (2, num_blocks, block_size, 2, 64 * 2), dtype=torch.uint8)
    k_ref = k_tensors.clone()
    v_ref = v_tensors.clone()
    sg_addrs = [
        k_tensors[0].data_ptr(),
        k_tensors[1].data_ptr(),
        v_tensors[0].data_ptr(),
        v_tensors[1].data_ptr(),
    ]
    sg_ends = [
        k_tensors[0].data_ptr() + k_tensors[0].nbytes,
        k_tensors[1].data_ptr() + k_tensors[1].nbytes,
        v_tensors[0].data_ptr() + v_tensors[0].nbytes,
        v_tensors[1].data_ptr() + v_tensors[1].nbytes,
    ]
    geo_sg = _dsa.DsaGroupGeometry(
        9, 2, 2, num_blocks, block_size, 2, 64, 2, 0, slots_per_chunk, blocks_per_window,
        sg_addrs, sg_ends, [0, fi_layer_bytes]
    )
    sg_host = torch.zeros(2 * fi_layer_bytes, dtype=torch.uint8)
    d4, s4, n4 = _dsa.build_descriptors_dry_run(
        [geo_sg], [0, 0], [0, 1], [sg_host.data_ptr()], [sg_host.nbytes], [0], [bids_a], [[0]], False
    )
    apply_descriptors_cpu(d4, s4, n4)
    k_tensors.zero_()
    v_tensors.zero_()
    d5, s5, n5 = _dsa.build_descriptors_dry_run(
        [geo_sg], [0, 0], [0, 1], [sg_host.data_ptr()], [sg_host.nbytes], [0], [bids_a], [[0]], True
    )
    apply_descriptors_cpu(d5, s5, n5)
    for layer_idx in range(2):
        for bid in bids_a:
            if not torch.equal(k_tensors[layer_idx, bid], k_ref[layer_idx, bid]):
                raise AssertionError(f"TWO_X_NL K mismatch layer={layer_idx} bid={bid}")
            if not torch.equal(v_tensors[layer_idx, bid], v_ref[layer_idx, bid]):
                raise AssertionError(f"TWO_X_NL V mismatch layer={layer_idx} bid={bid}")

    # Case 5: Single-head HND NL_X_TWO_NB_NH_BS_HS (6) with num_heads=1
    hnd_t = torch.randint(0, 256, (2, 2, num_blocks, 1, block_size, 64 * 2), dtype=torch.uint8)
    hnd_ref = hnd_t.clone()
    hnd_layer_bytes = 2 * slots_per_chunk * 1 * 64 * 2
    geo_hnd = _dsa.DsaGroupGeometry(
        6, 2, 2, num_blocks, block_size, 1, 64, 2, 0, slots_per_chunk, blocks_per_window,
        [hnd_t[0].data_ptr(), hnd_t[1].data_ptr()],
        [hnd_t[0].data_ptr() + hnd_t[0].nbytes, hnd_t[1].data_ptr() + hnd_t[1].nbytes],
        [0, hnd_layer_bytes],
    )
    hnd_host = torch.zeros(2 * hnd_layer_bytes, dtype=torch.uint8)
    d6, s6, n6 = _dsa.build_descriptors_dry_run(
        [geo_hnd], [0, 0], [0, 1], [hnd_host.data_ptr()], [hnd_host.nbytes], [0], [bids_a], [[0]], False
    )
    apply_descriptors_cpu(d6, s6, n6)
    hnd_t.zero_()
    d7, s7, n7 = _dsa.build_descriptors_dry_run(
        [geo_hnd], [0, 0], [0, 1], [hnd_host.data_ptr()], [hnd_host.nbytes], [0], [bids_a], [[0]], True
    )
    apply_descriptors_cpu(d7, s7, n7)
    for layer_idx in range(2):
        for bid in bids_a:
            if not torch.equal(hnd_t[layer_idx, :, bid], hnd_ref[layer_idx, :, bid]):
                raise AssertionError(f"Single-head HND mismatch layer={layer_idx} bid={bid}")

    print("[PASS] test_dry_run_multi_layout_and_padding")


def test_fail_fast_aborts() -> None:
    cases = [
        (
            "oob_block_id",
            """
import torch
from lmcache_layerwise import _dsa
buf = torch.zeros(4 * 16 * 256 * 2, dtype=torch.uint8)
host = torch.zeros(16 * 256 * 2, dtype=torch.uint8)
geo = _dsa.DsaGroupGeometry(13, 1, 1, 4, 16, 1, 256, 2, 4096, 16, 1, [buf.data_ptr()], [buf.data_ptr() + buf.nbytes], [0])
_dsa.build_descriptors_dry_run([geo], [0], [0], [host.data_ptr()], [host.nbytes], [0], [[4]], [[0]], False)
""",
        ),
        (
            "host_overflow",
            """
import torch
from lmcache_layerwise import _dsa
buf = torch.zeros(4 * 16 * 256 * 2, dtype=torch.uint8)
host = torch.zeros(16 * 256 * 2 - 8, dtype=torch.uint8)
geo = _dsa.DsaGroupGeometry(13, 1, 1, 4, 16, 1, 256, 2, 4096, 16, 1, [buf.data_ptr()], [buf.data_ptr() + buf.nbytes], [0])
_dsa.build_descriptors_dry_run([geo], [0], [0], [host.data_ptr()], [host.nbytes], [0], [[0]], [[0]], False)
""",
        ),
        (
            "short_block_ids",
            """
import torch
from lmcache_layerwise import _dsa
buf = torch.zeros(4 * 16 * 256 * 2, dtype=torch.uint8)
host = torch.zeros(32 * 256 * 2, dtype=torch.uint8)
geo = _dsa.DsaGroupGeometry(13, 1, 1, 4, 16, 1, 256, 2, 4096, 32, 2, [buf.data_ptr()], [buf.data_ptr() + buf.nbytes], [0])
_dsa.build_descriptors_dry_run([geo], [0], [0], [host.data_ptr()], [host.nbytes], [0], [[0]], [[0]], False)
""",
        ),
        (
            "unsupported_multihead_hnd",
            """
import torch
from lmcache_layerwise import _dsa
buf = torch.zeros(4 * 16 * 4 * 256 * 2, dtype=torch.uint8)
_dsa.DsaGroupGeometry(12, 1, 1, 4, 16, 4, 256, 2, 0, 16, 1, [buf.data_ptr()], [buf.data_ptr() + buf.nbytes], [0])
""",
        ),
    ]

    for name, snippet in cases:
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode != -signal.SIGABRT:
            raise AssertionError(
                f"fail_fast case {name}: expected SIGABRT (-6), got rc={proc.returncode}, "
                f"stderr={proc.stderr!r}"
            )
        if "[lmcache_layerwise._dsa FATAL]" not in proc.stderr:
            raise AssertionError(
                f"fail_fast case {name}: missing FATAL header in stderr={proc.stderr!r}"
            )
    print("[PASS] test_fail_fast_aborts (4/4 SIGABRT verified)")


def test_gil_release_on_cuda_event_synchronize(gpu_idx: int) -> None:
    torch.cuda.set_device(gpu_idx)
    a = torch.randn((4096, 4096), device=f"cuda:{gpu_idx}", dtype=torch.float16)
    b = torch.randn((4096, 4096), device=f"cuda:{gpu_idx}", dtype=torch.float16)
    torch.cuda.synchronize()

    ev = torch.cuda.Event(interprocess=True)
    for _ in range(80):
        _ = torch.matmul(a, b)
    ev.record(torch.cuda.current_stream())

    stop_flag = threading.Event()
    counter = [0]

    def background_python_counter() -> None:
        while not stop_flag.is_set():
            counter[0] += 1

    bg = threading.Thread(target=background_python_counter)
    bg.start()
    t0 = time.monotonic()
    ev.synchronize()
    elapsed_ms = (time.monotonic() - t0) * 1e3
    stop_flag.set()
    bg.join()

    if counter[0] < 1000:
        raise AssertionError(
            f"torch.cuda.Event.synchronize() may NOT release GIL: "
            f"elapsed={elapsed_ms:.2f} ms, bg_counter={counter[0]}"
        )
    print(
        f"[PASS] test_gil_release_on_cuda_event_synchronize: "
        f"sync={elapsed_ms:.2f} ms, bg_python_ticks={counter[0]}"
    )


def _worker_a_xproc(
    dev_path: str,
    gpu_idx: int,
    sock_path: str,
    total_bytes: int,
    num_layers: int,
    num_blocks: int,
    block_size: int,
    head_size: int,
    element_size: int,
    export_cuda_ipc: bool,
    h2d_skip_first_blocks: int,
    conn,
) -> None:
    torch.cuda.set_device(gpu_idx)
    block_bytes = block_size * head_size * element_size
    layer_bytes = num_blocks * block_bytes
    assert layer_bytes * num_layers == total_bytes

    raw = torch.empty(total_bytes, dtype=torch.uint8, device=f"cuda:{gpu_idx}")
    raw_view = raw.view(num_layers, num_blocks, block_bytes)

    ipc_payload = None
    if export_cuda_ipc:
        ipc_payload = raw.untyped_storage()._share_cuda_()

    gdr_fd = _dsa.worker_open_device(dev_path)
    set_cuda_sync_memops(raw.data_ptr())
    t0 = time.monotonic()
    mr_handle, export_fd, aligned_va, mapped_size = _dsa.worker_pin_export(
        gdr_fd, raw.data_ptr(), raw.nbytes
    )
    pin_ms = (time.monotonic() - t0) * 1e3
    base_offset = raw.data_ptr() - aligned_va

    client = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    client.connect(sock_path)
    send_fd(client, export_fd, b"MR0")
    os.close(export_fd)

    conn.send(
        {
            "pin_ms": pin_ms,
            "mapped_size": mapped_size,
            "base_offset": base_offset,
            "ipc_payload": ipc_payload,
        }
    )

    sample_blocks = conn.recv()
    sample_layers = conn.recv()

    torch.manual_seed(777)
    expected_cpu = {}
    for layer_idx in sample_layers:
        for bid in sample_blocks:
            pattern = torch.randint(0, 256, (block_bytes,), dtype=torch.uint8)
            raw_view[layer_idx, bid].copy_(pattern, non_blocking=False)
            expected_cpu[(layer_idx, bid)] = pattern
    torch.cuda.synchronize()
    conn.send("DATA_READY")

    msg = conn.recv()
    assert msg == "D2H_DONE"
    for layer_idx in sample_layers:
        for bid in sample_blocks:
            raw_view[layer_idx, bid].fill_(0x3C)
    torch.cuda.synchronize()
    conn.send("ZEROED")

    msg = conn.recv()
    assert msg == "H2D_DONE"
    torch.cuda.synchronize()
    sentinel_block = torch.full((block_bytes,), 0x3C, dtype=torch.uint8)
    for layer_idx in sample_layers:
        for block_pos, bid in enumerate(sample_blocks):
            got = raw_view[layer_idx, bid].cpu()
            if block_pos < h2d_skip_first_blocks:
                expected = sentinel_block
            else:
                expected = expected_cpu[(layer_idx, bid)]
            if not torch.equal(got, expected):
                conn.send(f"MISMATCH layer={layer_idx} pos={block_pos} bid={bid}")
                client.close()
                _dsa.worker_unpin(gdr_fd, mr_handle)
                _dsa.worker_close_device(gdr_fd)
                return
    conn.send("VERIFY_OK")

    _ = conn.recv()
    client.close()
    _dsa.worker_unpin(gdr_fd, mr_handle)
    _dsa.worker_close_device(gdr_fd)
    del raw_view
    del raw
    torch.cuda.empty_cache()
    conn.send("WORKER_DONE")


def _worker_b_xproc(
    wq_name: str,
    gpu_idx: int,
    sock_path: str,
    num_layers: int,
    num_blocks: int,
    block_size: int,
    head_size: int,
    element_size: int,
    num_sample_chunks: int,
    slots_per_chunk: int,
    import_cuda_ipc: bool,
    h2d_skip_first_blocks: int,
    conn,
) -> None:
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    srv.bind(sock_path)
    srv.listen(1)
    conn.send("LISTENING")

    peer, _ = srv.accept()
    export_fd, _ = recv_fd(peer)
    meta = conn.recv()

    ipc_storage = None
    if import_cuda_ipc and meta["ipc_payload"] is not None:
        torch.cuda.set_device(gpu_idx)
        ipc_storage = torch.UntypedStorage._new_shared_cuda(*meta["ipc_payload"])

    t0 = time.monotonic()
    bar_base = _dsa.server_mmap_export(export_fd, meta["mapped_size"])
    mmap_ms = (time.monotonic() - t0) * 1e3
    os.close(export_fd)

    block_bytes = block_size * head_size * element_size
    layer_bytes = num_blocks * block_bytes
    blocks_per_window = slots_per_chunk // block_size
    layer_chunk_bytes = slots_per_chunk * head_size * element_size
    sample_layers = list(range(num_layers))
    if num_layers > 8:
        sample_layers = [0, 1, 15, 31, 32, 47, 62, 63]

    rng = random.Random(2026)
    total_sample_blocks = num_sample_chunks * blocks_per_window
    middle_pool = rng.sample(range(1, num_blocks - 1), total_sample_blocks - 2)
    sample_blocks = middle_pool[:h2d_skip_first_blocks] + [0, num_blocks - 1] + middle_pool[h2d_skip_first_blocks:]

    conn.send(sample_blocks)
    conn.send(sample_layers)

    layer_bar_addrs = []
    layer_bar_ends = []
    layer_offsets = []
    for local_idx, layer_idx in enumerate(sample_layers):
        l_start = bar_base + meta["base_offset"] + layer_idx * layer_bytes
        layer_bar_addrs.append(l_start)
        layer_bar_ends.append(l_start + layer_bytes)
        layer_offsets.append(local_idx * layer_chunk_bytes)

    geo = _dsa.DsaGroupGeometry(
        13,
        1,
        len(sample_layers),
        num_blocks,
        block_size,
        1,
        head_size,
        element_size,
        block_size * head_size,
        slots_per_chunk,
        blocks_per_window,
        layer_bar_addrs,
        layer_bar_ends,
        layer_offsets,
    )

    queue_ctx = _dsa.DsaQueueContext.try_open(wq_name)
    if queue_ctx is None:
        raise RuntimeError(f"WQ {wq_name} returned EBUSY")

    obj_nbytes = len(sample_layers) * layer_chunk_bytes
    host_objs = []
    chunk_host_ptrs = []
    chunk_nbytes = []
    chunk_indices = []
    d2h_skip_blocks = []
    h2d_skip_blocks = []
    for c in range(num_sample_chunks):
        buf = torch.zeros(obj_nbytes, dtype=torch.uint8)
        host_objs.append(buf)
        chunk_host_ptrs.append(buf.data_ptr())
        chunk_nbytes.append(obj_nbytes)
        chunk_indices.append(c)
        d2h_skip_blocks.append([0])
        if c == 0:
            h2d_skip_blocks.append([h2d_skip_first_blocks])
        else:
            h2d_skip_blocks.append([0])

    msg = conn.recv()
    assert msg == "DATA_READY"

    t_d2h0 = time.monotonic()
    d2h_descs = _dsa.execute_dsa_layer_major_d2h(
        queue_ctx,
        [geo],
        chunk_host_ptrs,
        chunk_nbytes,
        chunk_indices,
        [sample_blocks],
        d2h_skip_blocks,
    )
    d2h_s = time.monotonic() - t_d2h0
    conn.send("D2H_DONE")

    msg = conn.recv()
    assert msg == "ZEROED"

    t_h2d0 = time.monotonic()
    h2d_descs = 0
    batch_layers = 4
    for batch_start in range(0, len(sample_layers), batch_layers):
        batch_end = min(len(sample_layers), batch_start + batch_layers)
        batch_g = []
        batch_l = []
        for local_idx in range(batch_start, batch_end):
            batch_g.append(0)
            batch_l.append(local_idx)
        h2d_descs += _dsa.execute_dsa_layer_batch_h2d(
            queue_ctx,
            [geo],
            batch_g,
            batch_l,
            chunk_host_ptrs,
            chunk_nbytes,
            chunk_indices,
            [sample_blocks],
            h2d_skip_blocks,
            True,
        )
    h2d_s = time.monotonic() - t_h2d0
    conn.send("H2D_DONE")

    verify_msg = conn.recv()
    queue_ctx.close()
    _dsa.server_munmap_export(bar_base, meta["mapped_size"])
    if ipc_storage is not None:
        del ipc_storage
        torch.cuda.ipc_collect()
        torch.cuda.empty_cache()
    peer.close()
    srv.close()
    if os.path.exists(sock_path):
        os.unlink(sock_path)

    d2h_bytes = d2h_descs * block_bytes
    h2d_bytes = h2d_descs * block_bytes
    d2h_gbps = (d2h_bytes / 1e9) / d2h_s if d2h_s > 0 else 0.0
    h2d_gbps = (h2d_bytes / 1e9) / h2d_s if h2d_s > 0 else 0.0
    conn.send(
        {
            "verify": verify_msg,
            "pin_ms": meta["pin_ms"],
            "mmap_ms": mmap_ms,
            "d2h_descs": d2h_descs,
            "h2d_descs": h2d_descs,
            "d2h_gbps": d2h_gbps,
            "h2d_gbps": h2d_gbps,
        }
    )


def run_xproc_pair(
    label: str,
    dev_path: str,
    gpu_idx: int,
    wq_name: str,
    num_layers: int,
    num_blocks: int,
    num_sample_chunks: int,
    export_cuda_ipc: bool,
    h2d_skip_first_blocks: int = 3,
) -> dict:
    ctx = mp.get_context("spawn")
    block_size = 16
    head_size = 256
    element_size = 2
    slots_per_chunk = 256
    total_bytes = num_layers * num_blocks * block_size * head_size * element_size

    sock_dir = tempfile.mkdtemp(prefix="dsa_unit_", dir="/dev/shm")
    sock_path = os.path.join(sock_dir, "mr.sock")

    parent_a, child_a = ctx.Pipe()
    parent_b, child_b = ctx.Pipe()

    proc_b = ctx.Process(
        target=_worker_b_xproc,
        args=(
            wq_name,
            gpu_idx,
            sock_path,
            num_layers,
            num_blocks,
            block_size,
            head_size,
            element_size,
            num_sample_chunks,
            slots_per_chunk,
            export_cuda_ipc,
            h2d_skip_first_blocks,
            child_b,
        ),
    )
    proc_b.start()
    assert parent_b.recv() == "LISTENING"

    proc_a = ctx.Process(
        target=_worker_a_xproc,
        args=(
            dev_path,
            gpu_idx,
            sock_path,
            total_bytes,
            num_layers,
            num_blocks,
            block_size,
            head_size,
            element_size,
            export_cuda_ipc,
            h2d_skip_first_blocks,
            child_a,
        ),
    )
    proc_a.start()

    meta = parent_a.recv()
    parent_b.send(meta)
    sample_blocks = parent_b.recv()
    sample_layers = parent_b.recv()
    parent_a.send(sample_blocks)
    parent_a.send(sample_layers)

    assert parent_a.recv() == "DATA_READY"
    parent_b.send("DATA_READY")
    assert parent_b.recv() == "D2H_DONE"
    parent_a.send("D2H_DONE")
    assert parent_a.recv() == "ZEROED"
    parent_b.send("ZEROED")
    assert parent_b.recv() == "H2D_DONE"
    parent_a.send("H2D_DONE")

    verify_msg = parent_a.recv()
    parent_b.send(verify_msg)
    summary = parent_b.recv()
    parent_a.send("CLEANUP")
    assert parent_a.recv() == "WORKER_DONE"

    proc_a.join(timeout=30)
    proc_b.join(timeout=30)
    os.rmdir(sock_dir)

    if proc_a.exitcode != 0 or proc_b.exitcode != 0:
        raise AssertionError(
            f"{label} child exited non-zero: a={proc_a.exitcode} b={proc_b.exitcode}"
        )
    if summary["verify"] != "VERIFY_OK":
        raise AssertionError(f"{label} failed: {summary}")
    print(
        f"[PASS] {label}: total={total_bytes / (1024**3):.2f} GiB "
        f"pin={summary['pin_ms']:.2f} ms mmap={summary['mmap_ms']:.2f} ms "
        f"descs={summary['d2h_descs']} d2h={summary['d2h_gbps']:.2f} GB/s "
        f"h2d={summary['h2d_gbps']:.2f} GB/s"
    )
    return summary


def _worker_b_dual_gpu(
    wq_names: list[str],
    sock_paths: list[str],
    num_layers: int,
    num_blocks: int,
    block_size: int,
    head_size: int,
    element_size: int,
    num_sample_chunks: int,
    slots_per_chunk: int,
    rounds: int,
    conn,
) -> None:
    servers = []
    for path in sock_paths:
        if os.path.exists(path):
            os.unlink(path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        srv.bind(path)
        srv.listen(1)
        servers.append(srv)
    conn.send("LISTENING")

    peers = []
    export_fds = []
    for srv in servers:
        peer, _ = srv.accept()
        fd, _ = recv_fd(peer)
        peers.append(peer)
        export_fds.append(fd)

    metas = conn.recv()
    bar_bases = []
    for idx in range(2):
        bar_base = _dsa.server_mmap_export(export_fds[idx], metas[idx]["mapped_size"])
        os.close(export_fds[idx])
        bar_bases.append(bar_base)

    block_bytes = block_size * head_size * element_size
    layer_bytes = num_blocks * block_bytes
    blocks_per_window = slots_per_chunk // block_size
    layer_chunk_bytes = slots_per_chunk * head_size * element_size
    sample_layers = list(range(num_layers))
    total_sample_blocks = num_sample_chunks * blocks_per_window

    sample_blocks_per_rank = []
    for idx in range(2):
        rng = random.Random(3000 + idx)
        sample_blocks_per_rank.append(rng.sample(range(num_blocks), total_sample_blocks))
    conn.send(sample_blocks_per_rank)
    conn.send(sample_layers)

    geos = []
    queues = []
    host_objs_per_rank = []
    ptrs_per_rank = []
    nbytes_per_rank = []
    indices_per_rank = []
    skips_per_rank = []
    obj_nbytes = num_layers * layer_chunk_bytes

    for idx in range(2):
        layer_bar_addrs = []
        layer_bar_ends = []
        layer_offsets = []
        for layer_idx in range(num_layers):
            l_start = bar_bases[idx] + metas[idx]["base_offset"] + layer_idx * layer_bytes
            layer_bar_addrs.append(l_start)
            layer_bar_ends.append(l_start + layer_bytes)
            layer_offsets.append(layer_idx * layer_chunk_bytes)
        geo = _dsa.DsaGroupGeometry(
            13,
            1,
            num_layers,
            num_blocks,
            block_size,
            1,
            head_size,
            element_size,
            block_size * head_size,
            slots_per_chunk,
            blocks_per_window,
            layer_bar_addrs,
            layer_bar_ends,
            layer_offsets,
        )
        qctx = _dsa.DsaQueueContext.try_open(wq_names[idx])
        if qctx is None:
            raise RuntimeError(f"WQ {wq_names[idx]} returned EBUSY")
        geos.append(geo)
        queues.append(qctx)

        h_objs = []
        h_ptrs = []
        h_nbytes = []
        h_indices = []
        h_skips = []
        for c in range(num_sample_chunks):
            buf = torch.zeros(obj_nbytes, dtype=torch.uint8)
            h_objs.append(buf)
            h_ptrs.append(buf.data_ptr())
            h_nbytes.append(obj_nbytes)
            h_indices.append(c)
            h_skips.append([0])
        host_objs_per_rank.append(h_objs)
        ptrs_per_rank.append(h_ptrs)
        nbytes_per_rank.append(h_nbytes)
        indices_per_rank.append(h_indices)
        skips_per_rank.append(h_skips)

    assert conn.recv() == "DATA_READY"

    barrier = threading.Barrier(2)
    errors = []

    def thread_fn(rank: int, do_h2d: bool) -> None:
        try:
            barrier.wait()
            for _ in range(rounds):
                if not do_h2d:
                    _dsa.execute_dsa_layer_major_d2h(
                        queues[rank],
                        [geos[rank]],
                        ptrs_per_rank[rank],
                        nbytes_per_rank[rank],
                        indices_per_rank[rank],
                        [sample_blocks_per_rank[rank]],
                        skips_per_rank[rank],
                    )
                else:
                    for batch_start in range(0, num_layers, 4):
                        batch_end = min(num_layers, batch_start + 4)
                        bg = []
                        bl = []
                        for l_idx in range(batch_start, batch_end):
                            bg.append(0)
                            bl.append(l_idx)
                        _dsa.execute_dsa_layer_batch_h2d(
                            queues[rank],
                            [geos[rank]],
                            bg,
                            bl,
                            ptrs_per_rank[rank],
                            nbytes_per_rank[rank],
                            indices_per_rank[rank],
                            [sample_blocks_per_rank[rank]],
                            skips_per_rank[rank],
                            True,
                        )
        except BaseException as exc:
            errors.append(exc)

    d_threads = [
        threading.Thread(target=thread_fn, args=(0, False)),
        threading.Thread(target=thread_fn, args=(1, False)),
    ]
    for t in d_threads:
        t.start()
    for t in d_threads:
        t.join()
    if errors:
        raise errors[0]
    conn.send("D2H_DONE")

    assert conn.recv() == "ZEROED"
    h_threads = [
        threading.Thread(target=thread_fn, args=(0, True)),
        threading.Thread(target=thread_fn, args=(1, True)),
    ]
    for t in h_threads:
        t.start()
    for t in h_threads:
        t.join()
    if errors:
        raise errors[0]
    conn.send("H2D_DONE")

    verify_msgs = conn.recv()
    for idx in range(2):
        queues[idx].close()
        _dsa.server_munmap_export(bar_bases[idx], metas[idx]["mapped_size"])
        peers[idx].close()
        servers[idx].close()
        if os.path.exists(sock_paths[idx]):
            os.unlink(sock_paths[idx])
    conn.send({"verify": verify_msgs})


def run_dual_gpu_concurrent(
    dev_path: str, gpu0: int, wq0: str, gpu1: int, wq1: str
) -> None:
    ctx = mp.get_context("spawn")
    num_layers = 16
    num_blocks = 1024
    block_size = 16
    head_size = 256
    element_size = 2
    slots_per_chunk = 256
    num_sample_chunks = 16
    rounds = 10
    total_bytes = num_layers * num_blocks * block_size * head_size * element_size

    sock_dir = tempfile.mkdtemp(prefix="dsa_dual_", dir="/dev/shm")
    sock_paths = [
        os.path.join(sock_dir, "mr0.sock"),
        os.path.join(sock_dir, "mr1.sock"),
    ]
    parent_a0, child_a0 = ctx.Pipe()
    parent_a1, child_a1 = ctx.Pipe()
    parent_b, child_b = ctx.Pipe()

    proc_b = ctx.Process(
        target=_worker_b_dual_gpu,
        args=(
            [wq0, wq1],
            sock_paths,
            num_layers,
            num_blocks,
            block_size,
            head_size,
            element_size,
            num_sample_chunks,
            slots_per_chunk,
            rounds,
            child_b,
        ),
    )
    proc_b.start()
    assert parent_b.recv() == "LISTENING"

    proc_a0 = ctx.Process(
        target=_worker_a_xproc,
        args=(
            dev_path,
            gpu0,
            sock_paths[0],
            total_bytes,
            num_layers,
            num_blocks,
            block_size,
            head_size,
            element_size,
            False,
            0,
            child_a0,
        ),
    )
    proc_a1 = ctx.Process(
        target=_worker_a_xproc,
        args=(
            dev_path,
            gpu1,
            sock_paths[1],
            total_bytes,
            num_layers,
            num_blocks,
            block_size,
            head_size,
            element_size,
            False,
            0,
            child_a1,
        ),
    )
    proc_a0.start()
    proc_a1.start()

    meta0 = parent_a0.recv()
    meta1 = parent_a1.recv()
    parent_b.send([meta0, meta1])
    sample_blocks_per_rank = parent_b.recv()
    sample_layers = parent_b.recv()

    parent_a0.send(sample_blocks_per_rank[0])
    parent_a0.send(sample_layers)
    parent_a1.send(sample_blocks_per_rank[1])
    parent_a1.send(sample_layers)

    assert parent_a0.recv() == "DATA_READY"
    assert parent_a1.recv() == "DATA_READY"
    parent_b.send("DATA_READY")

    assert parent_b.recv() == "D2H_DONE"
    parent_a0.send("D2H_DONE")
    parent_a1.send("D2H_DONE")

    assert parent_a0.recv() == "ZEROED"
    assert parent_a1.recv() == "ZEROED"
    parent_b.send("ZEROED")

    assert parent_b.recv() == "H2D_DONE"
    parent_a0.send("H2D_DONE")
    parent_a1.send("H2D_DONE")

    v0 = parent_a0.recv()
    v1 = parent_a1.recv()
    parent_b.send([v0, v1])
    summary = parent_b.recv()

    parent_a0.send("CLEANUP")
    parent_a1.send("CLEANUP")
    assert parent_a0.recv() == "WORKER_DONE"
    assert parent_a1.recv() == "WORKER_DONE"

    proc_a0.join(timeout=30)
    proc_a1.join(timeout=30)
    proc_b.join(timeout=30)
    os.rmdir(sock_dir)

    if proc_a0.exitcode != 0 or proc_a1.exitcode != 0 or proc_b.exitcode != 0:
        raise AssertionError(
            f"dual_gpu child failed: a0={proc_a0.exitcode} a1={proc_a1.exitcode} b={proc_b.exitcode}"
        )
    if summary["verify"] != ["VERIFY_OK", "VERIFY_OK"]:
        raise AssertionError(f"dual_gpu verify failed: {summary}")
    print(
        f"[PASS] run_dual_gpu_concurrent: single-server 2-thread "
        f"(gpu{gpu0}+{wq0} & gpu{gpu1}+{wq1}, {rounds} rounds each)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cpu-only", "full"], default="cpu-only")
    parser.add_argument("--dev-path", default="/dev/gdrdrv_xproc")
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--wq", default="wq12.0")
    parser.add_argument("--gpu2", type=int, default=7)
    parser.add_argument("--wq2", default="wq14.0")
    parser.add_argument("--skip-63gb", action="store_true")
    args = parser.parse_args()

    test_format_whitelist()
    test_dry_run_qwen3_32b_layout()
    test_dry_run_multi_layout_and_padding()
    test_fail_fast_aborts()

    if args.mode == "cpu-only":
        print("ALL CPU-ONLY SUB-STEP 3.1 CHECKS PASSED")
        return

    test_gil_release_on_cuda_event_synchronize(args.gpu)
    run_xproc_pair(
        label="xproc_l2td_256mb",
        dev_path=args.dev_path,
        gpu_idx=args.gpu,
        wq_name=args.wq,
        num_layers=64,
        num_blocks=512,
        num_sample_chunks=16,
        export_cuda_ipc=True,
    )
    if not args.skip_63gb:
        run_xproc_pair(
            label="xproc_62_93gb_cuda_ipc_coexist",
            dev_path=args.dev_path,
            gpu_idx=args.gpu,
            wq_name=args.wq,
            num_layers=64,
            num_blocks=128887,
            num_sample_chunks=32,
            export_cuda_ipc=True,
        )
    run_dual_gpu_concurrent(
        args.dev_path, args.gpu, args.wq, args.gpu2, args.wq2
    )
    print("ALL FULL HARDWARE SUB-STEP 3.1 CHECKS PASSED")


if __name__ == "__main__":
    main()
