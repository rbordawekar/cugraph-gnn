# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import pytest
import tempfile
from types import SimpleNamespace

import cugraph_pyg.tensor.dist_tensor as dist_tensor_module
from cugraph_pyg.tensor import DistTensor, DistEmbedding
from cugraph_pyg.utils.imports import import_optional, MissingModule
from pylibwholegraph.torch.initialize import init as wm_init
from pylibwholegraph.binding.wholememory_binding import finalize as wm_finalize

torch = import_optional("torch")
pylibwholegraph = import_optional("pylibwholegraph")


@pytest.mark.skipif(isinstance(torch, MissingModule), reason="torch not available")
@pytest.mark.parametrize(
    ("width", "byte_budget", "row_limit"), [(None, 8, 32), (4, 32, 32), (4, 1024, 2)]
)
def test_nvme_global_tensor_scatter_batches(monkeypatch, width, byte_budget, row_limit):
    features = torch.arange(8, dtype=torch.float32)
    if width is not None:
        features = torch.arange(16 * width, dtype=torch.float32).reshape(8, 2 * width)
        features = features[:, ::2]

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(dist_tensor_module, "_NVME_SCATTER_BATCH_BYTES", byte_budget)
    monkeypatch.setattr(dist_tensor_module, "_NVME_SCATTER_BATCH_ROWS", row_limit)

    reductions, synchronized = [], []

    def reduce_max(count, op):
        assert op == torch.distributed.ReduceOp.MAX
        reductions.append(count.item())
        count.fill_(5)

    monkeypatch.setattr(
        dist_tensor_module,
        "torch",
        SimpleNamespace(
            Tensor=torch.Tensor,
            int64=torch.int64,
            arange=lambda *args, dtype, device: torch.arange(*args, dtype=dtype),
            tensor=lambda value, dtype, device: torch.tensor(value, dtype=dtype),
            empty=torch.empty,
            distributed=SimpleNamespace(
                all_reduce=reduce_max, ReduceOp=torch.distributed.ReduceOp
            ),
        ),
    )
    monkeypatch.setattr(
        dist_tensor_module, "synchronize_stream_and_barrier", synchronized.append
    )
    comm = SimpleNamespace(get_size=lambda: 3)
    calls = [[], [], []]

    def scatter(values, indices):
        assert values.is_contiguous()
        torch.testing.assert_close(values, features[indices])
        calls[rank].append(indices.tolist())

    for rank, (start, rows) in enumerate([(0, 5), (5, 3), (8, 0)]):
        backing = SimpleNamespace(
            shape=features.shape,
            dtype=features.dtype,
            get_comm=lambda: comm,
            scatter=scatter,
            wmb_tensor=SimpleNamespace(
                get_local_entry_start=lambda: start, get_local_entry_count=lambda: rows
            ),
        )
        monkeypatch.setattr(
            dist_tensor_module, "create_wg_dist_tensor", lambda *args, **kwargs: backing
        )
        DistTensor.from_tensor(features, device="nvme")

    assert reductions == [5, 3, 0]
    assert calls == [[[0, 1], [2, 3], [4]], [[5, 6], [7], []], [[], [], []]]
    assert synchronized == [comm, comm, comm]


def run_test_dist_tensor_creation(rank, world_size, device, clx, dtype):
    """Test basic DistTensor creation from a tensor"""
    torch.cuda.set_device(rank)

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    torch.distributed.init_process_group("nccl", rank=rank, world_size=world_size)

    wm_init(rank, world_size, rank, world_size)

    dtype = getattr(torch, dtype)

    # Create a distributed tensor
    if rank == 0:
        features = torch.randn(world_size * 100 * 10, dtype=dtype, device="cuda")
        torch.distributed.broadcast(features, src=0)
    else:
        features = torch.zeros(world_size * 100 * 10, dtype=dtype, device="cuda")
        torch.distributed.broadcast(features, src=0)
    torch.distributed.barrier()  # helps catch errors

    features = features.reshape((-1, 10)).to(device)

    dist_tensor = clx.from_tensor(tensor=features, device=device)
    assert dist_tensor.shape == features.shape
    assert dist_tensor.dtype == features.dtype
    assert dist_tensor.device == device

    torch.distributed.barrier()  # helps catch errors

    ix = torch.randint(0, features.shape[0], (10,))
    assert torch.allclose(features[ix].cpu().float(), dist_tensor[ix].cpu().float())

    wm_finalize()
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    isinstance(pylibwholegraph, MissingModule), reason="wholegraph not available"
)
@pytest.mark.skipif(isinstance(torch, MissingModule), reason="torch not available")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("clx", [DistTensor, DistEmbedding])
@pytest.mark.mg
def test_dist_tensor_creation(device, clx, dtype):
    world_size = torch.cuda.device_count()

    # simulate torchrun call
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)

    torch.multiprocessing.spawn(
        run_test_dist_tensor_creation,
        args=(world_size, device, clx, dtype),
        nprocs=world_size,
    )


def run_test_dist_tensor_from_file(rank, world_size, device, clx, dtype):
    """Test DistTensor creation from file"""
    torch.cuda.set_device(rank)

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    torch.distributed.init_process_group("nccl", rank=rank, world_size=world_size)

    wm_init(rank, world_size, rank, world_size)

    dtype = getattr(torch, dtype)

    # Create test data
    features = torch.arange(0, world_size * 1000)
    features = features.reshape((features.numel() // 100, 100)).to(dtype)

    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
        file_path = f.name
    import pyarrow
    import pyarrow.parquet as parquet

    parquet.write_table(
        pyarrow.table(
            {
                f"feature_{index}": features[:, index].numpy()
                for index in range(features.shape[1])
            }
        ),
        file_path,
    )

    # Load distributed tensor
    torch.distributed.barrier()
    print(f"loading from {file_path}...")
    dist_tensor = clx.from_file(
        file_path,
        device=device,
        dtype=features.dtype,
        file_format="parquet",
        fail_on_dtype_mismatch=True,
    )
    print("loaded...")
    assert dist_tensor.shape == features.shape
    assert dist_tensor.dtype == features.dtype
    assert dist_tensor.device == device

    ix = torch.randperm(features.shape[0])[:10]
    assert torch.allclose(features[ix].cpu().float(), dist_tensor[ix].cpu().float())

    torch.distributed.barrier()
    # Clean up
    os.unlink(file_path)

    wm_finalize()
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    isinstance(pylibwholegraph, MissingModule), reason="wholegraph not available"
)
@pytest.mark.skipif(isinstance(torch, MissingModule), reason="torch not available")
@pytest.mark.parametrize("dtype", ["float32"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("clx", [DistTensor, DistEmbedding])
@pytest.mark.mg
def test_dist_tensor_from_file(device, clx, dtype):
    world_size = torch.cuda.device_count()

    # simulate torchrun call
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)

    torch.multiprocessing.spawn(
        run_test_dist_tensor_from_file,
        args=(world_size, device, clx, dtype),
        nprocs=world_size,
    )


def run_test_dist_tensor_invalid_cases(rank, world_size):
    """Test DistTensor creation with invalid cases"""
    torch.cuda.set_device(rank)

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"
    torch.distributed.init_process_group("nccl", rank=rank, world_size=world_size)

    wm_init(rank, world_size, rank, world_size)

    # Test invalid shape
    with pytest.raises(ValueError):
        DistTensor(shape=[1, 2, 3])  # 3D shape not supported

    # Test missing required parameters
    with pytest.raises(ValueError):
        DistTensor()  # Missing both shape and src

    # Test invalid source
    with pytest.raises(ValueError):
        DistTensor(src="invalid.txt")  # Unsupported file format

    wm_finalize()
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    isinstance(pylibwholegraph, MissingModule), reason="wholegraph not available"
)
@pytest.mark.skipif(isinstance(torch, MissingModule), reason="torch not available")
@pytest.mark.mg
def test_dist_tensor_invalid_cases():
    world_size = torch.cuda.device_count()

    # simulate torchrun call
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)

    torch.multiprocessing.spawn(
        run_test_dist_tensor_invalid_cases,
        args=(world_size,),
        nprocs=world_size,
    )
