import atexit
import os, sys
import gc
import warnings
from argparse import ArgumentParser
from datetime import timedelta

from feature_loading import (
    SCADA_ACCESS_MODES,
    FEATURE_STORAGE_LOCATIONS,
    get_feature_tensor_metadata,
    get_wholememory_location,
    load_feature_tensor,
)
from performance_timing import CudaEventAccumulator, TimingAccumulator

import json
from torch import Tensor

import re

import shutil
import torch
import torch.nn.functional as F

import torch.nn as nn

from cugraph_pyg.loader import NeighborLoader, LinkNeighborLoader
from tqdm import tqdm

from torch_geometric import EdgeIndex
from torch_geometric.datasets import MovieLens

from torch_geometric.nn import SAGEConv,  to_hetero, GraphConv, GATConv, Linear, GATv2Conv, TransformerConv
from torch.nn import  Dropout, LayerNorm, LazyLinear
from torch_geometric.nn.models import SGFormer 
from torch_geometric.nn.norm import GraphNorm
from torch.nn.parallel import DistributedDataParallel as DDP

from cugraph_pyg.data import GraphStore, FeatureStore
from cugraph_pyg.tensor import DistMatrix
from pylibwholegraph.torch.initialize import (
    finalize as wm_finalize,
    is_rmm_enabled as wm_is_rmm_enabled,
    set_rmm_enabled as wm_set_rmm_enabled,
)


import gc
import math
import random

from typing import Tuple
import copy
import pynvml
import glob

from rmm.allocators.torch import rmm_torch_allocator

import cudf

from pylibcugraph import betweenness_centrality


class _TimedZipPairs:
    """Pair aligned views from independent iterators, timing both next calls."""

    def __init__(self, iterator1, iterator2, wall_timing, component):
        self._zip = zip(iterator1, iterator2)
        self._wall_timing = wall_timing
        self._component = component

    def __iter__(self):
        return self

    def __next__(self):
        with self._wall_timing.measure_wall(self._component):
            return next(self._zip)


def clear_memory():
    torch.cuda.empty_cache()
    gc.collect()

def init_pytorch_worker(global_rank, local_rank, world_size, cugraph_id):
    global _cugraph_comms_initialized, _wholegraph_initialized
    global _rmm_memory_resource
    import rmm
    import cupy
    cupy.cuda.Device(local_rank).use()
    torch.cuda.set_device(local_rank)

    rmm.reinitialize(devices=[local_rank])
    # GB200 systems have coherent CPU/GPU memory. Make RMM managed memory the
    # backing resource for cuDF, CuPy, and PyTorch allocations so long-lived
    # graph data can migrate instead of being fixed in host or device memory.
    _rmm_memory_resource = rmm.mr.ManagedMemoryResource()
    rmm.mr.set_current_device_resource(_rmm_memory_resource)

    from rmm.allocators.cupy import rmm_cupy_allocator
    cupy.cuda.set_allocator(rmm_cupy_allocator)
    from pylibcugraph.comms import cugraph_comms_init
    print(
        f"[rank={global_rank}] entering cugraph_comms_init("
        f"world_size={world_size}, local_rank={local_rank})",
        flush=True,
    )
    cugraph_comms_init(
        rank=global_rank, world_size=world_size, uid=cugraph_id, device=local_rank
    )
    print(f"[rank={global_rank}] completed cugraph_comms_init", flush=True)
    _cugraph_comms_initialized = True
    from pylibwholegraph.torch.initialize import init as wm_init
    print(
        f"[rank={global_rank}] entering wm_init("
        f"world_size={world_size}, local_rank={local_rank}, "
        f"device_count={torch.cuda.device_count()})",
        flush=True,
    )
    wm_init(global_rank, world_size, local_rank, torch.cuda.device_count())
    print(f"[rank={global_rank}] completed wm_init", flush=True)

    wm_set_rmm_enabled(True)
    if not wm_is_rmm_enabled():
        raise RuntimeError("WholeMemory failed to enable RMM allocation")

    _wholegraph_initialized = True


_distributed_cleanup_complete = False
_cugraph_comms_initialized = False
_wholegraph_initialized = False
_rmm_memory_resource = None


def cleanup_distributed():
    """Shut down cuGraph, WholeGraph, and PyTorch distributed state."""
    global _distributed_cleanup_complete
    global _cugraph_comms_initialized, _wholegraph_initialized
    if _distributed_cleanup_complete:
        return

    cleanup_errors = []
    if _cugraph_comms_initialized:
        try:
            from pylibcugraph.comms import cugraph_comms_shutdown
            cugraph_comms_shutdown()
        except Exception as exc:
            cleanup_errors.append(f"cuGraph communications: {exc}")
        finally:
            _cugraph_comms_initialized = False

    if _wholegraph_initialized:
        try:
            # WholeGraph may destroy the process group as part of finalize.
            wm_finalize()
        except Exception as exc:
            cleanup_errors.append(f"WholeGraph communications: {exc}")
        finally:
            _wholegraph_initialized = False

    try:
        if (torch.distributed.is_available()
                and torch.distributed.is_initialized()):
            torch.distributed.destroy_process_group()
    except Exception as exc:
        cleanup_errors.append(f"PyTorch process group: {exc}")

    _distributed_cleanup_complete = True
    if cleanup_errors:
        warnings.warn("Distributed cleanup encountered errors: "
                      + "; ".join(cleanup_errors))

def _get_rank_parquet_shards(directory, rank, world_size):
    if world_size < 1:
        raise ValueError("world_size must be at least 1")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")

    all_files = sorted(glob.glob(os.path.join(directory, "*.parquet")))
    if not all_files:
        raise FileNotFoundError(f"No Parquet shards found in {directory}")
    shards_per_rank, remainder = divmod(len(all_files), world_size)
    start = rank * shards_per_rank + min(rank, remainder)
    stop = start + shards_per_rank + (rank < remainder)
    return all_files[start:stop], all_files


def _load_parquet_shards(files, all_files, columns):
    # A rank can receive no shards when world_size exceeds the shard count. Read
    # one schema-bearing file and slice it to zero rows in that case.
    read_files = files if files else [all_files[0]]

    # cuDF and CuPy use the RMM managed-memory resource configured at startup.
    # DLPack preserves that allocation without staging through host memory.
    frame = cudf.read_parquet(read_files, columns=columns)
    if not files:
        frame = frame.head(0)

    tensor = torch.utils.dlpack.from_dlpack(frame.to_dlpack())
    current_device = torch.device("cuda", torch.cuda.current_device())
    assert tensor.device == current_device

    return tensor


def load_edge_index_from_directory(directory, rank, world_size):
    files, all_files = _get_rank_parquet_shards(directory, rank, world_size)
    return _load_parquet_shards(
        files, all_files, columns=["src", "dst"]
    ).T.contiguous()


def _start_round_robin_load(rank):
    if args.round_robin_load and rank > 0:
        torch.distributed.recv(torch.zeros(1, device="cuda"), src=rank - 1)


def _finish_round_robin_load(rank, world_size):
    if args.round_robin_load and rank < world_size - 1:
        gc.collect()
        torch.distributed.send(torch.zeros(1, device="cuda"), dst=rank + 1)


def _random_edge_subset(edge_index, max_edges):
    if max_edges is None:
        return edge_index

    indices = torch.randint(
        edge_index.shape[1],
        (max_edges,),
        device=edge_index.device,
    )
    return edge_index[:, indices]


def _make_cpu_dist_edge_indices(train_edge_index, test_edge_index):
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    local_num_edges = train_edge_index.shape[1] + test_edge_index.shape[1]

    local_size = torch.tensor(
        local_num_edges, device="cuda", dtype=torch.int64
    )
    sizes = torch.empty(world_size, device="cuda", dtype=torch.int64)
    torch.distributed.all_gather_into_tensor(sizes, local_size)
    global_num_edges = int(sizes.sum())
    offset = int(sizes[:rank].sum()) if rank > 0 else 0

    # DistMatrix represents COO columns and rows as equal-length distributed
    # tensors, so both dimensions are the global edge count.
    matrix_shape = (global_num_edges, global_num_edges)
    edge_index = DistMatrix(
        shape=matrix_shape,
        dtype=train_edge_index.dtype,
        device="cpu",
        format="coo",
    )

    train_end = offset + train_edge_index.shape[1]
    train_indices = torch.arange(
        offset, train_end, device=train_edge_index.device
    )
    edge_index[train_indices] = train_edge_index
    del train_indices

    test_end = train_end + test_edge_index.shape[1]
    test_indices = torch.arange(
        train_end, test_end, device=test_edge_index.device
    )
    edge_index[test_indices] = test_edge_index
    del test_indices

    reverse_edge_index = edge_index.transpose(view=True)

    return edge_index, reverse_edge_index


def load_graph_data(dataset_path, feature_storage_location, scada_access_mode):
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    stage_start_event = torch.cuda.Event(enable_timing=True)
    stage_end_event = torch.cuda.Event(enable_timing=True)

    #----------------------------------------------------------
    # Step 1: Metadata processing

    stage_start_event.record()
    
    print("Loading metadata")
    with open(os.path.join(dataset_path, "metadata.json"), "r") as f:
        meta = json.load(f)

    num_nodes = meta["num_nodes"]
    node_types = ["customer", "product"]
    edge_types = [
        ("customer", "purchased", "product"),
        ("product", "rev_purchased", "customer"),
    ]
    metadata = (node_types, edge_types)
    del meta

    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():1 Metadata loading time: {elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------

    #----------------------------------------------------------
    # Step 2: Round-robin loading

    stage_start_event.record()

    _start_round_robin_load(rank)
    print(f"RANK {rank}: Loading edge index")
    train_edge_index = load_edge_index_from_directory(
        directory=os.path.join(dataset_path, "train_edges"),
        rank=rank,
        world_size=world_size,
    )
    test_edge_index = load_edge_index_from_directory(
        directory=os.path.join(dataset_path, "test_edges"),
        rank=rank,
        world_size=world_size,
    )
    _finish_round_robin_load(rank, world_size)
    torch.distributed.barrier()

    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():2 Round-robin loading time: {elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------
    
    #----------------------------------------------------------
    # Step 4: Compute edge weights

    stage_start_event.record()
    
    edge_weight = torch.empty(
        train_edge_index.shape[1] + test_edge_index.shape[1],
        dtype=torch.float32,
        device=device,
    )
    edge_weight[:train_edge_index.shape[1]] = random.random()

    edge_weight[train_edge_index.shape[1]:] = random.random()

    eli_train = _random_edge_subset(train_edge_index, args.max_train_iter * batch_size)
    eli_test = _random_edge_subset(test_edge_index, args.max_test_iter * batch_size)
    print(
        f"Rank {rank}: sampled train/test edge shapes: "
        f"{eli_train.shape[1]}, {eli_test.shape[1]}"
    )

    edge_index, reverse_edge_index = _make_cpu_dist_edge_indices(
        train_edge_index, test_edge_index
    )
    del train_edge_index
    del test_edge_index

    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():4 Edge Compute Time: {elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------
    
    #----------------------------------------------------------
    # Step 5: Create Graph Store
    
    print(f"RANK {rank}: Creating graph store")

    stage_start_event.record()
    
    graph_store = GraphStore()
    graph_store[
        edge_types[0],
        "coo",
        False,
        (num_nodes["customer"], num_nodes["product"]),
    ] = edge_index
    del edge_index
    graph_store[
        edge_types[1],
        "coo",
        False,
        (num_nodes["product"], num_nodes["customer"]),
    ] = reverse_edge_index
    del reverse_edge_index

    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():5 Graph Store Create time: {elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------

    #----------------------------------------------------------
    # Step 6: Create Feature Store

    print(f"RANK {rank}: Creating feature store")

    stage_start_event.record()
    
    wholememory_location = get_wholememory_location(feature_storage_location)
    feature_store_kwargs = {"location": wholememory_location}
    if feature_storage_location == "nvme":
        feature_store_kwargs["gpu_process_id"] = torch.cuda.current_device()
    feature_store = FeatureStore(**feature_store_kwargs)

    # Load edge weights first - after they're saved in the feature store
    # we can safely finalize the graph store.
    feature_store[edge_types[0], "edge_weight", None] = edge_weight
    feature_store[edge_types[1], "edge_weight", None] = edge_weight
    del edge_weight
    graph_store.finalize(
        weight_attr=(feature_store, 'edge_weight'),
        time_attr=None,
    )
    gc.collect()

    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():6 Feature Store create time: {elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------

    #----------------------------------------------------------
    # Step 7: Populating feature stores with tensors

    stage_start_event.record()
    population_timing = TimingAccumulator()

    with population_timing.measure_wall("metadata"):
        customer_feature_metadata = get_feature_tensor_metadata(
            os.path.join(dataset_path, "customer_features")
        )
        product_feature_metadata = get_feature_tensor_metadata(
            os.path.join(dataset_path, "product_features")
        )
    customer_feature_dim = customer_feature_metadata.shape[1]
    product_feature_dim = product_feature_metadata.shape[1]

    with population_timing.measure_wall("customer_load"):
        load_feature_tensor(
            feature_store=feature_store,
            group_name="customer",
            metadata=customer_feature_metadata,
            rank=rank,
            world_size=world_size,
            feature_storage_location=feature_storage_location,
            scada_access_mode=scada_access_mode,
        )
    with population_timing.measure_wall("customer_barrier"):
        torch.distributed.barrier()

    with population_timing.measure_wall("product_load"):
        load_feature_tensor(
            feature_store=feature_store,
            group_name="product",
            metadata=product_feature_metadata,
            rank=rank,
            world_size=world_size,
            feature_storage_location=feature_storage_location,
            scada_access_mode=scada_access_mode,
        )
    with population_timing.measure_wall("product_barrier"):
        torch.distributed.barrier()

    print(f"Finished loading graph data on rank {rank}")
    
    stage_end_event.record()
    torch.cuda.synchronize()
    
    elapsed_time_ms = stage_start_event.elapsed_time(stage_end_event)
    print(f"load_graph_data():7 FeatureStore Tensor Population time: {elapsed_time_ms:.3f} ms")
    population_timing.emit(
        rank=rank,
        scope="feature_population",
        backend=feature_storage_location,
        metric="host_wall",
    )
    #----------------------------------------------------------

    feature_dims = {
        "customer": customer_feature_dim,
        "product": product_feature_dim,
    }
    return (
        eli_train,
        eli_test,
        feature_store,
        graph_store,
        metadata,
        feature_dims,
    )


def get_node_list(edge_index, sampling_factor=0.4):
    # We do not want to select disconnected nodes, so we pull from the edgelist.
    nodes = torch.unique(edge_index[1])

    sampled_nodes = nodes[
        torch.randperm(len(nodes), device=nodes.device)[
            :int(len(nodes) * sampling_factor)
        ]
    ]
    nodes = torch.concat([nodes, sampled_nodes])
    
    # Synchronize node list size across ranks
    local_size = torch.tensor([len(nodes)], device=torch.device(torch.cuda.current_device()))
    
    # Get minimum size across all ranks
    min_size = local_size.detach().clone()
    torch.distributed.all_reduce(min_size, op=torch.distributed.ReduceOp.MIN)
    
    # Truncate to minimum size so all ranks have same number of nodes
    nodes = nodes[:min_size.item()]
    
    if global_rank == 0:
        print(f"Synchronized node list size: {min_size.item()} nodes per rank")
    nodes = torch.cat([
        nodes[torch.randperm(len(nodes), device=nodes.device)]
        for _ in range(10)
    ])
    return nodes

def create_graph_loaders(eli_train, eli_test, feature_store, graph_store,
                         num_neighbors, sampling_factor):
    node1= "customer"
    node2= "product"
    verb= "purchased"

    print("++++++++++++++Train Test Shapes+++++++++++++++")
    print(f"Rank:{global_rank}: eli_train: ", eli_train.shape)
    print(f"Rank:{global_rank}: eli_test: ", eli_test.shape)
    print("+++++++++++++++++++++++++++++")
    train_nodes = get_node_list(
        eli_train, sampling_factor=sampling_factor
    )

    train_loader = NeighborLoader(
        data=(feature_store, graph_store),
        num_neighbors={
            (node1, verb, node2): num_neighbors,
            (node2, f"rev_{verb}", node1): num_neighbors,
        },
        batch_size=batch_size,
        local_seeds_per_call=4096,
        shuffle=False,
        drop_last=True,
        input_nodes=(node2, train_nodes),  # Sample from customer nodes
        weight_attr='edge_weight',
    )

    test_nodes = torch.unique(eli_test[1])
    # Synchronize test node list size
    local_test_size = torch.tensor([len(test_nodes)], device=torch.device(torch.cuda.current_device()))
    min_test_size = local_test_size.clone()
    torch.distributed.all_reduce(min_test_size, op=torch.distributed.ReduceOp.MIN)
    test_nodes = test_nodes[:min_test_size.item()]

    if global_rank == 0:
        print(f"Synchronized test node list size: {min_test_size.item()} nodes per rank")

    val_loader = NeighborLoader(
        data=(feature_store, graph_store),
        num_neighbors={
            (node1, verb, node2): num_neighbors,
            (node2, f"rev_{verb}", node1): num_neighbors,
        },
        batch_size=batch_size,
        local_seeds_per_call=4096,
        shuffle=False,
        drop_last=True,
        input_nodes=(node2, test_nodes),
        weight_attr='edge_weight',
    )
    return train_loader, val_loader


class HeteroGNN(nn.Module):
    def __init__(self, hidden_channels, out_channels, num_layers, metadata,
                 product_feature_dim, customer_feature_dim):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels

        # Project the existing node features instead of learning an embedding
        # vector for every node ID.
        self.cat_norm = LayerNorm(2)
        self.emb_norm = LayerNorm(product_feature_dim - 2)
        self.product_feature_projection = Linear(
            product_feature_dim, hidden_channels
        )
        self.customer_feature_projection = Linear(
            customer_feature_dim, hidden_channels
        )
    
        # GNN layers - separate convs for each edge type
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for i in range(num_layers):
            if i == 0:
                # First layer: SAGEConv with mean aggregation for both edge types
                conv_dict = nn.ModuleDict({
                    'customer_purchased_product': SAGEConv(hidden_channels, hidden_channels, aggr='mean'),
                    'product_rev_purchased_customer': SAGEConv(hidden_channels, hidden_channels, aggr='mean'),
                })
            else:
                # Subsequent layers: TransformerConv for both edge types
                num_heads = min(2**(i-1), 4)*4
                conv_dict = nn.ModuleDict({
                    'customer_purchased_product': TransformerConv(
                        hidden_channels,
                        hidden_channels,
                        heads=num_heads,
                        concat=False,
                        dropout=0.1
                    ),
                    'product_rev_purchased_customer': TransformerConv(
                        hidden_channels,
                        hidden_channels,
                        heads=num_heads,
                        concat=False,
                        dropout=0.1
                    ),
                })
            self.convs.append(conv_dict)
            
            # Create separate norms for each node type
            norm_dict = nn.ModuleDict({
                node_type: GraphNorm(hidden_channels) for node_type in metadata[0]
            })
            self.norms.append(norm_dict)
        
        # JK-Net projection head (concat mode: hidden_channels * num_layers -> hidden_channels -> out_channels)
        self.projection = nn.Sequential(
            Linear(hidden_channels * num_layers, hidden_channels),
            nn.ReLU(),
            Linear(hidden_channels, out_channels),
        )
    
    def forward(
        self,
        x_dict1,
        edge_index_dict1,
        x_dict2,
        edge_index_dict2,
        cuda_timing=None,
        timing_prefix="model",
    ):
        # Both views must pass through DDP's forward in a single call so its
        # reducer tracks all parameters used by the combined objective.
        z1, out1 = self.get_embeddings(
            x_dict1,
            edge_index_dict1,
            cuda_timing=cuda_timing,
            timing_prefix=timing_prefix,
        )
        z2, out2 = self.get_embeddings(
            x_dict2,
            edge_index_dict2,
            cuda_timing=cuda_timing,
            timing_prefix=timing_prefix,
        )
        return z1, out1, z2, out2

    def _encode(self, x_dict, edge_index_dict):
        product_features = x_dict['product']
        cat_feats = self.cat_norm(product_features[:, :2])
        remaining_feats = self.emb_norm(product_features[:, 2:])
        x_dict = {
            'product': self.product_feature_projection(
                torch.cat([cat_feats, remaining_feats], dim=-1)
            ),
            'customer': self.customer_feature_projection(x_dict['customer']),
        }
        
        
        # Apply GNN layers with JK-Net: collect each layer's output
        layer_outputs = []
        for i, (conv_dict, norm_dict) in enumerate(zip(self.convs, self.norms)):
            # Store updated embeddings
            updated_x = {}
            
            # Apply convolution for customer -> product edges
            updated_x['product'] = conv_dict['customer_purchased_product'](
                (x_dict['customer'], x_dict['product']), 
                edge_index_dict[('customer', 'purchased', 'product')]
            )
            
            # Apply convolution for product -> customer edges
            updated_x['customer'] = conv_dict['product_rev_purchased_customer'](
                (x_dict['product'], x_dict['customer']), 
                edge_index_dict[('product', 'rev_purchased', 'customer')]
            )
            
            # Residual connection: preserve node identity + neighborhood info
            x_dict = {key: x_dict[key] + updated_x[key] for key in x_dict}
            
            # Apply normalization to each node type separately
            x_dict = {key: norm_dict[key](x) for key, x in x_dict.items()}
            
            # JK-Net: collect post-norm representation from each layer
            layer_outputs.append({key: x_dict[key] for key in x_dict})
            
            if i < self.num_layers - 1:
                x_dict = {key: F.gelu(x) for key, x in x_dict.items()}  # GELU instead of ReLU
                dropout_rate = 0.3 if i < 2 else 0.1
                x_dict = {key: F.dropout(x, p=dropout_rate, training=self.training) 
                        for key, x in x_dict.items()}
        
        # JK-Net concat aggregation: concatenate all layer outputs per node type
        x_dict = {
            key: torch.cat([layer[key] for layer in layer_outputs], dim=-1)
            for key in layer_outputs[0]
        }
        return x_dict
    
    def get_embeddings(
        self,
        x_dict,
        edge_index_dict,
        target_node_type='product',
        cuda_timing=None,
        timing_prefix="model",
    ):
        """Get embeddings for target nodes"""
        if cuda_timing is None:
            x_dict = self._encode(x_dict, edge_index_dict)
        else:
            with cuda_timing.measure(f"{timing_prefix}_gnn_layers"):
                x_dict = self._encode(x_dict, edge_index_dict)
        # Project embeddings for contrastive learning
        if cuda_timing is None:
            projected = self.projection(x_dict[target_node_type])
            normalized = F.normalize(projected, dim=-1)
        else:
            with cuda_timing.measure(f"{timing_prefix}_projection"):
                projected = self.projection(x_dict[target_node_type])
                normalized = F.normalize(projected, dim=-1)
        # L2 normalize for cosine similarity
        return normalized, x_dict
    

def link_prediction_loss(z_src, z_dst, edge_index, num_negative_samples=1):
    """
    Binary cross-entropy loss for link prediction with negative sampling.
    
    Args:
        z_src: Source node embeddings (e.g., customer)
        z_dst: Destination node embeddings (e.g., product)
        edge_index: Positive edges (2, num_edges)
        num_negative_samples: Number of negative samples per positive edge
    
    Returns:
        Link prediction loss
    """
    # Positive edges
    src_indices = edge_index[0]
    dst_indices = edge_index[1]
    
    # Get embeddings for positive pairs
    z_src_pos = z_src[src_indices]
    z_dst_pos = z_dst[dst_indices]
    
    # Positive scores (dot product)
    pos_scores = (z_src_pos * z_dst_pos).sum(dim=-1)
    
    # Negative sampling: randomly sample destination nodes
    num_dst_nodes = z_dst.shape[0]
    num_edges = edge_index.shape[1]
    
    # Generate negative destination indices
    neg_dst_indices = torch.randint(
        0, num_dst_nodes, 
        (num_edges * num_negative_samples,), 
        device=edge_index.device
    )
    
    # Repeat source indices for negatives
    neg_src_indices = src_indices.repeat(num_negative_samples)
    
    # Get embeddings for negative pairs
    z_src_neg = z_src[neg_src_indices]
    z_dst_neg = z_dst[neg_dst_indices]
    
    # Negative scores
    neg_scores = (z_src_neg * z_dst_neg).sum(dim=-1)
    
    # Binary cross-entropy loss
    pos_loss = F.binary_cross_entropy_with_logits(
        pos_scores, 
        torch.ones_like(pos_scores)
    )
    neg_loss = F.binary_cross_entropy_with_logits(
        neg_scores, 
        torch.zeros_like(neg_scores)
    )
    
    return (pos_loss + neg_loss) / 2


def num_seed_nodes(node_store):
    """Number of seed rows at the front of a sampled node store.

    The sampler deduplicates repeated seed IDs, so the seeds occupy the first
    num_sampled_nodes[0] rows of n_id/z, which can be fewer than batch_size
    (the number of requested seeds). Rows past that are sampled neighbors.
    """
    if "num_sampled_nodes" in node_store:
        return int(node_store.num_sampled_nodes[0])
    return node_store.batch_size


def symmetric_contrastive_loss(z1, z2, seed_ids1, seed_ids2, temperature):
    """Match seed products across views, excluding duplicate IDs as negatives."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not torch.equal(seed_ids1, seed_ids2):
        raise ValueError("Both views must have identical seed IDs in the same order")

    unique_ids, inverse, counts = torch.unique(
        seed_ids1, return_inverse=True, return_counts=True
    )
    if unique_ids.numel() != seed_ids1.numel():
        # Use the same groups for both views, then normalize the averages.
        def average_duplicates(z):
            sums = z.new_zeros((unique_ids.numel(), z.shape[1]))
            sums.index_add_(0, inverse, z)
            return sums / counts.to(z.dtype).unsqueeze(1)

        z1 = average_duplicates(z1)
        z2 = average_duplicates(z2)

    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = (z1 @ z2.T) / temperature
    targets = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (
        F.cross_entropy(logits, targets)
        + F.cross_entropy(logits.T, targets)
    )


from torch.cuda.amp import autocast, GradScaler
def train(model, train_loader, val_loader, optimizer, temperature=0.1,
          num_epochs=1, min_prev_losses=0, contrastive_weight=0.1):
    """
    Train with averaged two-view link loss and seed-product contrastive loss
    """
    device = torch.device(torch.cuda.current_device())
    losses = []  # List to track losses per batch
    link_pred_losses = [] 
    avg_last_100 = []
    avg_loss = []
    link_avg_loss =  []
    val_losses = []
   
    train_stage_start_event = torch.cuda.Event(enable_timing=True)
    train_stage_end_event = torch.cuda.Event(enable_timing=True)

    for epoch in range(num_epochs):
        epoch = start_epoch + epoch
        train_stage1_time_ms = 0.0
        train_stage2_time_ms = 0.0
        train_stage3_time_ms = 0.0
        train_stage4_time_ms = 0.0
        train_stage5_time_ms = 0.0
        training_wall_timing = TimingAccumulator()
        training_cuda_timing = CudaEventAccumulator()
        validation_wall_timing = TimingAccumulator()
        validation_cuda_timing = CudaEventAccumulator()
        model.train()
        total_loss = 0
        link_pred_total_loss = 0
        contrastive_total_loss = 0
        num_batches = 0
        
        with training_wall_timing.measure_wall("loader_iterator_init"):
            # shuffle=False preserves the seed order; each iterator samples
            # an independent neighborhood view for the same seed products.
            train_loader_iter = iter(train_loader)
            train_loader_iter2 = iter(train_loader)
        pbar = tqdm(desc=f"Epoch {epoch+1}/{epoch+num_epochs}", disable=(global_rank != 0))

        batch_idx = 0
        for batch1, batch2 in _TimedZipPairs(
            train_loader_iter,
            train_loader_iter2,
            training_wall_timing,
            "PY_train_step_loader_next",
        ):
            pbar.update(1)
            with training_wall_timing.measure_wall("batch_prepare"):
                batch1 = batch1.to(device)
                batch2 = batch2.to(device)
       
            #---------------------------------------------- 
            # Stage 1 - Training Preprocessing
            train_stage_start_event.record()
      
            # Zero gradients
            with training_cuda_timing.measure("stage1_zero_grad"):
                optimizer.zero_grad(set_to_none=True)

            with training_wall_timing.measure_wall("stage1_tensor_dict_extract"):
                x_dict1 = {
                    'customer': batch1['customer'].x,
                    'product': batch1['product'].x,
                }
                x_dict2 = {
                    'customer': batch2['customer'].x,
                    'product': batch2['product'].x,
                }

                # Get edge indices
                edge_index_dict1 = {
                    ('customer', 'purchased', 'product'): batch1['customer', 'purchased', 'product'].edge_index,
                    ('product', 'rev_purchased', 'customer'): batch1['product', 'rev_purchased', 'customer'].edge_index,
                }
                edge_index_dict2 = {
                    ('customer', 'purchased', 'product'): batch2['customer', 'purchased', 'product'].edge_index,
                    ('product', 'rev_purchased', 'customer'): batch2['product', 'rev_purchased', 'customer'].edge_index,
                }

            train_stage_end_event.record()
            torch.cuda.synchronize()
            training_cuda_timing.collect_after_sync()

            train_stage1_time_ms += train_stage_start_event.elapsed_time(train_stage_end_event)

            #---------------------------------------------- 

            #---------------------------------------------- 
            # Stage 2 - Forward Pass
            train_stage_start_event.record()
            
            # Forward pass for both views
            with training_cuda_timing.measure("stage2_model_forward"):
                z1, x_dict1_out, z2, x_dict2_out = model(
                    x_dict1,
                    edge_index_dict1,
                    x_dict2,
                    edge_index_dict2,
                    cuda_timing=training_cuda_timing,
                    timing_prefix="stage2",
                )

            # # Get embeddings for seed nodes only
            with training_cuda_timing.measure("stage2_seed_slice"):
                batch_size1 = num_seed_nodes(batch1['product'])
                batch_size2 = num_seed_nodes(batch2['product'])

                z1_seed = z1[:batch_size1]
                z2_seed = z2[:batch_size2]

                # Get seed node IDs and embeddings
                seed_ids_1 = batch1['product'].n_id[:batch_size1]
                seed_ids_2 = batch2['product'].n_id[:batch_size2]

            train_stage_end_event.record()
            torch.cuda.synchronize()
            training_cuda_timing.collect_after_sync()

            train_stage2_time_ms += train_stage_start_event.elapsed_time(train_stage_end_event)

            #---------------------------------------------- 


            # Debug: check if views actually differ and detect dimensional collapse
            if batch_idx%50 == 0 and global_rank == 0:
                cos_sim = F.cosine_similarity(z1_seed, z2_seed, dim=-1).mean()
                # Check negative similarity (random pairs) to detect collapse
                perm = torch.randperm(
                    z2_seed.shape[0], device=z2_seed.device
                )
                neg_cos_sim = F.cosine_similarity(z1_seed, z2_seed[perm], dim=-1).mean()
                # Check embedding std (low std = collapse to point)
                emb_std = z1_seed.std(dim=0).mean()
                print(f"[DEBUG] Positive cosine sim: {cos_sim:.4f} | Negative cosine sim: {neg_cos_sim:.4f} | Emb std: {emb_std:.4f}")
                print(f"[DEBUG] Gap (pos - neg): {(cos_sim - neg_cos_sim):.4f} (should be >0.3 for good training)")

            #---------------------------------------------- 
            # Stage 3: Link-prediction Loss Calculations 
            train_stage_start_event.record()


            with training_cuda_timing.measure("stage3_contrastive_loss"):
                contrastive_loss = symmetric_contrastive_loss(
                    z1_seed, z2_seed, seed_ids_1, seed_ids_2, temperature
                )

            with training_cuda_timing.measure("stage3_link_pred_loss"):
                link_pred_loss1 = link_prediction_loss(
                    z_src=F.normalize(x_dict1_out['customer'], dim=-1),
                    z_dst=F.normalize(x_dict1_out['product'], dim=-1),
                    edge_index=edge_index_dict1[('customer', 'purchased', 'product')],
                    num_negative_samples=3
                )
                link_pred_loss2 = link_prediction_loss(
                    z_src=F.normalize(x_dict2_out['customer'], dim=-1),
                    z_dst=F.normalize(x_dict2_out['product'], dim=-1),
                    edge_index=edge_index_dict2[('customer', 'purchased', 'product')],
                    num_negative_samples=3
                )
                link_pred_loss = 0.5 * (link_pred_loss1 + link_pred_loss2)
            link_pred_weight = 0.3
            with training_cuda_timing.measure("stage3_loss_combine"):
                loss = (
                    link_pred_weight * link_pred_loss
                    + contrastive_weight * contrastive_loss
                )

            train_stage_end_event.record()
            torch.cuda.synchronize()
            training_cuda_timing.collect_after_sync()

            train_stage3_time_ms += train_stage_start_event.elapsed_time(train_stage_end_event)

            #---------------------------------------------- 

            #---------------------------------------------- 
            # Stage 4: Backward Pass
            train_stage_start_event.record()
            
            # Backward pass
            with training_cuda_timing.measure("stage4_backward"):
                loss.backward()
            
            # Clip gradients
            with training_cuda_timing.measure("stage4_grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Update parameters
            with training_cuda_timing.measure("stage4_optimizer"):
                optimizer.step()

            train_stage_end_event.record()
            torch.cuda.synchronize()
            training_cuda_timing.collect_after_sync()

            train_stage4_time_ms += train_stage_start_event.elapsed_time(train_stage_end_event)

            #---------------------------------------------- 
            
            loss_value = loss.item()
            losses.append(loss_value)
            total_loss += loss_value
            link_pred_total_loss += link_pred_loss.item()
            contrastive_total_loss += contrastive_loss.item()
            num_batches += 1
            
            if batch_idx % 100 == 99:  # Every 100 iterations (0-indexed)
                avg_last_100.append(sum(losses[-100:]) / len(losses[-100:]))

            batch_idx += 1
            
            # Optional: limit iterations for testing
            if (args.max_train_iter is not None
                    and batch_idx >= args.max_train_iter):
                break
        
        avg_loss.append(total_loss / num_batches)
        link_avg_loss.append(link_pred_total_loss / num_batches)
        if global_rank == 0:
            print(f"Epoch {epoch+1} - Average Loss: {avg_loss[-1]:.4f}")
            print(f"Epoch {epoch+1} - Average Link Loss: {link_avg_loss[-1]:.4f}")
            print(
                f"Epoch {epoch+1} - Average Contrastive Loss: "
                f"{contrastive_total_loss / num_batches:.4f}"
            )
            print("Running validation...")
       

        #---------------------------------------------- 
        # Stage 5: Validation 
        train_stage_start_event.record()

        val_loss = validate(
            model,
            val_loader,
            temperature=temperature,
            contrastive_weight=contrastive_weight,
            wall_timing=validation_wall_timing,
            cuda_timing=validation_cuda_timing,
        )
        val_losses.append(val_loss)

        train_stage_end_event.record()
        torch.cuda.synchronize()
        validation_cuda_timing.collect_after_sync()

        train_stage5_time_ms += train_stage_start_event.elapsed_time(train_stage_end_event)

        #---------------------------------------------- 

        torch.distributed.barrier()

        print(f"train():Stage 1 Pre-processing Time: {train_stage1_time_ms:.3f} ms")
        print(f"train():Stage 2 Forward Pass Time: {train_stage2_time_ms:.3f} ms")
        print(f"train():Stage 3 Link-Pred Loss Calc Time: {train_stage3_time_ms:.3f} ms")
        print(f"train():Stage 4 Backward Pass Time: {train_stage4_time_ms:.3f} ms")
        print(f"train():Stage 5 Validation Time: {train_stage5_time_ms:.3f} ms")
        print(
            "train():Train Loader Wall Time: "
            f"{training_wall_timing.total_ms('PY_train_step_loader_next'):.3f} ms"
        )
        print(
            "train():Batch Preparation Wall Time: "
            f"{training_wall_timing.total_ms('batch_prepare'):.3f} ms"
        )
        print(
            "validate():Loader Wall Time: "
            f"{validation_wall_timing.total_ms('PY_eval_step_loader_next'):.3f} ms"
        )
        print(
            "validate():Batch Preparation Wall Time: "
            f"{validation_wall_timing.total_ms('batch_prepare'):.3f} ms"
        )
        training_wall_timing.emit(
            rank=global_rank,
            scope=f"training_epoch_{epoch + 1}",
            backend=args.feature_storage_location,
            metric="host_wall",
        )
        training_cuda_timing.emit(
            rank=global_rank,
            scope=f"training_epoch_{epoch + 1}",
            backend=args.feature_storage_location,
        )
        validation_wall_timing.emit(
            rank=global_rank,
            scope=f"validation_epoch_{epoch + 1}",
            backend=args.feature_storage_location,
            metric="host_wall",
        )
        validation_cuda_timing.emit(
            rank=global_rank,
            scope=f"validation_epoch_{epoch + 1}",
            backend=args.feature_storage_location,
        )

        torch.distributed.barrier()
    
    return avg_loss, avg_last_100, val_losses, link_avg_loss

def validate(
    model,
    val_loader,
    temperature=0.1,
    wall_timing=None,
    cuda_timing=None,
    contrastive_weight=0.1,
):
    """
    Evaluate the same combined two-view objective used for training
    """
    device = torch.device(torch.cuda.current_device())
    model.eval()
    
    total_loss = 0
    num_batches = 0
    wall_timing = wall_timing or TimingAccumulator()
    cuda_timing = cuda_timing or CudaEventAccumulator()
    
    with torch.no_grad():
        with wall_timing.measure_wall("loader_iterator_init"):
            val_loader_iter = iter(val_loader)
            val_loader_iter2 = iter(val_loader)
        pbar = tqdm(desc="Validation", disable=(global_rank != 0))

        for batch1, batch2 in _TimedZipPairs(
            val_loader_iter,
            val_loader_iter2,
            wall_timing,
            "PY_eval_step_loader_next",
        ):
            pbar.update(1)
            with wall_timing.measure_wall("batch_prepare"):
                batch1 = batch1.to(device)
                batch2 = batch2.to(device)

            with wall_timing.measure_wall("preprocess"):
                x_dict1 = {
                    'customer': batch1['customer'].x,
                    'product': batch1['product'].x,
                }
                x_dict2 = {
                    'customer': batch2['customer'].x,
                    'product': batch2['product'].x,
                }

                # Get edge indices
                edge_index_dict1 = {
                    ('customer', 'purchased', 'product'): batch1['customer', 'purchased', 'product'].edge_index,
                    ('product', 'rev_purchased', 'customer'): batch1['product', 'rev_purchased', 'customer'].edge_index,
                }
                edge_index_dict2 = {
                    ('customer', 'purchased', 'product'): batch2['customer', 'purchased', 'product'].edge_index,
                    ('product', 'rev_purchased', 'customer'): batch2['product', 'rev_purchased', 'customer'].edge_index,
                }
            
            # Forward pass
            with cuda_timing.measure("model_forward"):
                z1, x_dict1_out, z2, x_dict2_out = model(
                    x_dict1,
                    edge_index_dict1,
                    x_dict2,
                    edge_index_dict2,
                    cuda_timing=cuda_timing,
                    timing_prefix="validation",
                )

                # Get seed node embeddings
                batch_size1 = num_seed_nodes(batch1['product'])
                batch_size2 = num_seed_nodes(batch2['product'])

                z1_seed = z1[:batch_size1]
                z2_seed = z2[:batch_size2]
            
            # Compute loss
            with cuda_timing.measure("loss_compute"):
                contrastive_loss = symmetric_contrastive_loss(
                    z1_seed,
                    z2_seed,
                    batch1['product'].n_id[:batch_size1],
                    batch2['product'].n_id[:batch_size2],
                    temperature,
                )
                link_pred_loss1 = link_prediction_loss(
                    z_src=F.normalize(x_dict1_out['customer'], dim=-1),
                    z_dst=F.normalize(x_dict1_out['product'], dim=-1),
                    edge_index=edge_index_dict1[('customer', 'purchased', 'product')],
                    num_negative_samples=3
                )
                link_pred_loss2 = link_prediction_loss(
                    z_src=F.normalize(x_dict2_out['customer'], dim=-1),
                    z_dst=F.normalize(x_dict2_out['product'], dim=-1),
                    edge_index=edge_index_dict2[('customer', 'purchased', 'product')],
                    num_negative_samples=3
                )
                link_pred_loss = 0.5 * (link_pred_loss1 + link_pred_loss2)
                link_pred_weight = 0.3
                loss = (
                    link_pred_weight * link_pred_loss
                    + contrastive_weight * contrastive_loss
                )

            with wall_timing.measure_wall("loss_materialize"):
                loss_value = loss.item()
            total_loss += loss_value
            num_batches += 1
            
            if global_rank == 0:
                pbar.set_postfix({
                    'val_loss': f'{loss_value:.4f}',
                    'link_loss': f'{link_pred_loss.item():.4f}',
                    'contrastive_loss': f'{contrastive_loss.item():.4f}',
                })

            if (args.max_test_iter is not None
                    and num_batches >= args.max_test_iter):
                break
    
    avg_val_loss = total_loss / num_batches if num_batches > 0 else 0
    
    # Average across all ranks
    avg_val_loss_tensor = torch.tensor([avg_val_loss], device=device)
    with wall_timing.measure_wall("loss_all_reduce"):
        torch.distributed.all_reduce(avg_val_loss_tensor, op=torch.distributed.ReduceOp.AVG)
        avg_val_loss = avg_val_loss_tensor.item()
    
    return avg_val_loss

if __name__ == "__main__":
    if "LOCAL_RANK" not in os.environ:
        warnings.warn("This script should be run with 'torchrun`.  Exiting.")
        exit()

    parser = ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batchsize", type=int, default=1024)
    parser.add_argument("--dataset", type=str)
    parser.add_argument(
        "--max-train-iter",
        "--max_train_iter",
        dest="max_train_iter",
        type=int,
        default=100,
        help=(
            "Maximum training iterations per epoch and multiplier used with "
            "batch size to select training seed edges (default: 100)"
        ),
    )
    parser.add_argument(
        "--max-test-iter",
        "--max_test_iter",
        dest="max_test_iter",
        type=int,
        default=50,
        help=(
            "Maximum validation iterations per epoch and multiplier used with "
            "batch size to select test seed edges (default: 50)"
        ),
    )
    parser.add_argument("--sf", type=float, default=0.4)
    parser.add_argument("--temp", type=float, default=0.1)
    parser.add_argument(
        "--contrastive-weight",
        type=float,
        default=0.1,
        help="Weight of the symmetric seed-product contrastive loss (default: 0.1)",
    )
    parser.add_argument("--nchannels", type=int, default=128)
    parser.add_argument(
        "--round-robin-load",
        dest="round_robin_load",
        action="store_true",
        default=True,
        help=(
            "Use round-robin loading of graph shards. Feature tensors are "
            "always loaded one shard at a time (default: True)"
        ),
    )
    parser.add_argument(
        "--no-round-robin-load",
        dest="round_robin_load",
        action="store_false",
        help=(
            "Load graph shards concurrently. Feature tensors remain serialized "
            "one shard at a time"
        ),
    )
    parser.add_argument(
        "--feature-storage-location",
        choices=tuple(FEATURE_STORAGE_LOCATIONS),
        default="nvme",
        help=(
            "Feature tensor storage: nvme uses SCADA-backed NVMe; unified uses "
            "WholeMemory CUDA storage backed by RMM managed memory; pinned uses "
            "WholeMemory CPU pinned memory (default: nvme)"
        ),
    )
    parser.add_argument(
        "--scada-access-mode",
        choices=SCADA_ACCESS_MODES,
        default="span",
        help=(
            "SCADA access mode for NVMe feature tensors: span uses scalar span "
            "access; group uses cooperative portal put_group/get_group access "
            "(default: span)"
        ),
    )
    parser.add_argument(
        "--num-neighbors",
        dest="num_neighbors",
        type=int,
        nargs="+",
        default=[16, 16],
        metavar="N",
        help="Neighbors sampled at each GNN hop (default: 16 16)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Seed Python and PyTorch RNGs (offset by rank) for reproducible "
            "data selection, model init, dropout and sampler seeding "
            "(default: unseeded)"
        ),
    )

    args = parser.parse_args()
    if args.temp <= 0:
        parser.error("--temp must be positive")
    if args.contrastive_weight <= 0:
        parser.error("--contrastive-weight must be positive")

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    print(
        f"[local_rank={local_rank}] entering init_process_group",
        flush=True,
    )
    torch.distributed.init_process_group(
        backend="nccl",
        timeout=timedelta(seconds=3600),
    )
    print(
        f"[local_rank={local_rank}] completed init_process_group",
        flush=True,
    )
    atexit.register(cleanup_distributed)
    world_size = torch.distributed.get_world_size()
    global_rank = torch.distributed.get_rank()
    print(f"Get Torch Dist Cluster inf world_size {world_size}, global_rank {global_rank}, local_rank {local_rank}")

    if args.seed is not None:
        # Per-rank streams; rank 0's torch RNG also drives the cuGraph
        # sampler seed (cugraph_pyg generate_seed broadcasts it).
        random.seed(args.seed + global_rank)
        torch.manual_seed(args.seed + global_rank)
        print(f"[rank={global_rank}] RNG seed {args.seed + global_rank}")

    # Create the uid needed for cuGraph comms
    if global_rank == 0:
        from pylibcugraph.comms import (
            cugraph_comms_create_unique_id,
        )

        print(
            f"[rank={global_rank}] entering cugraph_comms_create_unique_id",
            flush=True,
        )
        cugraph_id = [cugraph_comms_create_unique_id()]
        print(
            f"[rank={global_rank}] completed cugraph_comms_create_unique_id",
            flush=True,
        )
    else:
        cugraph_id = [None]
    print(
        f"[rank={global_rank}] entering broadcast_object_list for cugraph UID",
        flush=True,
    )
    torch.distributed.broadcast_object_list(cugraph_id, src=0, device=device)
    print(
        f"[rank={global_rank}] completed broadcast_object_list for cugraph UID",
        flush=True,
    )
    cugraph_id = cugraph_id[0]

    init_pytorch_worker(
        global_rank,
        local_rank,
        world_size,
        cugraph_id,
    )

    dataset_path = os.path.join(args.dataset, 'dataset')
    num_neighbors = args.num_neighbors
    batch_size = args.batchsize
    num_epochs = args.epochs
    n_channels = args.nchannels
    lr = 0.0015
    dataset_root = os.path.join(args.dataset, 'partition_dataset')
    break_path = os.path.join(dataset_root, 'break')
    
    # Collect important variables
    experiment_vars = {
        'world_size': world_size,
        'global_rank': global_rank,
        'local_rank': local_rank,
        'num_neighbors': num_neighbors,
        'batch_size': batch_size,
        'num_epochs': num_epochs,
        'n_channels': n_channels,
        'lr': lr,
        'dataset_path': dataset_path,
        'dataset_root': dataset_root,
        'sampling_factor': args.sf,
        'temperature': args.temp,
        'contrastive_weight': args.contrastive_weight,
        'max_train_iter': args.max_train_iter,
        'max_test_iter': args.max_test_iter,
        'feature_storage_location': args.feature_storage_location,
        'scada_access_mode': args.scada_access_mode,
    }


    total_start_event = torch.cuda.Event(enable_timing=True)
    total_end_event = torch.cuda.Event(enable_timing=True)

    total_start_event.record()
    
    
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
 
    # Keep model, graph, sampled batches, and temporary CUDA tensors in the
    # RMM managed-memory-backed PyTorch pool for the full workload lifetime.

    managed_torch_pool = torch.cuda.MemPool(rmm_torch_allocator.allocator())
    with torch.cuda.use_mem_pool(managed_torch_pool):

        #----------------------------------------------------------
        # Phase 1
        start_event.record()
        load_pool = torch.cuda.MemPool(rmm_torch_allocator.allocator())
        with torch.cuda.use_mem_pool(load_pool):
            (
                eli_train,
                eli_test,
                feature_store,
                graph_store,
                metadata,
                feature_dims,
            ) = load_graph_data(
                dataset_path,
                args.feature_storage_location,
                args.scada_access_mode,
            )
            torch.cuda.synchronize()
        del load_pool
        end_event.record()
        torch.cuda.synchronize()

        elapsed_time_ms = start_event.elapsed_time(end_event)
        print(f"Phase 1: Input data loading time: {elapsed_time_ms:.3f} ms")
        #----------------------------------------------------------

        #----------------------------------------------------------
        # Phase 2
        start_event.record()
        train_loader, val_loader = create_graph_loaders(
            eli_train,
            eli_test,
            feature_store,
            graph_store,
            num_neighbors,
            args.sf,
        )
        del eli_train
        del eli_test
        torch.distributed.barrier()

        end_event.record()
        torch.cuda.synchronize()

        elapsed_time_ms = start_event.elapsed_time(end_event)
        print(f"Phase 2: Stores Init via Graph_loader time: {elapsed_time_ms:.3f} ms")
        #----------------------------------------------------------

        #----------------------------------------------------------
        #Phase 3
        start_event.record()
        model = HeteroGNN(
            hidden_channels=n_channels,
            out_channels=n_channels,
            num_layers=len(num_neighbors),
            metadata=metadata,
            product_feature_dim=feature_dims["product"],
            customer_feature_dim=feature_dims["customer"],
        )
        model = model.to(device)
        # if torch.__version__ >= "2.0":
        #     model = torch.compile(model, mode='max-autotune')  
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=lr, 
            weight_decay=1e-4  # Increase regularization for long training
        )
        if global_rank == 0:
            print(model)

        start_epoch = 0
        prev_losses = []
        prev_val_losses = []
        prev_link_losses = []

        min_loss = 1_000_000_000

        model = DDP(model, device_ids=[local_rank])

        end_event.record()
        torch.cuda.synchronize()

        elapsed_time_ms = start_event.elapsed_time(end_event)
        print(f"Phase 3: Training initialization  time: {elapsed_time_ms:.3f} ms")
        #----------------------------------------------------------

        #----------------------------------------------------------
        #Phase 4
        start_event.record()
        avg_loss, avg_last_100, val_losses, link_avg_loss = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            temperature=args.temp,
            num_epochs=num_epochs,
            min_prev_losses = min_loss,
            contrastive_weight=args.contrastive_weight,
        )
        end_event.record()
        torch.cuda.synchronize()

        elapsed_time_ms = start_event.elapsed_time(end_event)
        print(f"Phase 4: Training execution time: {elapsed_time_ms:.3f} ms")
        #----------------------------------------------------------

        # Combine with previous losses
        all_losses = prev_losses + avg_loss
        all_val_losses = prev_val_losses + val_losses
        all_link_losses = prev_link_losses + link_avg_loss
        
    # Destroy objects that retain CUDA, cuGraph, or WholeMemory allocations
    # before shutting down their communicators. In multi-rank runs, allowing
    # these destructors to run after WholeMemory finalization can segfault.
    del train_loader
    del val_loader
    del feature_store
    del graph_store
    del optimizer
    del model
    gc.collect()
    torch.cuda.synchronize()
    del managed_torch_pool
    gc.collect()

    total_end_event.record()
    torch.cuda.synchronize()
    
    total_elapsed_time_ms = total_start_event.elapsed_time(total_end_event)
    print(f"Total Application Elapsed time: {total_elapsed_time_ms:.3f} ms")
    #----------------------------------------------------------

    
    print(f"Process {global_rank} completed, cleaning up.")
    cleanup_distributed()
    atexit.unregister(cleanup_distributed)
