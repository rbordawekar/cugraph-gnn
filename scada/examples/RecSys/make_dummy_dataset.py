"""
Generate a sharded synthetic customer-product dataset.

Layout produced under {dataset}/dataset/:
    train_edges/shard_<fid>.parquet
    test_edges/shard_<fid>.parquet
    customer_features/shard_<fid>.parquet
    product_features/shard_<fid>.parquet
    metadata.json                     # {"num_nodes": {"customer": N_c, "product": N_p}}

Edge endpoints are sampled from [0, num_customers) / [0, num_products) so they
stay in range of the node counts written to metadata.json and the feature
tensors above. ssl-ecomm2_fp32.py inserts the original train/test COO tensors
directly into CPU-backed forward and transposed DistMatrix objects, so edge
indices and node counts must agree exactly.

Usage:
    python make_dummy_dataset.py --dataset /tmp/recsys_dummy
    torchrun --standalone --nproc-per-node=4 make_dummy_dataset.py \
"""
import argparse
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq
import torch


def make_edges(num_edges, num_customers, num_products, seed):
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(0, num_customers, (num_edges,), generator=g, dtype=torch.int64)
    dst = torch.randint(0, num_products, (num_edges,), generator=g, dtype=torch.int64)
    return torch.stack([src, dst], dim=0)


def write_shard(chunk, path, columns):
    """Write a row-oriented tensor shard as Parquet."""
    table = pa.table({name: chunk[:, i].numpy()
                      for i, name in enumerate(columns)})
    pq.write_table(table, path)


def write_component_shard(tensor, out_dir, fid, columns, transpose=False):
    os.makedirs(out_dir, exist_ok=True)
    if transpose:
        tensor = tensor.T
    path = os.path.join(out_dir, f"shard_{fid:05d}.parquet")
    write_shard(tensor, path, columns)


def get_worker_info():
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 1:
        raise ValueError("WORLD_SIZE must be at least 1")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"RANK must be in [0, {world_size}), got {rank}")
    return rank, world_size


def get_worker_shards(num_shards, rank, world_size):
    shards_per_worker, remainder = divmod(num_shards, world_size)
    start = rank * shards_per_worker + min(rank, remainder)
    stop = start + shards_per_worker + (rank < remainder)
    return range(start, stop)


def get_shard_size(total_size, num_shards, fid):
    base_size, remainder = divmod(total_size, num_shards)
    return base_size + (fid < remainder)


def get_shard_seed(seed, component, fid, num_shards):
    return seed + component * (num_shards + 1) + fid


def make_features(num_rows, feature_dim, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(num_rows, feature_dim, generator=g)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True,
                   help="Top-level dataset dir (matches --dataset in ssl-ecomm2_fp32.py)")
    p.add_argument("--num-customers", type=int, default=10_000)
    p.add_argument("--num-products", type=int, default=5_000)
    p.add_argument("--num-train-edges", type=int, default=200_000)
    p.add_argument("--num-test-edges", type=int, default=20_000)
    # product_feature_dim must be > 2: HeteroGNN splits the first 2 columns
    # off as categorical features and normalizes the rest separately.
    p.add_argument("--cust-feat-dim", type=int, default=128)
    p.add_argument("--prod-feat-dim", type=int, default=128)
    p.add_argument("--num-shards", type=int, default=4,
                   help="Number of files per dataset component.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.num_shards < 1:
        p.error("--num-shards must be at least 1")

    if args.prod_feat_dim <= 2:
        raise ValueError("--prod-feat-dim must be > 2 (HeteroGNN reserves the "
                          "first 2 columns for categorical features)")

    rank, world_size = get_worker_info()
    shard_ids = get_worker_shards(args.num_shards, rank, world_size)
    print(
        f"Worker {rank}/{world_size} generating shards: {list(shard_ids)}",
        flush=True,
    )

    distributed = world_size > 1
    if distributed:
        torch.distributed.init_process_group("gloo")

    out_dir = os.path.join(args.dataset, "dataset")
    try:
        os.makedirs(out_dir, exist_ok=True)
        for fid in shard_ids:
            train_ei = make_edges(
                get_shard_size(args.num_train_edges, args.num_shards, fid),
                args.num_customers,
                args.num_products,
                get_shard_seed(args.seed, 0, fid, args.num_shards),
            )
            write_component_shard(
                train_ei,
                os.path.join(out_dir, "train_edges"),
                fid,
                ("src", "dst"),
                transpose=True,
            )

            test_ei = make_edges(
                get_shard_size(args.num_test_edges, args.num_shards, fid),
                args.num_customers,
                args.num_products,
                get_shard_seed(args.seed, 1, fid, args.num_shards),
            )
            write_component_shard(
                test_ei,
                os.path.join(out_dir, "test_edges"),
                fid,
                ("src", "dst"),
                transpose=True,
            )

            cust_x = make_features(
                get_shard_size(args.num_customers, args.num_shards, fid),
                args.cust_feat_dim,
                get_shard_seed(args.seed, 2, fid, args.num_shards),
            )
            write_component_shard(
                cust_x,
                os.path.join(out_dir, "customer_features"),
                fid,
                [f"feature_{i}" for i in range(args.cust_feat_dim)],
            )

            prod_x = make_features(
                get_shard_size(args.num_products, args.num_shards, fid),
                args.prod_feat_dim,
                get_shard_seed(args.seed, 3, fid, args.num_shards),
            )
            write_component_shard(
                prod_x,
                os.path.join(out_dir, "product_features"),
                fid,
                [f"feature_{i}" for i in range(args.prod_feat_dim)],
            )

        if rank == 0:
            meta = {"num_nodes": {"customer": args.num_customers,
                                  "product": args.num_products}}
            with open(os.path.join(out_dir, "metadata.json"), "w") as f:
                json.dump(meta, f, indent=2)

        if distributed:
            torch.distributed.barrier()

        if rank == 0:
            print(f"Wrote dummy dataset to {out_dir}")
            print(f"  customers: {args.num_customers}, feat dim: {args.cust_feat_dim}")
            print(f"  products: {args.num_products}, feat dim: {args.prod_feat_dim}")
            print(f"  format: parquet, {args.num_shards} shards per component")
            print(f"  train edges: {args.num_train_edges}")
            print(f"  test  edges: {args.num_test_edges}")
    finally:
        if distributed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
