# Instructions to run SCADA cuGraph-GNN MAG application 

This README contains instructions to run the SCADA-enabled MAG (Microsoft Academic Graph) Link-prediction 
GNN application.

Before running the application, following steps need to be completed:

- SCADA-enabled cugraph-gnn container has been initialized
- SCADA swap proceses have been started with approprite NVMe-GPU mapping

## Step 1: Install the input ogbn dataset

We have provided a processed and partitioned input dataset in a directory, **ogbn_mag_scaled_10_part**. This directory
contains a 10X-scaled ogbn dataset, with each file partitioned into 4 Parquet files. Please install the ogbn_mag_scaled_10_part
directory into the appropriate dataset folder of the SCADA-enabled cugraph-gnn container.

## Step 2: Run the example

After the dataset has been installed, please invoke the following instructions to run the 'scada_mag_lp_mnmg.py' 
example within the container.

```bash
cd /workspace
cd examples/MAG
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
./scada_mag_lp_mnmg.py --epochs 1 \
--partition_dir /datasets/ogbn_mag_scaled_10_part
```

**Note:** The application is implemented to work on 1, 2, or 4 GPUs.
