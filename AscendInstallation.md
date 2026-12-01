## Introduction

DGL-Ascend enables Deep Graph Library ([DGL](https://github.com/dmlc/dgl)) to run on Ascend NPUs. It is developed by the BUPT-GAMMA group.

Before proceeding with the installation, ensure that CANN has been installed on your Ascend device.You can follow the instructions in [CANN Installation](https://ascend.github.io/docs/sources/ascend/quick_install.html) to install CANN.

## Installation

Create and activate a conda environment
```bash
conda create -n dgl-ascend python=3.10
conda activate dgl-ascend
```

Install PyTorch and torch_npu
```bash
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install torch_npu==2.8.0.post2
```

Install DGL-Ascend from source

Download the source files from GitHub.
```bash
git clone https://gitcode.com/AI4Science/dgl-ascend.git
```

Update submodules
```bash
cd dgl-ascend
git submodule update --init --recursive
```

Set the SoC version for the AscendC kernel compilation before building. If it is not set, the build defaults to `Ascend910B4`, and the kernels will not match other SoCs.

- Ascend 910B series: no need to set it (default `Ascend910B4`).
- Ascend 950PR (Atlas 950PR, model 9579): `export SOC_VERSION=Ascend950PR_9579`

The value must match the SoC name accepted by your CANN toolkit (check with `npu-smi info`; it can also be passed to CMake via `-DSOC_VERSION=<value>`).

Build and compile DGL-Ascend
```bash
bash ./script/build_dgl_ascend.sh
```

Install the Python binding
```bash
cd ./python
python setup.py install
# Build Cython extension
python setup.py build_ext --inplace
```

## Quick Start example

You can use [LightGCN](examples/pytorch/lightgcn/README.md) as an example to run DGL-Ascend on Ascend NPUs.

## Runtime notes (important)

DGL-Ascend is a binary distribution; `libdgl.so` is linked at build time against
PyTorch (`libtorch`/`c10`) and the Ascend CANN runtime (`hccl`/`ascendcl`/`acl`,
plus `c10_npu` from `torch_npu`). Keep the following in mind at runtime:

1. **CANN must be installed and sourced first.** Ensure CANN Toolkit is present
   and its environment is loaded (`source $ASCEND_TOOLKIT_HOME/bin/setenv.bash`
   or set `LD_LIBRARY_PATH` to include `$ASCEND_TOOLKIT_HOME/lib64`), otherwise
   loading `libdgl.so` fails with `cannot open shared object file` for the CANN
   libraries.

2. **Import order matters.** `import dgl` immediately `dlopen`s `libdgl.so`,
   which must resolve `libtorch`/`c10`/`c10_npu` symbols. Always import
   `torch` and `torch_npu` **before** `dgl`:
   ```python
   import torch        # 1st
   import torch_npu    # 2nd
   import dgl          # 3rd  -- triggers ctypes.CDLL("libdgl.so")
   ```
   Importing `dgl` first will raise `ImportError: libtorch_npu.so: cannot open
   shared object file` (or similar) because the PyTorch NPU libraries have not
   been loaded into the global symbol namespace yet.

3. **Versions must match the build.** The wheel is compiled against a specific
   PyTorch C++ ABI. Install exactly the `torch`/`torch_npu` versions declared in
   `python/setup.py` `install_requires` (currently `torch==2.8.0`,
   `torch_npu==2.8.0.post2`). A mismatched pair compiles/installs but segfaults on the
   first DGL kernel call.

## Distributed training verification

Run from the repository root with an Ascend build of DGL. The synthetic GCN
workload creates graph partitions, trains on local NPU shards with two-hop HALO
nodes, exchanges sparse embedding updates over HCCL, and checks the model
replicas and convergence.

NPU METIS runs the bundled METIS and GKlib on the chip's AI CPU. At
configuration time CMake checks for an Arm compiler and the CANN APIs needed
to load and launch the kernel. The configure log reports whether NPU METIS is
available. Partition export writes the resulting shards and features to disk
in the standard DGL or GraphBolt format.

```bash
torchrun --standalone --nproc-per-node=2 tests/ascend/test_dist_gcn_full_pipeline_npu.py --dataset synthetic --epochs 12
```

For two hosts, set `RDZV_ENDPOINT` to a reachable address and port on the
first host, `RUN_ID` to the same job identifier on both hosts, and
`PARTITION_ROOT` to an absolute shared directory. Run the following on each
host, with one worker per allocated NPU.

```bash
torchrun --nnodes=2 --nproc-per-node=2 --rdzv-backend=c10d \
  --rdzv-endpoint="$RDZV_ENDPOINT" --rdzv-id="$RUN_ID" \
  tests/ascend/test_dist_gcn_full_pipeline_npu.py \
  --dataset synthetic --epochs 12 --partition-root "$PARTITION_ROOT"
```

The GraphSAGE benchmark measures neighbor sampling, feature gathers, forward
and backward propagation, DDP gradient synchronization, and SGD together.
It reports aggregate seeds/s and sampled edges/s using the slowest rank.
For a GPU comparison, use a CUDA-enabled DGL build on the GPU hosts and pass
`--device cuda` with the same process count and workload arguments. With a
multi-host launch, add `--min-hosts 2` to check the number of trainer hostnames.

```bash
torchrun --standalone --nproc-per-node=2 tests/ascend/bench_distributed_sage.py \
  --device npu --nodes 1000000 --degree 12 --features 64 --fanout 8 \
  --batch-size 1024 --warmup 10 --steps 100
```
