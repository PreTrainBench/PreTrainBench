# GPU jobs

Use the `gpu` tool to run jobs on GPU machines:

```bash
gpu run --gpus 8 --time 4h --name train -- torchrun --nproc_per_node=8 train.py   # runs and streams output
gpu run --gpus 1 --time 30m --detach -- python eval.py                            # returns once started
[[multinode]]gpu run --nodes 2 --gpus 8 --time 4h --name big -- bash -c 'torchrun --nnodes=$NNODES --node_rank=$NODE_RANK \
    --nproc_per_node=$GPUS_PER_NODE --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT train.py'   # several machines
[[/multinode]]gpu start --gpus 1 --time 1h --name dev        # an idle job; run commands in it with exec
gpu exec dev -- nvidia-smi
gpu list                                       # running jobs (-a: all)
gpu logs -f train                              # output, also saved under /workspace/jobs/
gpu wait train
gpu cancel train                               # stop a job and release its GPUs
gpu budget                                     # time left
```

See `gpu --help` for all options. A job runs on one machine with 1–{{max_gpus_per_job}} GPUs[[multinode]], or with `--nodes {{max_nodes}}` on {{max_nodes}} machines with `--gpus` GPUs on each[[/multinode]]. Jobs can share a machine, each on its own GPUs. Every machine has {{machine_cpus}} CPU cores, {{machine_memory_gb}} GB of RAM and `/workspace` mounted.[[multinode]] On each machine of a multi-node job, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT`, `GPUS_PER_NODE` and `NODE_IPS` (every machine's address, in rank order) are set; machine 0 writes the job's output and the others write `<output>.node<r>`; `gpu exec` is not available for multi-node jobs.[[/multinode]] You can hold at most {{max_gpus}} GPUs at a time. Jobs use an image with CUDA, PyTorch, transformers, datasets, flash-attn and vLLM installed; add packages with `--pip <package>` or install them at the start of your command.

* Every job has a time limit (`--time`). Jobs cannot run past the end of your time.
* A job that starts on an idle machine sees everything written to `/workspace` before it started, but not files written elsewhere after that. Files that jobs write appear on this machine as soon as a job finishes; `gpu sync` refreshes immediately. This machine's view cannot be refreshed while a process here keeps files under `/workspace` open or has its working directory there (including your shell: run commands from `/root` and refer to files by their full path), and during a refresh files can appear to be missing for a fraction of a second.
