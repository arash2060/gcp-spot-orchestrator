# GCP Spot Orchestrator

A serverless, file-driven orchestrator for deploying fault-tolerant **PyTorch Elastic** training clusters and **parallel sharded batch inference/evaluation** fleets on GCP Spot instances.

## Installation
```bash
pip install gcp-spot-orchestrator
```

## Setup
Deploy the centralized control plane (a lightweight `e2-micro` VM) to your GCP project:
```bash
spot-orchestrator setup --project my-gcp-project --bucket gs://my-orchestrator-bucket
```

## Mode 1: PyTorch Elastic Distributed Training (`"mode": "elastic"`, default)
Define a `job.json` with `min_nodes` / `max_nodes` and `candidate_zones`. The daemon runs a Parallel Zone Sweep to lock the winning zone and dynamically scales workers with `MASTER_ADDR`, `MASTER_PORT=29500`, and `NODE_RANK`.

```json
{
    "job_id": "my-distributed-run",
    "mode": "elastic",
    "repo_url": "https://github.com/my-org/my-repo.git",
    "setup_command": "pip install -r requirements.txt",
    "run_command": "torchrun --nproc_per_node=1 --nnodes=1:4 --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 -m my_module.train",
    "gcp_project": "my-gcp-project",
    "machine_type": "a2-highgpu-1g",
    "accelerator_type": "nvidia-tesla-a100",
    "accelerator_count": 1,
    "min_nodes": 1,
    "max_nodes": 4,
    "candidate_zones": ["us-central1-a", "us-central1-b", "us-east1-b"],
    "state": "active",
    "success_artifact_gcs": "gs://my-bucket/runs/DONE.json",
    "gcs_bucket": "gs://my-orchestrator-bucket"
}
```

## Mode 2: Parallel Sharded Batch Evaluation / Inference (`"mode": "sharded_batch"`)
For high-throughput batched evaluation, offline inference, or ETL across independent Spot GPUs:
- Each shard (`0 .. num_shards-1`) runs independently with `SHARD_INDEX` (`WORKER_INDEX`) and `NUM_SHARDS` (`NUM_WORKERS`) exported.
- Workers fan out across `candidate_zones` with zero master bottleneck or NCCL coupling.
- Completed shards (checked via `shard_artifact_template`) are skipped; preempted shards are automatically retried in fresh zones.

```bash
spot-orchestrator submit-batch 
  --job-id eval-my-model 
  --project my-gcp-project 
  --bucket gs://my-orchestrator-bucket 
  --num-shards 4 
  --machine-type g2-standard-8 
  --accelerator-type nvidia-l4 
  --run-command 'python3 -m my_pkg.eval --shard-index $SHARD_INDEX --num-shards $NUM_SHARDS' 
  --shard-artifact-template 'gs://my-bucket/eval/shards/shard_{shard_index}_of_{num_shards}.done' 
  --success-artifact-gcs 'gs://my-bucket/eval/DONE.json'
```

## Monitoring & Stopping
```bash
spot-orchestrator status --project my-gcp-project --bucket gs://my-orchestrator-bucket
```
To stop a job, set `"state": "stopped"` in its JSON and resubmit.

## Multi-GPU & Custom Images
- **Built-in GPU machine types (`a2-ultragpu-4g`, `a3-*`):** set `"accelerator_type": null` in your job JSON; `provision.py` automatically configures `--maintenance-policy=TERMINATE` and `--instance-termination-action=DELETE` without passing a redundant `--accelerator` flag.
- **Custom VM images:** specify `"image"` and optional `"image_project"` in the job JSON (`disk_size_gb` must be `>=` the image's disk size).
- **Tarball / GCS code distribution:** set `"repo_url": ""` to skip `git clone` and fetch your code bundle in `setup_command`.

## AI Agent Skill
See [`SKILL.md`](SKILL.md) for agent-ready operational instructions covering both `elastic` and `sharded_batch` workflows.
