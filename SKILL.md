---
name: gcp-spot-orchestrator
description: Deploy and operate fault-tolerant PyTorch Elastic training clusters and parallel sharded batch inference/evaluation fleets on GCP Spot VMs using gcp-spot-orchestrator.
---

# GCP Spot Orchestrator Skill

Use this skill when launching, scaling, debugging, or monitoring GPU workloads on GCP Spot instances via `gcp-spot-orchestrator`.

## Architecture
- **Control Plane (Stateless — Serverless OR `e2-micro`):**
  - **Serverless (recommended):** Cloud Run service (`spot_orchestrator.server`, `--max-instances=1 --concurrency=1`) invoked every 1–2 minutes by Cloud Scheduler (`POST /reconcile`), running `SpotDaemon.reconcile_once()` with non-blocking async VM creates/deletes and scaling to zero between ticks. Survives multi-hour Spot stockouts with zero timeout risk.
  - **Always-On VM:** `e2-micro` running `SpotDaemon(bucket, project, poll_interval).run()`.
- **Job Queue & State:** declarative JSON files in `gs://<bucket>/jobs/` (100% of state lives in GCS + GCE API, not in local memory).
- **Logs:** every Spot VM traps `EXIT` and uploads `/var/log/spot_job.log` to `gs://<bucket>/logs/<job_id>/{worker,shard}-<idx>.log` before self-deleting.
- **Auto-Termination:** once `success_artifact_gcs` exists in GCS (or `"state": "stopped"`), `SpotDaemon` fires async batched deletes for all remaining nodes.

## Supported Modes

### 1. PyTorch Elastic Distributed Training (`"mode": "elastic"`, default)
- Sweeps `candidate_zones` in parallel to acquire a Spot `master`, locks the winning zone, deletes losing sweep VMs, and scales workers (`worker-1 .. worker-(max_nodes-1)`) up to `max_nodes`.
- Exports `MASTER_ADDR`, `MASTER_PORT=29500`, `NODE_RANK`, `WORKER_INDEX`, `NUM_WORKERS`, and `NCCL_SOCKET_IFNAME=ens4`.
- **Best practices:**
  - Use `--rdzv_endpoint=$MASTER_ADDR:29500` and `--max_restarts=10` with `torchrun`.
  - Export `TORCH_NCCL_ENABLE_MONITORING=0 TORCH_NCCL_ASYNC_ERROR_HANDLING=1` to avoid sticky TCPStore flight-recorder aborts after worker restarts.
  - Pre-sync weights and datasets in `setup_command` before `torchrun` so nodes enter NCCL rendezvous simultaneously.
  - Save checkpoints frequently (e.g. every 100 steps) to GCS and resume on startup.

### 2. Parallel Sharded Batch Inference / Evaluation (`"mode": "sharded_batch"`)
- Launches independent Spot workers (`<job_id>-shard-<idx>-<zone>`) round-robin across `candidate_zones` with zero master bottleneck or NCCL coupling.
- Exports `SHARD_INDEX` (`WORKER_INDEX`) and `NUM_SHARDS` (`NUM_WORKERS`).
- **Shard-level fault tolerance:** set `shard_artifact_template` (e.g. `gs://bucket/eval/shards/shard_{shard_index}_of_{num_shards}.done`). Completed shards are never respawned; preempted shards retry automatically in rotated zones.
- Set `repo_url: ""` to skip `git clone` when pulling a packaged code tarball from GCS in `setup_command`.

## Machine Types & Multi-GPU Support
- **Single-GPU Spot:** `g2-standard-8` (`nvidia-l4`, count `1`) or `a2-highgpu-1g` (`nvidia-tesla-a100`, count `1`).
- **Built-in Multi-GPU Spot (`a2-ultragpu-4g`, `a3-*`):** set `"accelerator_type": null` — `provision.py` automatically attaches `--maintenance-policy=TERMINATE --instance-termination-action=DELETE` without passing a redundant `--accelerator` flag.
- **Boot disk sizing:** `disk_size_gb` MUST be `>=` the source image's `diskSizeGb` (check via `gcloud compute images describe <image> --format="value(diskSizeGb)"`).
- **Job ID isolation:** keep `job_id` values short and unique (`<job_id>-{master,worker,shard}-*` matching).

## Opt-In Reserved / Standard Instance Fallback
Fallback is **disabled by default** so jobs never incur non-Spot charges unexpectedly. To configure a backup plan when Spot stock is scarce, add a `fallback` block to any `elastic` or `sharded_batch` job JSON (or pass `--fallback-after-retries` / `--fallback-after-minutes` / `--fallback-reservation` / `--fallback-max-nodes` to `submit-batch`):
```json
"fallback": {
  "enabled": true,
  "provisioning_model": "STANDARD",
  "reservation_affinity": "any",
  "reservation_name": null,
  "after_spot_failures": 5,
  "after_minutes_without_capacity": 30,
  "max_nodes": 1,
  "zones": ["us-central1-a"]
}
```
- When triggered, `SpotDaemon` persists `_fallback_active: true`, drops Spot-only `--instance-termination-action=DELETE`, switches to `--provisioning-model=STANDARD`, and attaches `--reservation-affinity=specific --reservation=<name>` (or `--reservation-affinity=any`).

## Common CLI Commands
```bash
# Option A (Serverless): Deploy Cloud Run reconciler + Cloud Scheduler cron
spot-orchestrator deploy-serverless --project <project> --bucket gs://<bucket> --region us-east1 --schedule "*/2 * * * *"

# Option B (VM): Provision e2-micro control plane VM & GCS bucket
spot-orchestrator setup --project <project> --bucket gs://<bucket> --zone us-east1-b

# Run one stateless reconciliation tick immediately
spot-orchestrator reconcile --project <project> --bucket gs://<bucket>

# Submit an elastic training job JSON
spot-orchestrator submit job_train.json --bucket gs://<bucket>

# Submit a sharded batch eval/inference job directly
spot-orchestrator submit-batch \
  --job-id eval-model \
  --project <project> \
  --bucket gs://<bucket> \
  --num-shards 4 \
  --machine-type g2-standard-8 \
  --accelerator-type nvidia-l4 \
  --run-command 'python3 -m my_pkg.eval --shard-index $SHARD_INDEX --num-shards $NUM_SHARDS' \
  --shard-artifact-template 'gs://<runs>/eval/shards/shard_{shard_index}_of_{num_shards}.done' \
  --success-artifact-gcs 'gs://<runs>/eval/DONE.json'

# Inspect queued jobs and live Spot VMs
spot-orchestrator status --project <project> --bucket gs://<bucket>
```
