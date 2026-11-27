# GCP Spot Orchestrator

A serverless, file-driven orchestrator for deploying fault-tolerant PyTorch Elastic training clusters on GCP Spot instances.

## Installation
pip install gcp-spot-orchestrator

## Setup
Deploy the centralized control plane (a lightweight e2-micro VM) to your GCP project:
spot-orchestrator setup --project my-gcp-project --bucket gs://my-orchestrator-bucket

## Usage
Define your job in a job.json file:
{
    "job_id": "my-distributed-run",
    "repo_url": "https://github.com/my-org/my-repo.git",
    "setup_command": "pip install -r requirements.txt",
    "run_command": "torchrun --nproc_per_node=1 -m my_module.train",
    "gcp_project": "my-gcp-project",
    "gcp_zone": "us-east1-b",
    "machine_type": "a2-highgpu-1g",
    "accelerator_type": "nvidia-tesla-a100",
    "accelerator_count": 1,
    "min_nodes": 2,
    "max_nodes": 8,
    "state": "active",
    "success_artifact_gcs": "gs://my-bucket/logs/learning_curves.png",
    "gcs_bucket": "gs://my-bucket"
}

Submit the job to the cloud orchestrator:
spot-orchestrator submit job.json --bucket gs://my-orchestrator-bucket

To stop a job, change "state": "stopped" in the JSON file and resubmit.
