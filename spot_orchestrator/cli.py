import json
import os
import subprocess
import click


@click.group()
def cli():
    """GCP Spot Orchestrator CLI (Elastic Training + Sharded Batch Inference/Eval)."""
    pass


@cli.command()
@click.option("--project", required=True, help="GCP Project ID")
@click.option("--bucket", required=True, help="GCS Bucket for orchestrator state (e.g. gs://my-bucket)")
@click.option("--zone", default="us-east1-b", help="Zone for the orchestrator VM")
def setup(project, bucket, zone):
    """Provisions the e2-micro orchestrator VM and GCS bucket."""
    click.echo(f"Setting up orchestrator in {project}...")

    region = "-".join(zone.split("-")[:2])
    subprocess.run(["gcloud", "storage", "buckets", "create", bucket, f"--project={project}", f"--location={region}"], capture_output=True)

    res = subprocess.run(["gcloud", "projects", "describe", project, "--format=value(projectNumber)"], capture_output=True, text=True)
    if res.returncode == 0:
        project_number = res.stdout.strip()
        sa = f"serviceAccount:{project_number}-compute@developer.gserviceaccount.com"
        subprocess.run(["gcloud", "storage", "buckets", "add-iam-policy-binding", bucket, f"--member={sa}", "--role=roles/storage.admin", f"--project={project}"], capture_output=True)
        subprocess.run(["gcloud", "projects", "add-iam-policy-binding", project, f"--member={sa}", "--role=roles/compute.instanceAdmin.v1"], capture_output=True)
        subprocess.run(["gcloud", "projects", "add-iam-policy-binding", project, f"--member={sa}", "--role=roles/iam.serviceAccountUser"], capture_output=True)

    startup_script = f"""#!/bin/bash
exec > /var/log/orchestrator.log 2>&1
export PATH="/root/.local/bin:$PATH"
if ! command -v uv &> /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  source /root/.local/bin/env
fi
uv pip install gcp-spot-orchestrator
nohup python3 -c "import logging; logging.basicConfig(level=logging.INFO); from spot_orchestrator.daemon import SpotDaemon; SpotDaemon('{bucket.replace('gs://', '')}', '{project}').run()" > /var/log/orchestrator.out 2>&1 &
"""
    w_path = "/tmp/orchestrator_startup.sh"
    with open(w_path, "w", encoding="utf-8") as f:
        f.write(startup_script)

    cmd = [
        "gcloud", "compute", "instances", "create", "spot-orchestrator-plane",
        f"--project={project}", f"--zone={zone}", "--machine-type=e2-micro",
        "--scopes=https://www.googleapis.com/auth/cloud-platform",
        f"--metadata-from-file=startup-script={w_path}", "--quiet",
    ]
    subprocess.run(cmd)
    click.echo("Orchestrator VM launched!")


@cli.command()
@click.argument("job_file")
@click.option("--bucket", required=True, help="GCS Bucket for orchestrator state (e.g. gs://my-bucket)")
def submit(job_file, bucket):
    """Submits a JSON job definition to the orchestrator queue."""
    dest = f"{bucket.rstrip('/')}/jobs/{os.path.basename(job_file)}"
    subprocess.run(["gcloud", "storage", "cp", job_file, dest], check=True)
    click.echo(f"Job {job_file} submitted to {dest}")


@cli.command("submit-batch")
@click.option("--job-id", required=True, help="Unique job identifier")
@click.option("--project", required=True, help="GCP Project ID")
@click.option("--bucket", required=True, help="Orchestrator GCS bucket (gs://...)")
@click.option("--run-command", required=True, help="Command to execute per shard (reads SHARD_INDEX/NUM_SHARDS)")
@click.option("--setup-command", default="true", help="Per-node setup shell command")
@click.option("--repo-url", default="", help="Optional git repository URL to clone")
@click.option("--machine-type", default="g2-standard-8")
@click.option("--accelerator-type", default="nvidia-l4")
@click.option("--accelerator-count", default=1, type=int)
@click.option("--num-shards", default=4, type=int)
@click.option("--zones", default="us-east1-c,us-central1-a,us-west1-b", help="Comma-separated candidate zones")
@click.option("--disk-size-gb", default=2048, type=int)
@click.option("--shard-artifact-template", default="", help="GCS URI template with {shard_index} and {num_shards}")
@click.option("--success-artifact-gcs", default="", help="Final merged GCS artifact URI signaling completion")
@click.option("--fallback-after-retries", default=None, type=int, help="Opt-in: switch to reserved/standard after N Spot failures")
@click.option("--fallback-after-minutes", default=None, type=float, help="Opt-in: switch to reserved/standard after X minutes without Spot capacity")
@click.option("--fallback-reservation", default="", help="Optional specific GCP reservation name for fallback")
@click.option("--fallback-max-nodes", default=None, type=int, help="Optional node cap when fallback activates")
def submit_batch(
    job_id,
    project,
    bucket,
    run_command,
    setup_command,
    repo_url,
    machine_type,
    accelerator_type,
    accelerator_count,
    num_shards,
    zones,
    disk_size_gb,
    shard_artifact_template,
    success_artifact_gcs,
    fallback_after_retries,
    fallback_after_minutes,
    fallback_reservation,
    fallback_max_nodes,
):
    """Creates and submits a parallel `sharded_batch` inference/evaluation job."""
    job = {
        "job_id": job_id,
        "mode": "sharded_batch",
        "gcp_project": project,
        "gcs_bucket": bucket.rstrip("/"),
        "repo_url": repo_url,
        "setup_command": setup_command,
        "run_command": run_command,
        "machine_type": machine_type,
        "accelerator_type": accelerator_type or None,
        "accelerator_count": accelerator_count,
        "disk_size_gb": disk_size_gb,
        "num_shards": num_shards,
        "candidate_zones": [z.strip() for z in zones.split(",") if z.strip()],
        "shard_artifact_template": shard_artifact_template,
        "success_artifact_gcs": success_artifact_gcs,
        "state": "active",
    }
    if fallback_after_retries is not None or fallback_after_minutes is not None:
        job["fallback"] = {
            "enabled": True,
            "provisioning_model": "STANDARD",
            "reservation_affinity": "specific" if fallback_reservation else "any",
            "reservation_name": fallback_reservation or None,
            "after_spot_failures": fallback_after_retries,
            "after_minutes_without_capacity": fallback_after_minutes,
            "max_nodes": fallback_max_nodes,
        }
    local_file = f"/tmp/job_{job_id}.json"
    with open(local_file, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2)
    dest = f"{bucket.rstrip('/')}/jobs/job_{job_id}.json"
    subprocess.run(["gcloud", "storage", "cp", local_file, dest], check=True)
    click.echo(f"Sharded batch job [{job_id}] ({num_shards} shards) submitted to {dest}")


@cli.command()
@click.option("--project", required=True, help="GCP Project ID")
@click.option("--bucket", required=True, help="Orchestrator GCS bucket (gs://...)")
def status(project, bucket):
    """Displays queued jobs and currently running Spot instances."""
    click.echo("=== QUEUED JOBS ===")
    subprocess.run(["gcloud", "storage", "ls", f"{bucket.rstrip('/')}/jobs/"], check=False)
    click.echo("\n=== ACTIVE GCP INSTANCES ===")
    subprocess.run(["gcloud", "compute", "instances", "list", f"--project={project}"], check=False)


if __name__ == "__main__":
    cli()
