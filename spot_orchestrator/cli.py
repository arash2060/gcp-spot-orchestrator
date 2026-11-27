import click
import subprocess
import os

@click.group()
def cli():
    """GCP Spot Orchestrator CLI."""
    pass

@cli.command()
@click.option('--project', required=True, help='GCP Project ID')
@click.option('--bucket', required=True, help='GCS Bucket for orchestrator state (e.g. gs://my-bucket)')
@click.option('--zone', default='us-east1-b', help='Zone for the orchestrator VM')
def setup(project, bucket, zone):
    """Provisions the e2-micro orchestrator VM and GCS bucket."""
    click.echo(f"Setting up orchestrator in {project}...")
    
    # 1. Create Bucket
    region = "-".join(zone.split("-")[:2])
    subprocess.run(["gcloud", "storage", "buckets", "create", bucket, f"--project={project}", f"--location={region}"], capture_output=True)
    
    # 1.5 Fix IAM Permissions
    # Get project number to format the default compute service account
    res = subprocess.run(["gcloud", "projects", "describe", project, "--format=value(projectNumber)"], capture_output=True, text=True)
    if res.returncode == 0:
        project_number = res.stdout.strip()
        sa = f"serviceAccount:{project_number}-compute@developer.gserviceaccount.com"
        # Grant bucket read/write so daemon can read jobs
        subprocess.run(["gcloud", "storage", "buckets", "add-iam-policy-binding", bucket, f"--member={sa}", "--role=roles/storage.admin", f"--project={project}"], capture_output=True)
        # Grant compute instance admin so daemon can launch worker nodes
        subprocess.run(["gcloud", "projects", "add-iam-policy-binding", project, f"--member={sa}", "--role=roles/compute.instanceAdmin.v1"], capture_output=True)
        subprocess.run(["gcloud", "projects", "add-iam-policy-binding", project, f"--member={sa}", "--role=roles/iam.serviceAccountUser"], capture_output=True)
    
    # 2. Upload daemon script (Assuming installed via pip, we can just run it directly on the VM)
    startup_script = f"""#!/bin/bash
exec > /var/log/orchestrator.log 2>&1
export PATH="/root/.local/bin:\\$PATH"
if ! command -v uv &> /dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  source /root/.local/bin/env
fi
# Install the package
uv pip install gcp-spot-orchestrator
# Run the daemon
nohup python3 -c "import logging; logging.basicConfig(level=logging.INFO); from spot_orchestrator.daemon import SpotDaemon; SpotDaemon('{bucket.replace('gs://', '')}', '{project}').run()" > /var/log/orchestrator.out 2>&1 &
"""
    w_path = "/tmp/orchestrator_startup.sh"
    with open(w_path, "w") as f:
        f.write(startup_script.replace('\\$', '$'))

    cmd = [
        "gcloud", "compute", "instances", "create", "spot-orchestrator-plane",
        f"--project={project}", f"--zone={zone}", "--machine-type=e2-micro",
        "--scopes=https://www.googleapis.com/auth/cloud-platform",
        f"--metadata-from-file=startup-script={w_path}", "--quiet"
    ]
    subprocess.run(cmd)
    click.echo("Orchestrator VM launched!")

@cli.command()
@click.argument('job_file')
@click.option('--bucket', required=True, help='GCS Bucket for orchestrator state (e.g. gs://my-bucket)')
def submit(job_file, bucket):
    """Submits a JSON job definition to the orchestrator queue."""
    dest = f"{bucket.rstrip('/')}/jobs/{os.path.basename(job_file)}"
    subprocess.run(["gcloud", "storage", "cp", job_file, dest])
    click.echo(f"Job {job_file} submitted to {dest}")

if __name__ == '__main__':
    cli()
