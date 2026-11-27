import subprocess
import time
import logging

logger = logging.getLogger("spot_orchestrator.provision")

def generate_worker_script(job, rank, master_ip):
    resolve_master = ""
    if master_ip == "self_lookup":
        resolve_master = "MASTER_ADDR=\x24(curl -s -H 'Metadata-Flavor: Google' 'http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/ip')"
        master_ip_var = "$MASTER_ADDR"
    else:
        master_ip_var = master_ip

    git_url = job["repo_url"]
    if job.get("github_token_env"):
        git_url = git_url.replace("https://", "https://$" + job["github_token_env"] + "@")

    setup_cmd = job.get("setup_command", "pip install -r requirements.txt")
    run_cmd = job["run_command"]
    max_duration = job.get("max_duration_seconds", 86400)

    script = f"""#!/bin/bash
exec > /var/log/spot_job.log 2>&1
echo "=== Starting Elastic Node [Job: {job['job_id']} | Rank: {rank}] ==="

INSTANCE=\x24(curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/name")
ZONE=\x24(curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/zone" | cut -d/ -f4)

finish() {{
  echo "=== Job exiting ==="
  gcloud storage cp /var/log/spot_job.log {job['gcs_bucket']}/logs/{job['job_id']}/worker-{rank}.log || true
  gcloud compute instances delete "\x24INSTANCE" --zone="\x24ZONE" --quiet || shutdown -h now
}}
trap finish EXIT

(
  sleep {max_duration}
  gcloud compute instances delete "\x24INSTANCE" --zone="\x24ZONE" --quiet || shutdown -h now
) &

export PATH="/root/.local/bin:\x24PATH"

mkdir -p /opt/job
cd /opt/job

echo "Cloning repository..."
git clone {git_url} .

echo "Running setup command..."
{setup_cmd}

{resolve_master}
export MASTER_ADDR="{master_ip_var}"
export MASTER_PORT=29500
export NODE_RANK={rank}
export NCCL_SOCKET_IFNAME=ens4

echo "Executing payload..."
{run_cmd}
"""
    return script

def launch_master(job, target_zone):
    job_id = job["job_id"]
    project = job["gcp_project"]
    machine_type = job["machine_type"]
    accel_type = job.get("accelerator_type")
    accel_count = job.get("accelerator_count", 0)
    disk_size = job.get("disk_size_gb", 500)
    
    master_name = f"{job_id}-master-{target_zone}"
    master_script = generate_worker_script(job, rank=0, master_ip="self_lookup")
    w_path = f"/tmp/{master_name}.sh"
    with open(w_path, "w") as f: f.write(master_script)
        
    cmd_master = [
        "gcloud", "compute", "instances", "create", master_name,
        f"--project={project}", f"--zone={target_zone}", f"--machine-type={machine_type}",
        f"--boot-disk-size={disk_size}GB", "--provisioning-model=SPOT",
        "--scopes=https://www.googleapis.com/auth/cloud-platform",
        f"--metadata-from-file=startup-script={w_path}",
        "--quiet", "--async"
    ]
    if accel_type:
        cmd_master.insert(-2, f"--accelerator=type={accel_type},count={accel_count}")
        cmd_master.insert(-2, "--maintenance-policy=TERMINATE")
        cmd_master.insert(-2, "--instance-termination-action=DELETE")
    
    # Must specify the image
    cmd_master.insert(-2, "--image=pi05-train-env-20261107")
    cmd_master.insert(-2, f"--image-project={project}")
    
    subprocess.run(cmd_master, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def launch_workers(job, target_zone, master_ip, current_rank_offset, needed):
    job_id = job["job_id"]
    project = job["gcp_project"]
    machine_type = job["machine_type"]
    accel_type = job.get("accelerator_type")
    accel_count = job.get("accelerator_count", 0)
    disk_size = job.get("disk_size_gb", 500)
    
    for i in range(needed):
        rank = current_rank_offset + i
        worker_name = f"{job_id}-worker-{rank}-{target_zone}"
        script = generate_worker_script(job, rank, master_ip)
        wp = f"/tmp/{worker_name}.sh"
        with open(wp, "w") as f: f.write(script)
        
        cmd_w = [
            "gcloud", "compute", "instances", "create", worker_name,
            f"--project={project}", f"--zone={target_zone}", f"--machine-type={machine_type}",
            f"--boot-disk-size={disk_size}GB", "--provisioning-model=SPOT",
            "--scopes=https://www.googleapis.com/auth/cloud-platform",
            f"--metadata-from-file=startup-script={wp}",
            "--quiet", "--async"
        ]
        if accel_type:
            cmd_w.insert(-2, f"--accelerator=type={accel_type},count={accel_count}")
            cmd_w.insert(-2, "--maintenance-policy=TERMINATE")
            cmd_w.insert(-2, "--instance-termination-action=DELETE")
            
        cmd_w.insert(-2, "--image=pi05-train-env-20261107")
        cmd_w.insert(-2, f"--image-project={project}")
        
        subprocess.run(cmd_w, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)