import logging
import subprocess
from typing import Any, Dict, Optional

logger = logging.getLogger("spot_orchestrator.provision")

DEFAULT_IMAGE = "pi05-train-env-20261107"


def generate_worker_script(
    job: Dict[str, Any],
    rank: int,
    master_ip: Optional[str] = None,
) -> str:
    """Generates a self-terminating Spot VM startup script for elastic or sharded_batch jobs."""
    mode = job.get("mode", "elastic")
    num_workers = int(job.get("num_shards") or job.get("max_nodes", 1))

    resolve_master = ""
    master_ip_var = ""
    if mode == "elastic":
        if master_ip == "self_lookup":
            resolve_master = (
                "MASTER_ADDR=$(curl -s -H 'Metadata-Flavor: Google' "
                "'http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/ip')"
            )
            master_ip_var = "$MASTER_ADDR"
        else:
            master_ip_var = master_ip or ""

    git_url = job.get("repo_url") or ""
    if git_url and job.get("github_token_env"):
        git_url = git_url.replace("https://", "https://$" + job["github_token_env"] + "@")

    clone_block = f'echo "Cloning repository..."\ngit clone {git_url} .' if git_url else 'echo "Skipping git clone (no repo_url)."'
    setup_cmd = job.get("setup_command", "pip install -r requirements.txt")
    run_cmd = job["run_command"]
    max_duration = int(job.get("max_duration_seconds", 86400))
    log_name = f"shard-{rank}.log" if mode == "sharded_batch" else f"worker-{rank}.log"

    elastic_env = ""
    if mode == "elastic":
        elastic_env = (
            f"{resolve_master}\n"
            f'export MASTER_ADDR="{master_ip_var}"\n'
            "export MASTER_PORT=29500\n"
            'export NCCL_SOCKET_IFNAME=$(ip -o -4 route show to default | awk \'{print $5}\' | head -n1)\n'
            'export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"\n'
        )

    return f"""#!/bin/bash
exec > /var/log/spot_job.log 2>&1
echo "=== Starting Spot Node [Job: {job['job_id']} | Mode: {mode} | Index: {rank}/{num_workers}] ==="

INSTANCE=$(curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/name")
ZONE=$(curl -s -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/zone" | cut -d/ -f4)

finish() {{
  echo "=== Job exiting ==="
  gcloud storage cp /var/log/spot_job.log {job['gcs_bucket']}/logs/{job['job_id']}/{log_name} || true
  gcloud compute instances delete "$INSTANCE" --zone="$ZONE" --quiet || shutdown -h now
}}
trap finish EXIT

(
  sleep {max_duration}
  gcloud compute instances delete "$INSTANCE" --zone="$ZONE" --quiet || shutdown -h now
) &

export PATH="/root/.local/bin:$PATH"

mkdir -p /opt/job
cd /opt/job

{clone_block}

echo "Running setup command..."
{setup_cmd}

export JOB_ID="{job['job_id']}"
export JOB_MODE="{mode}"
export NODE_RANK={rank}
export WORKER_INDEX={rank}
export SHARD_INDEX={rank}
export NUM_WORKERS={num_workers}
export NUM_SHARDS={num_workers}
{elastic_env}
echo "Executing payload..."
{run_cmd}
"""


def _build_create_cmd(
    job: Dict[str, Any],
    instance_name: str,
    target_zone: str,
    startup_script_path: str,
) -> list[str]:
    project = job["gcp_project"]
    machine_type = job["machine_type"]
    accel_type = job.get("accelerator_type")
    accel_count = job.get("accelerator_count", 0)
    disk_size = job.get("disk_size_gb", 500)
    image = job.get("image", DEFAULT_IMAGE)
    image_project = job.get("image_project", project)
    provisioning_model = str(job.get("provisioning_model", "SPOT")).upper()
    reservation_affinity = job.get("reservation_affinity")
    reservation_name = job.get("reservation_name")

    cmd = [
        "gcloud", "compute", "instances", "create", instance_name,
        f"--project={project}",
        f"--zone={target_zone}",
        f"--machine-type={machine_type}",
        f"--boot-disk-size={disk_size}GB",
        f"--provisioning-model={provisioning_model}",
        "--scopes=https://www.googleapis.com/auth/cloud-platform",
        f"--metadata-from-file=startup-script={startup_script_path}",
        f"--image={image}",
        f"--image-project={image_project}",
    ]

    if provisioning_model != "SPOT":
        if reservation_name:
            cmd.extend([
                "--reservation-affinity=specific",
                f"--reservation={reservation_name}",
            ])
        elif reservation_affinity:
            cmd.append(f"--reservation-affinity={reservation_affinity}")

    has_builtin_gpu = machine_type.startswith(("a2-ultragpu-", "a3-", "g2-"))
    if accel_type and not machine_type.startswith(("a2-ultragpu-", "a3-")):
        cmd.extend([
            f"--accelerator=type={accel_type},count={accel_count}",
            "--maintenance-policy=TERMINATE",
        ])
        if provisioning_model == "SPOT":
            cmd.append("--instance-termination-action=DELETE")
    elif has_builtin_gpu:
        cmd.append("--maintenance-policy=TERMINATE")
        if provisioning_model == "SPOT":
            cmd.append("--instance-termination-action=DELETE")
    cmd.extend(["--quiet", "--async"])
    return cmd


def launch_master(job: Dict[str, Any], target_zone: str) -> None:
    master_name = f"{job['job_id']}-master-{target_zone}"
    script = generate_worker_script(job, rank=0, master_ip="self_lookup")
    w_path = f"/tmp/{master_name}.sh"
    with open(w_path, "w", encoding="utf-8") as f:
        f.write(script)
    cmd = _build_create_cmd(job, master_name, target_zone, w_path)
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def launch_workers(
    job: Dict[str, Any],
    target_zone: str,
    master_ip: str,
    current_rank_offset: int,
    needed: int,
) -> None:
    for i in range(needed):
        rank = current_rank_offset + i
        worker_name = f"{job['job_id']}-worker-{rank}-{target_zone}"
        script = generate_worker_script(job, rank=rank, master_ip=master_ip)
        wp = f"/tmp/{worker_name}.sh"
        with open(wp, "w", encoding="utf-8") as f:
            f.write(script)
        cmd = _build_create_cmd(job, worker_name, target_zone, wp)
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def launch_shard_worker(job: Dict[str, Any], shard_idx: int, target_zone: str) -> str:
    """Launches an independent Spot worker for a single shard in `sharded_batch` mode."""
    worker_name = f"{job['job_id']}-shard-{shard_idx}-{target_zone}"
    script = generate_worker_script(job, rank=shard_idx, master_ip=None)
    wp = f"/tmp/{worker_name}.sh"
    with open(wp, "w", encoding="utf-8") as f:
        f.write(script)
    cmd = _build_create_cmd(job, worker_name, target_zone, wp)
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return worker_name
