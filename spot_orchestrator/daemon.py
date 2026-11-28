import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from spot_orchestrator.provision import (
    launch_master,
    launch_shard_worker,
    launch_workers,
)

logger = logging.getLogger("spot_orchestrator.daemon")


class SpotDaemon:
    def __init__(self, bucket_name: str, project: str = "utterx", poll_interval: int = 120):
        self.bucket = bucket_name
        self.project = project
        self.poll_interval = poll_interval
        self.jobs_prefix = f"gs://{self.bucket}/jobs/"

    def get_active_jobs(self) -> List[Tuple[str, Dict[str, Any]]]:
        res = subprocess.run(["gcloud", "storage", "ls", self.jobs_prefix], capture_output=True, text=True)
        if res.returncode != 0:
            return []
        files = [line.strip() for line in res.stdout.splitlines() if line.strip().endswith(".json")]
        jobs: List[Tuple[str, Dict[str, Any]]] = []
        for f in files:
            tmp_path = f"/tmp/{Path(f).name}"
            subprocess.run(["gcloud", "storage", "cp", f, tmp_path], capture_output=True)
            try:
                with open(tmp_path, "r", encoding="utf-8") as fp:
                    jobs.append((f, json.load(fp)))
            except Exception as e:
                logger.error("Failed to parse job %s: %s", f, e)
        return jobs

    def get_train_instances(self, job_id: str, zone: Optional[str] = None) -> List[Dict[str, Any]]:
        cmd = [
            "gcloud", "compute", "instances", "list",
            f"--project={self.project}",
            f"--filter=name~^{job_id}-",
            "--format=json",
        ]
        if zone:
            cmd.insert(-1, f"--zones={zone}")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            try:
                items = json.loads(res.stdout)
                prefixes = (f"{job_id}-master-", f"{job_id}-worker-", f"{job_id}-shard-")
                return [i for i in items if i.get("name", "").startswith(prefixes)]
            except Exception:
                pass
        return []

    def get_master_ip(self, job_id: str, zone: str) -> Optional[str]:
        res = subprocess.run(
            [
                "gcloud", "compute", "instances", "describe", f"{job_id}-master-{zone}",
                f"--zone={zone}",
                f"--project={self.project}",
                "--format=value(networkInterfaces[0].networkIP)",
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            return res.stdout.strip() or None
        return None

    def gcs_exists(self, uri: str) -> bool:
        if not uri:
            return False
        res = subprocess.run(["gcloud", "storage", "ls", uri], capture_output=True)
        return res.returncode == 0

    def is_success(self, job: Dict[str, Any]) -> bool:
        artifact_path = job.get("success_artifact_gcs")
        if not artifact_path:
            return False
        return self.gcs_exists(artifact_path)

    def cleanup_all(self, job_id: str) -> None:
        logger.info("[%s] Cleaning up ALL stranded nodes...", job_id)
        instances = self.get_train_instances(job_id)
        for i in instances:
            zone = i["zone"].split("/")[-1]
            subprocess.run(
                [
                    "gcloud", "compute", "instances", "delete", i["name"],
                    f"--zone={zone}", "--quiet", f"--project={self.project}",
                ],
                capture_output=True,
            )

    def cleanup_zone(self, job_id: str, zone: str) -> None:
        logger.info("[%s] Cleaning up losing zone %s...", job_id, zone)
        instances = self.get_train_instances(job_id, zone)
        for i in instances:
            subprocess.run(
                [
                    "gcloud", "compute", "instances", "delete", i["name"],
                    f"--zone={zone}", "--quiet", f"--project={self.project}",
                ],
                capture_output=True,
            )

    def _active_shard_indices(self, job_id: str, instances: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
        """Maps shard_idx -> active instances for a sharded_batch job."""
        active: Dict[int, List[Dict[str, Any]]] = {}
        prefix = f"{job_id}-shard-"
        for inst in instances:
            if inst.get("status") not in ("RUNNING", "PROVISIONING", "STAGING"):
                continue
            name = inst.get("name", "")
            if not name.startswith(prefix):
                continue
            rest = name[len(prefix):]
            try:
                shard_idx = int(rest.split("-")[0])
                active.setdefault(shard_idx, []).append(inst)
            except ValueError:
                continue
        return active

    def process_sharded_batch_job(self, gcs_path: str, job: Dict[str, Any]) -> None:
        """Schedules independent, fault-tolerant parallel Spot workers across shards & zones.

        Ideal for large-scale batch model evaluation, inference, or ETL:
        - Each shard (0..num_shards-1) runs independently on its own Spot VM with
          WORKER_INDEX / SHARD_INDEX and NUM_WORKERS / NUM_SHARDS exported.
        - Completed shards (detected via `shard_artifact_template`) are never respawned.
        - Incomplete shards without an active VM fan out round-robin across `candidate_zones`
          (up to `max_concurrent_shards`, defaulting to `num_shards`).
        """
        job_id = job["job_id"]
        num_shards = int(job.get("num_shards") or job.get("max_nodes", 1))
        max_concurrent = int(job.get("max_concurrent_shards") or num_shards)
        candidate_zones = job.get("candidate_zones") or [job.get("gcp_zone", "us-east1-b")]
        shard_template = job.get("shard_artifact_template") or ""

        # Determine which shards have already produced their GCS artifact
        done_shards = set()
        if shard_template:
            for idx in range(num_shards):
                uri = shard_template.format(shard_index=idx, num_shards=num_shards, job_id=job_id)
                if self.gcs_exists(uri):
                    done_shards.add(idx)

        if shard_template and len(done_shards) == num_shards and not job.get("success_artifact_gcs"):
            logger.info("[%s] All %d/%d shards complete. Cleaning up.", job_id, num_shards, num_shards)
            self.cleanup_all(job_id)
            return

        instances = self.get_train_instances(job_id)
        active_by_shard = self._active_shard_indices(job_id, instances)
        active_count = sum(len(v) for v in active_by_shard.values())

        # Rotate zone offset on every poll so preempted shards automatically retry in fresh zones
        zone_offset = int(job.get("_zone_cursor", 0))
        launched = 0

        for idx in range(num_shards):
            if idx in done_shards:
                continue
            if idx in active_by_shard:
                continue
            if active_count + launched >= max_concurrent:
                break
            target_zone = candidate_zones[(idx + zone_offset) % len(candidate_zones)]
            logger.info(
                "[%s] Launching sharded_batch worker shard=%d/%d in zone=%s",
                job_id,
                idx,
                num_shards,
                target_zone,
            )
            launch_shard_worker(job, shard_idx=idx, target_zone=target_zone)
            launched += 1

        if launched > 0:
            job["_zone_cursor"] = (zone_offset + 1) % max(1, len(candidate_zones))
            tmp_file = f"/tmp/temp_{job_id}.json"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(job, f)
            subprocess.run(["gcloud", "storage", "cp", tmp_file, gcs_path], capture_output=True)

    def process_job(self, gcs_path: str, job: Dict[str, Any]) -> None:
        job_id = job["job_id"]
        state = job.get("state", "active")

        if state == "stopped":
            logger.info("[%s] Job state is 'stopped'. Cleaning up.", job_id)
            self.cleanup_all(job_id)
            return

        if self.is_success(job):
            logger.info("[%s] SUCCESS: Artifacts found. Job complete.", job_id)
            self.cleanup_all(job_id)
            return

        if job.get("mode") == "sharded_batch":
            self.process_sharded_batch_job(gcs_path, job)
            return

        candidate_zones = job.get("candidate_zones", [job.get("gcp_zone", "us-east1-b")])
        locked_zone = job.get("locked_zone")
        max_nodes = job.get("max_nodes", 1)

        # If we have a locked zone, just manage that zone
        if locked_zone:
            instances = self.get_train_instances(job_id, locked_zone)
            running = [i for i in instances if i.get("status") in ("RUNNING", "PROVISIONING", "STAGING")]
            if len(running) == 0:
                logger.info("[%s] Locked zone %s lost all nodes. Unlocking and sweeping...", job_id, locked_zone)
                self.cleanup_all(job_id)
                job.pop("locked_zone", None)
                with open("/tmp/temp_job.json", "w", encoding="utf-8") as f:
                    json.dump(job, f)
                subprocess.run(["gcloud", "storage", "cp", "/tmp/temp_job.json", gcs_path], capture_output=True)
            else:
                if len(running) < max_nodes:
                    needed = max_nodes - len(running)
                    logger.info("[%s] Locked zone %s has %d/%d. Requesting %d more...", job_id, locked_zone, len(running), max_nodes, needed)
                    master_ip = self.get_master_ip(job_id, locked_zone)
                    if master_ip:
                        highest_rank = 0
                        for r in running:
                            if "worker-" in r["name"]:
                                try:
                                    hr = int(r["name"].split("worker-")[1].split("-")[0])
                                    if hr > highest_rank:
                                        highest_rank = hr
                                except Exception:
                                    pass
                        launch_workers(job, locked_zone, master_ip, current_rank_offset=highest_rank + 1, needed=needed)
                    else:
                        logger.info("[%s] Master IP not ready yet. Waiting for next polling cycle.", job_id)
                return

        # SWEEP PHASE (Elastic DDP training)
        all_instances = self.get_train_instances(job_id)
        sweep_active = len(all_instances) > 0

        if not sweep_active:
            logger.info("[%s] Initiating Parallel Zone Sweep across %s...", job_id, candidate_zones)
            for z in candidate_zones:
                launch_master(job, z)
            return

        best_zone = None
        best_zone_running = 0
        for z in candidate_zones:
            z_instances = [i for i in all_instances if z in i["zone"] and i.get("status") in ("RUNNING", "PROVISIONING", "STAGING")]
            if len(z_instances) > best_zone_running:
                best_zone_running = len(z_instances)
                best_zone = z

        if best_zone_running > 0 and best_zone:
            logger.info("[%s] Sweep Winner: %s got the Master node. Locking zone.", job_id, best_zone)
            for z in candidate_zones:
                if z != best_zone:
                    self.cleanup_zone(job_id, z)

            job["locked_zone"] = best_zone
            with open("/tmp/temp_job.json", "w", encoding="utf-8") as f:
                json.dump(job, f)
            subprocess.run(["gcloud", "storage", "cp", "/tmp/temp_job.json", gcs_path], capture_output=True)

            needed = max_nodes - 1
            if needed > 0:
                time.sleep(5)
                master_ip = self.get_master_ip(job_id, best_zone)
                if master_ip:
                    launch_workers(job, best_zone, master_ip, current_rank_offset=1, needed=needed)
        else:
            logger.info("[%s] Sweep failed across all zones. Clearing sweep.", job_id)
            self.cleanup_all(job_id)

    def run(self) -> None:
        logger.info("Starting Centralized Control Plane Orchestrator (Elastic + Sharded Batch Enabled)...")
        while True:
            jobs = self.get_active_jobs()
            if not jobs:
                logger.info("No active jobs found in queue. Sleeping...")
            for path, job in jobs:
                try:
                    self.process_job(path, job)
                except Exception as e:
                    logger.error("Error processing job %s: %s", job.get("job_id", "unknown"), e)
            time.sleep(self.poll_interval)
