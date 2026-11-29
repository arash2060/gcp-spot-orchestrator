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
        logger.info("[%s] Cleaning up ALL stranded nodes (async)...", job_id)
        instances = self.get_train_instances(job_id)
        by_zone: Dict[str, List[str]] = {}
        for i in instances:
            zone = i["zone"].split("/")[-1]
            by_zone.setdefault(zone, []).append(i["name"])
        for zone, names in by_zone.items():
            subprocess.run(
                [
                    "gcloud", "compute", "instances", "delete", *names,
                    f"--zone={zone}", "--quiet", "--async", f"--project={self.project}",
                ],
                capture_output=True,
            )

    def cleanup_zone(self, job_id: str, zone: str) -> None:
        logger.info("[%s] Cleaning up losing zone %s (async)...", job_id, zone)
        instances = self.get_train_instances(job_id, zone)
        names = [i["name"] for i in instances]
        if names:
            subprocess.run(
                [
                    "gcloud", "compute", "instances", "delete", *names,
                    f"--zone={zone}", "--quiet", "--async", f"--project={self.project}",
                ],
                capture_output=True,
            )

    def _save_job_state(self, gcs_path: str, job: Dict[str, Any]) -> None:
        tmp_file = f"/tmp/temp_{job['job_id']}.json"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(job, f)
        subprocess.run(["gcloud", "storage", "cp", tmp_file, gcs_path], capture_output=True)

    @staticmethod
    def should_activate_fallback(job: Dict[str, Any], now: Optional[float] = None) -> bool:
        """Returns True iff opt-in reserved/standard fallback is enabled and retry/time thresholds are met."""
        fb = job.get("fallback") or {}
        if not fb.get("enabled", False):
            return False
        if job.get("_fallback_active"):
            return True

        failures = int(job.get("_spot_failures", 0))
        max_retries = fb.get("after_spot_failures")
        if max_retries is not None and failures >= int(max_retries):
            return True

        max_minutes = fb.get("after_minutes_without_capacity")
        waiting_since = job.get("_spot_waiting_since")
        if max_minutes is not None and waiting_since is not None:
            cur = time.time() if now is None else now
            if (cur - float(waiting_since)) >= float(max_minutes) * 60.0:
                return True

        return False

    @staticmethod
    def effective_job_for_provisioning(job: Dict[str, Any]) -> Dict[str, Any]:
        """Returns a provisioning copy of `job` with reserved/standard overrides applied if fallback is active."""
        eff = dict(job)
        if not job.get("_fallback_active"):
            eff.setdefault("provisioning_model", "SPOT")
            return eff

        fb = job.get("fallback") or {}
        eff["provisioning_model"] = str(fb.get("provisioning_model", "STANDARD")).upper()
        if fb.get("reservation_name"):
            eff["reservation_name"] = fb["reservation_name"]
        if fb.get("reservation_affinity"):
            eff["reservation_affinity"] = fb["reservation_affinity"]
        elif not fb.get("reservation_name"):
            eff["reservation_affinity"] = "any"
        if fb.get("machine_type"):
            eff["machine_type"] = fb["machine_type"]
        if fb.get("zones"):
            eff["candidate_zones"] = list(fb["zones"])
        if fb.get("max_nodes"):
            eff["max_nodes"] = int(fb["max_nodes"])
        return eff

    def _record_spot_no_capacity(self, job: Dict[str, Any], now: Optional[float] = None) -> bool:
        """Records a Spot capacity failure/wait tick and activates fallback if thresholds are crossed."""
        cur = time.time() if now is None else now
        job["_spot_failures"] = int(job.get("_spot_failures", 0)) + 1
        if not job.get("_spot_waiting_since"):
            job["_spot_waiting_since"] = cur
        if not job.get("_fallback_active") and self.should_activate_fallback(job, now=cur):
            job["_fallback_active"] = True
            fb = job.get("fallback") or {}
            logger.warning(
                "[%s] Spot fallback triggered after %d failures / %.1f min wait -> switching to %s (reservation=%s)",
                job["job_id"],
                job["_spot_failures"],
                (cur - float(job["_spot_waiting_since"])) / 60.0,
                fb.get("provisioning_model", "STANDARD"),
                fb.get("reservation_name") or fb.get("reservation_affinity", "any"),
            )
            return True
        return False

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
        incomplete_shards = [idx for idx in range(num_shards) if idx not in done_shards]

        state_changed = False
        if incomplete_shards and active_count == 0 and job.get("_batch_ever_launched"):
            self._record_spot_no_capacity(job)
            state_changed = True
        elif active_count > 0 and job.get("_spot_waiting_since"):
            job.pop("_spot_waiting_since", None)
            state_changed = True

        eff_job = self.effective_job_for_provisioning(job)
        eff_zones = eff_job.get("candidate_zones") or candidate_zones
        eff_concurrent = min(max_concurrent, int(eff_job.get("max_nodes", max_concurrent))) if job.get("_fallback_active") else max_concurrent
        sweep_fanout = int(job.get("sweep_fanout") or min(4, len(eff_zones)))
        use_sweep = bool(job.get("sweep_zones", True)) and len(eff_zones) > 1

        # 1. Deduplicate any shard that won in multiple zones during a parallel sweep
        for idx, inst_list in list(active_by_shard.items()):
            if len(inst_list) <= 1:
                continue
            # Prefer RUNNING over STAGING/PROVISIONING, then earliest creationTimestamp
            ordered = sorted(
                inst_list,
                key=lambda x: (0 if x.get("status") == "RUNNING" else 1, x.get("creationTimestamp", "")),
            )
            winner = ordered[0]
            losers = ordered[1:]
            logger.info(
                "[%s] Shard %d won in %s; asynchronously deleting %d duplicate zone probe(s).",
                job_id,
                idx,
                winner["zone"].split("/")[-1],
                len(losers),
            )
            by_zone: Dict[str, List[str]] = {}
            for loser in losers:
                z = loser["zone"].split("/")[-1]
                by_zone.setdefault(z, []).append(loser["name"])
            for z, names in by_zone.items():
                subprocess.run(
                    [
                        "gcloud", "compute", "instances", "delete", *names,
                        f"--zone={z}", "--quiet", "--async", f"--project={self.project}",
                    ],
                    capture_output=True,
                )
            active_by_shard[idx] = [winner]

        active_shards_count = len(active_by_shard)
        zone_offset = int(job.get("_zone_cursor", 0))
        launched_shards = 0

        for idx in incomplete_shards:
            if idx in active_by_shard:
                continue
            if active_shards_count + launched_shards >= eff_concurrent:
                break
            if use_sweep:
                # Race up to `sweep_fanout` zones in parallel for this shard
                probe_zones = [eff_zones[(idx + zone_offset + k) % len(eff_zones)] for k in range(sweep_fanout)]
                probe_zones = list(dict.fromkeys(probe_zones))
                logger.info(
                    "[%s] Parallel Zone Sweep for sharded_batch shard=%d/%d across %s (model=%s)",
                    job_id,
                    idx,
                    num_shards,
                    probe_zones,
                    eff_job.get("provisioning_model", "SPOT"),
                )
                for tz in probe_zones:
                    launch_shard_worker(eff_job, shard_idx=idx, target_zone=tz)
            else:
                target_zone = eff_zones[(idx + zone_offset) % len(eff_zones)]
                logger.info(
                    "[%s] Launching sharded_batch worker shard=%d/%d in zone=%s (model=%s)",
                    job_id,
                    idx,
                    num_shards,
                    target_zone,
                    eff_job.get("provisioning_model", "SPOT"),
                )
                launch_shard_worker(eff_job, shard_idx=idx, target_zone=target_zone)
            launched_shards += 1

        if launched_shards > 0:
            job["_batch_ever_launched"] = True
            job["_zone_cursor"] = (zone_offset + 1) % max(1, len(eff_zones))
            state_changed = True

        if state_changed:
            self._save_job_state(gcs_path, job)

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

        eff_job = self.effective_job_for_provisioning(job)
        candidate_zones = eff_job.get("candidate_zones", [job.get("gcp_zone", "us-east1-b")])
        locked_zone = job.get("locked_zone")
        max_nodes = eff_job.get("max_nodes", 1)

        # If we have a locked zone, just manage that zone
        if locked_zone:
            instances = self.get_train_instances(job_id, locked_zone)
            running = [i for i in instances if i.get("status") in ("RUNNING", "PROVISIONING", "STAGING")]
            if len(running) == 0:
                logger.info("[%s] Locked zone %s lost all nodes. Unlocking and sweeping...", job_id, locked_zone)
                self.cleanup_all(job_id)
                job.pop("locked_zone", None)
                self._record_spot_no_capacity(job)
                self._save_job_state(gcs_path, job)
            else:
                if job.get("_spot_waiting_since"):
                    job.pop("_spot_waiting_since", None)
                    self._save_job_state(gcs_path, job)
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
                        launch_workers(eff_job, locked_zone, master_ip, current_rank_offset=highest_rank + 1, needed=needed)
                    else:
                        logger.info("[%s] Master IP not ready yet. Waiting for next polling cycle.", job_id)
                return

        # SWEEP PHASE (Elastic DDP training)
        all_instances = self.get_train_instances(job_id)
        sweep_active = len(all_instances) > 0

        if not sweep_active:
            if job.get("_sweep_attempted"):
                # Prior sweep produced zero surviving nodes -> count as a Spot capacity failure
                self._record_spot_no_capacity(job)
                eff_job = self.effective_job_for_provisioning(job)
                candidate_zones = eff_job.get("candidate_zones", candidate_zones)
            job["_sweep_attempted"] = True
            self._save_job_state(gcs_path, job)
            logger.info(
                "[%s] Initiating Parallel Zone Sweep across %s (model=%s)...",
                job_id,
                candidate_zones,
                eff_job.get("provisioning_model", "SPOT"),
            )
            for z in candidate_zones:
                launch_master(eff_job, z)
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
            job.pop("_sweep_attempted", None)
            job.pop("_spot_waiting_since", None)
            self._save_job_state(gcs_path, job)

            needed = max_nodes - 1
            if needed > 0:
                master_ip = self.get_master_ip(job_id, best_zone)
                if master_ip:
                    launch_workers(eff_job, best_zone, master_ip, current_rank_offset=1, needed=needed)
        else:
            logger.info("[%s] Sweep failed across all zones. Clearing sweep.", job_id)
            self.cleanup_all(job_id)
            self._record_spot_no_capacity(job)
            job.pop("_sweep_attempted", None)
            self._save_job_state(gcs_path, job)

    def reconcile_once(self) -> Dict[str, Any]:
        """Executes a single stateless reconciliation tick across all queued jobs (serverless-safe)."""
        t0 = time.time()
        jobs = self.get_active_jobs()
        results: Dict[str, str] = {}
        if not jobs:
            logger.info("No active jobs found in queue.")
        for path, job in jobs:
            job_id = str(job.get("job_id", "unknown"))
            try:
                self.process_job(path, job)
                results[job_id] = "ok"
            except Exception as e:
                logger.error("Error processing job %s: %s", job_id, e)
                results[job_id] = f"error: {e}"
        return {
            "bucket": self.bucket,
            "project": self.project,
            "jobs_processed": len(jobs),
            "results": results,
            "duration_s": round(time.time() - t0, 3),
        }

    def run(self) -> None:
        logger.info("Starting Centralized Control Plane Orchestrator (Elastic + Sharded Batch Enabled)...")
        while True:
            self.reconcile_once()
            time.sleep(self.poll_interval)
