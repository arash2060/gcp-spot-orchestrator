import time
import subprocess
import json
import logging
import os
from pathlib import Path
from spot_orchestrator.provision import launch_master, launch_workers

logger = logging.getLogger("spot_orchestrator.daemon")

class SpotDaemon:
    def __init__(self, bucket_name, project="utterx", poll_interval=120):
        self.bucket = bucket_name
        self.project = project
        self.poll_interval = poll_interval
        self.jobs_prefix = f"gs://{self.bucket}/jobs/"
        
    def get_active_jobs(self):
        res = subprocess.run(["gcloud", "storage", "ls", self.jobs_prefix], capture_output=True, text=True)
        if res.returncode != 0: return []
        files = [line.strip() for line in res.stdout.split('\n') if line.endswith('.json')]
        jobs = []
        for f in files:
            tmp_path = f"/tmp/{Path(f).name}"
            subprocess.run(["gcloud", "storage", "cp", f, tmp_path], capture_output=True)
            try:
                with open(tmp_path, "r") as fp: jobs.append((f, json.load(fp)))
            except Exception as e: logger.error(f"Failed to parse job {f}: {e}")
        return jobs

    def get_train_instances(self, job_id, zone=None):
        cmd = ["gcloud", "compute", "instances", "list", f"--project={self.project}", f"--filter=name~{job_id}", "--format=json"]
        if zone: cmd.insert(-1, f"--zones={zone}")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            try: return json.loads(res.stdout)
            except: pass
        return []

    def get_master_ip(self, job_id, zone):
        res = subprocess.run(["gcloud", "compute", "instances", "describe", f"{job_id}-master-{zone}", f"--zone={zone}", f"--project={self.project}", "--format=value(networkInterfaces[0].networkIP)"], capture_output=True, text=True)
        if res.returncode == 0:
            return res.stdout.strip()
        return None

    def is_success(self, job):
        artifact_path = job.get("success_artifact_gcs")
        if not artifact_path: return False
        res = subprocess.run(["gcloud", "storage", "ls", artifact_path], capture_output=True)
        return res.returncode == 0

    def cleanup_all(self, job_id):
        logger.info(f"[{job_id}] Cleaning up ALL stranded nodes...")
        instances = self.get_train_instances(job_id)
        for i in instances:
            zone = i["zone"].split("/")[-1]
            subprocess.run(["gcloud", "compute", "instances", "delete", i["name"], f"--zone={zone}", "--quiet", f"--project={self.project}"], capture_output=True)

    def cleanup_zone(self, job_id, zone):
        logger.info(f"[{job_id}] Cleaning up losing zone {zone}...")
        instances = self.get_train_instances(job_id, zone)
        for i in instances:
            subprocess.run(["gcloud", "compute", "instances", "delete", i["name"], f"--zone={zone}", "--quiet", f"--project={self.project}"], capture_output=True)

    def process_job(self, gcs_path, job):
        job_id = job["job_id"]
        state = job.get("state", "active")
        
        if state == "stopped":
            logger.info(f"[{job_id}] Job state is 'stopped'. Cleaning up.")
            self.cleanup_all(job_id)
            return

        if self.is_success(job):
            logger.info(f"[{job_id}] SUCCESS: Artifacts found. Job complete.")
            self.cleanup_all(job_id)
            return

        candidate_zones = job.get("candidate_zones", [job.get("gcp_zone", "us-east1-b")])
        locked_zone = job.get("locked_zone")
        max_nodes = job.get("max_nodes", 1)
        min_nodes = job.get("min_nodes", 1)

        # If we have a locked zone, just manage that zone
        if locked_zone:
            instances = self.get_train_instances(job_id, locked_zone)
            running = [i for i in instances if i.get("status") in ["RUNNING", "PROVISIONING", "STAGING"]]
            if len(running) == 0:
                logger.info(f"[{job_id}] Locked zone {locked_zone} lost all nodes. Unlocking and sweeping...")
                self.cleanup_all(job_id)
                job.pop("locked_zone", None)
                with open("/tmp/temp_job.json", "w") as f: json.dump(job, f)
                subprocess.run(["gcloud", "storage", "cp", "/tmp/temp_job.json", gcs_path], capture_output=True)
            else:
                # We have at least the master running. Do we need more workers?
                if len(running) < max_nodes:
                    needed = max_nodes - len(running)
                    logger.info(f"[{job_id}] Locked zone {locked_zone} has {len(running)}/{max_nodes}. Requesting {needed} more...")
                    master_ip = self.get_master_ip(job_id, locked_zone)
                    if master_ip:
                        from spot_orchestrator.provision import launch_workers
                        # Find highest rank currently running so we dont clash names
                        highest_rank = 0
                        for r in running:
                            if "worker-" in r["name"]:
                                try:
                                    hr = int(r["name"].split("worker-")[1].split("-")[0])
                                    if hr > highest_rank: highest_rank = hr
                                except: pass
                        launch_workers(job, locked_zone, master_ip, current_rank_offset=highest_rank+1, needed=needed)
                    else:
                        logger.info(f"[{job_id}] Master IP not ready yet. Waiting for next polling cycle.")
                return

        # SWEEP PHASE
        # Are there masters already sweeping?
        all_instances = self.get_train_instances(job_id)
        sweep_active = len(all_instances) > 0
        
        if not sweep_active:
            logger.info(f"[{job_id}] Initiating Parallel Zone Sweep across {candidate_zones}...")
            for z in candidate_zones:
                launch_master(job, z)
            return # Wait for next poll to check results
            
        # Check sweep results
        best_zone = None
        best_zone_running = 0
        
        for z in candidate_zones:
            z_instances = [i for i in all_instances if z in i["zone"] and i.get("status") in ["RUNNING", "PROVISIONING", "STAGING"]]
            if len(z_instances) > best_zone_running:
                best_zone_running = len(z_instances)
                best_zone = z
                
        if best_zone_running > 0:
            logger.info(f"[{job_id}] Sweep Winner: {best_zone} got the Master node. Locking zone.")
            for z in candidate_zones:
                if z != best_zone:
                    self.cleanup_zone(job_id, z)
            
            # Update JSON state to lock
            job["locked_zone"] = best_zone
            with open("/tmp/temp_job.json", "w") as f: json.dump(job, f)
            subprocess.run(["gcloud", "storage", "cp", "/tmp/temp_job.json", gcs_path], capture_output=True)
            
            # Now that we locked the zone and master is up, request the workers immediately
            needed = max_nodes - 1
            if needed > 0:
                import time
                time.sleep(5) # Give GCP API a moment to propagate IP
                master_ip = self.get_master_ip(job_id, best_zone)
                if master_ip:
                    from spot_orchestrator.provision import launch_workers
                    launch_workers(job, best_zone, master_ip, current_rank_offset=1, needed=needed)
        else:
            logger.info(f"[{job_id}] Sweep failed across all zones. Cloud is fully out of stock. Clearing sweep.")
            self.cleanup_all(job_id)

    def run(self):
        logger.info("Starting Centralized Control Plane Orchestrator (Multi-Zone Sweep Enabled)...")
        while True:
            jobs = self.get_active_jobs()
            if not jobs:
                logger.info("No active jobs found in queue. Sleeping...")
            for path, job in jobs:
                try:
                    self.process_job(path, job)
                except Exception as e:
                    logger.error(f"Error processing job {job.get('job_id', 'unknown')}: {e}")
            time.sleep(self.poll_interval)