from unittest.mock import MagicMock, patch

from spot_orchestrator.daemon import SpotDaemon
from spot_orchestrator.provision import _build_create_cmd, generate_worker_script


def test_generate_worker_script_elastic_and_sharded_batch():
    elastic_job = {
        "job_id": "train1",
        "mode": "elastic",
        "repo_url": "https://github.com/example/repo.git",
        "setup_command": "pip install torch",
        "run_command": "torchrun -m train",
        "gcs_bucket": "gs://orch",
        "max_nodes": 4,
    }
    s_elastic = generate_worker_script(elastic_job, rank=0, master_ip="self_lookup")
    assert "MASTER_PORT=29500" in s_elastic
    assert "export WORKER_INDEX=0" in s_elastic
    assert "export NUM_WORKERS=4" in s_elastic
    assert "git clone https://github.com/example/repo.git ." in s_elastic

    batch_job = {
        "job_id": "ev500m",
        "mode": "sharded_batch",
        "repo_url": "",
        "setup_command": "echo ready",
        "run_command": "python3 -m eval --shard-index $SHARD_INDEX --num-shards $NUM_SHARDS",
        "gcs_bucket": "gs://orch",
        "num_shards": 4,
    }
    s_batch = generate_worker_script(batch_job, rank=2, master_ip=None)
    assert "MASTER_PORT=29500" not in s_batch
    assert "export SHARD_INDEX=2" in s_batch
    assert "export NUM_SHARDS=4" in s_batch
    assert "Skipping git clone" in s_batch
    assert "logs/ev500m/shard-2.log" in s_batch


def test_build_create_cmd_supports_custom_image_and_cpu():
    job = {
        "job_id": "evalcpu",
        "gcp_project": "utterx",
        "machine_type": "n2-standard-8",
        "accelerator_type": None,
        "disk_size_gb": 200,
        "image": "custom-img",
    }
    cmd = _build_create_cmd(job, "evalcpu-shard-0-us-east1-b", "us-east1-b", "/tmp/s.sh")
    assert "--image=custom-img" in cmd
    assert not any(c.startswith("--accelerator=") for c in cmd)

    ultra_job = {
        "job_id": "evq72b",
        "gcp_project": "utterx",
        "machine_type": "a2-ultragpu-4g",
        "accelerator_type": None,
        "disk_size_gb": 2048,
    }
    ucmd = _build_create_cmd(ultra_job, "evq72b-shard-0-us-central1-a", "us-central1-a", "/tmp/u.sh")
    assert "--maintenance-policy=TERMINATE" in ucmd
    assert not any(c.startswith("--accelerator=") for c in ucmd)


def test_sharded_batch_skips_completed_and_active_shards():
    daemon = SpotDaemon("biscuit-orchestrator", "utterx")
    job = {
        "job_id": "ev256m",
        "mode": "sharded_batch",
        "gcp_project": "utterx",
        "gcs_bucket": "gs://biscuit-orchestrator",
        "machine_type": "g2-standard-8",
        "accelerator_type": "nvidia-l4",
        "accelerator_count": 1,
        "num_shards": 4,
        "candidate_zones": ["us-east1-c", "us-west1-b"],
        "shard_artifact_template": "gs://runs/ev256m/shard_{shard_index}_of_{num_shards}.done",
        "success_artifact_gcs": "gs://runs/ev256m/DONE.json",
        "run_command": "echo hi",
        "state": "active",
    }

    # Shard 0 already done in GCS, shard 1 currently running; only shards 2 & 3 should launch
    def fake_gcs_exists(uri):
        return uri.endswith("shard_0_of_4.done")

    fake_instances = [
        {"name": "ev256m-shard-1-us-west1-b", "zone": "projects/utterx/zones/us-west1-b", "status": "RUNNING"},
    ]

    with (
        patch.object(daemon, "gcs_exists", side_effect=fake_gcs_exists),
        patch.object(daemon, "get_train_instances", return_value=fake_instances),
        patch("spot_orchestrator.daemon.launch_shard_worker") as mock_launch,
        patch("subprocess.run", return_value=MagicMock(returncode=0)),
    ):
        daemon.process_job("gs://biscuit-orchestrator/jobs/job_ev256m.json", job)
        # With 2 candidate zones and default sweep_zones=True, shards 2 & 3 each probe both zones in parallel
        launched_pairs = [(c.kwargs["shard_idx"], c.kwargs["target_zone"]) for c in mock_launch.call_args_list]
        assert {idx for idx, _ in launched_pairs} == {2, 3}
        assert len(launched_pairs) == 4

    # Verify duplicate zone winners for a shard keep RUNNING/earliest and async-delete the loser
    dup_instances = [
        {"name": "ev256m-shard-2-us-east1-c", "zone": "projects/utterx/zones/us-east1-c", "status": "RUNNING", "creationTimestamp": "2026-11-29T01:00:00Z"},
        {"name": "ev256m-shard-2-us-west1-b", "zone": "projects/utterx/zones/us-west1-b", "status": "STAGING", "creationTimestamp": "2026-11-29T01:00:05Z"},
    ]
    with (
        patch.object(daemon, "gcs_exists", return_value=False),
        patch.object(daemon, "get_train_instances", return_value=dup_instances),
        patch("spot_orchestrator.daemon.launch_shard_worker"),
        patch("subprocess.run", return_value=MagicMock(returncode=0)) as mock_run,
    ):
        daemon.process_job("gs://biscuit-orchestrator/jobs/job_ev256m.json", dict(job, num_shards=3))
        del_cmds = [c.args[0] for c in mock_run.call_args_list if "delete" in c.args[0]]
        assert len(del_cmds) == 1
        assert "ev256m-shard-2-us-west1-b" in del_cmds[0]
        assert "--async" in del_cmds[0]


def test_reserved_fallback_triggers_and_gcloud_flags():
    # 1. Disabled by default -> never activates even with high failures and wait time
    job_off = {"job_id": "t1", "_spot_failures": 99, "_spot_waiting_since": 0.0}
    assert SpotDaemon.should_activate_fallback(job_off, now=1e9) is False

    # 2. Trigger by retry count
    job_retry = {
        "job_id": "t2",
        "gcp_project": "utterx",
        "machine_type": "a2-highgpu-1g",
        "accelerator_type": "nvidia-tesla-a100",
        "accelerator_count": 1,
        "max_nodes": 4,
        "candidate_zones": ["us-central1-a", "us-east1-b"],
        "fallback": {
            "enabled": True,
            "provisioning_model": "STANDARD",
            "reservation_name": "a100-reserved-pool",
            "after_spot_failures": 3,
            "max_nodes": 1,
            "zones": ["us-central1-a"],
        },
        "_spot_failures": 2,
    }
    assert SpotDaemon.should_activate_fallback(job_retry, now=1000.0) is False
    job_retry["_spot_failures"] = 3
    assert SpotDaemon.should_activate_fallback(job_retry, now=1000.0) is True

    # 3. Trigger by wait duration (minutes)
    job_time = {
        "job_id": "t3",
        "fallback": {"enabled": True, "after_minutes_without_capacity": 15},
        "_spot_failures": 1,
        "_spot_waiting_since": 1000.0,
    }
    assert SpotDaemon.should_activate_fallback(job_time, now=1000.0 + 14 * 60) is False
    assert SpotDaemon.should_activate_fallback(job_time, now=1000.0 + 15 * 60) is True

    # 4. Effective provisioning job & gcloud flags for specific reservation
    job_retry["_fallback_active"] = True
    eff = SpotDaemon.effective_job_for_provisioning(job_retry)
    assert eff["provisioning_model"] == "STANDARD"
    assert eff["max_nodes"] == 1
    assert eff["candidate_zones"] == ["us-central1-a"]

    cmd = _build_create_cmd(eff, "t2-master-us-central1-a", "us-central1-a", "/tmp/t2.sh")
    assert "--provisioning-model=STANDARD" in cmd
    assert "--reservation-affinity=specific" in cmd
    assert "--reservation=a100-reserved-pool" in cmd
    assert "--maintenance-policy=TERMINATE" in cmd
    assert "--instance-termination-action=DELETE" not in cmd


def test_reconcile_once_async_cleanup_and_serverless_http():
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from spot_orchestrator.server import create_handler

    daemon = SpotDaemon("biscuit-orchestrator", "utterx")

    # Verify cleanup_all groups instances by zone and passes --async
    fake_insts = [
        {"name": "j1-master-us-east1-b", "zone": "projects/utterx/zones/us-east1-b"},
        {"name": "j1-worker-1-us-east1-b", "zone": "projects/utterx/zones/us-east1-b"},
        {"name": "j1-master-us-central1-a", "zone": "projects/utterx/zones/us-central1-a"},
    ]
    with (
        patch.object(daemon, "get_train_instances", return_value=fake_insts),
        patch("subprocess.run") as mock_run,
    ):
        daemon.cleanup_all("j1")
        assert mock_run.call_count == 2
        cmds = [c.args[0] for c in mock_run.call_args_list]
        assert all("--async" in c for c in cmds)
        east_cmd = [c for c in cmds if "--zone=us-east1-b" in c][0]
        assert "j1-master-us-east1-b" in east_cmd and "j1-worker-1-us-east1-b" in east_cmd

    # Verify reconcile_once isolates per-job errors and returns structured summary
    with (
        patch.object(daemon, "get_active_jobs", return_value=[("gs://b/a.json", {"job_id": "a"}), ("gs://b/b.json", {"job_id": "b"})]),
        patch.object(daemon, "process_job", side_effect=[None, RuntimeError("boom")]),
    ):
        summary = daemon.reconcile_once()
        assert summary["jobs_processed"] == 2
        assert summary["results"]["a"] == "ok"
        assert "error: boom" in summary["results"]["b"]

    # Verify Cloud Run HTTP handler (/healthz and POST /reconcile)
    server = ThreadingHTTPServer(("127.0.0.1", 0), create_handler(lambda: {"jobs_processed": 1, "results": {"x": "ok"}}))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz") as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["status"] == "ok"

        req = urllib.request.Request(f"http://127.0.0.1:{port}/reconcile", method="POST", data=b"")
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            body = json.loads(resp.read())
            assert body["status"] == "ok"
            assert body["jobs_processed"] == 1
    finally:
        server.shutdown()
        server.server_close()

