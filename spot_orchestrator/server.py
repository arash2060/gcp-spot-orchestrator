"""Zero-dependency Cloud Run HTTP entrypoint for stateless SpotDaemon reconciliation.

Designed to be invoked by Cloud Scheduler (every 1-2 minutes) and/or Eventarc
(`compute.instances.preempted`) on a Cloud Run service with `--max-instances=1 --concurrency=1`.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict

from spot_orchestrator.daemon import SpotDaemon

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("spot_orchestrator.server")


def create_handler(reconcile_fn: Callable[[], Dict[str, Any]]):
    lock = threading.Lock()

    class ReconcileHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("", "/healthz"):
                self._send_json(200, {"status": "ok"})
                return
            if self.path.rstrip("/") == "/reconcile":
                self._handle_reconcile()
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") in ("", "/reconcile"):
                self._handle_reconcile()
                return
            self._send_json(404, {"error": "not found"})

        def _handle_reconcile(self) -> None:
            if not lock.acquire(blocking=False):
                self._send_json(409, {"status": "busy", "message": "Reconciliation already in progress"})
                return
            try:
                summary = reconcile_fn()
                self._send_json(200, {"status": "ok", **summary})
            except Exception as exc:
                logger.exception("Reconciliation tick failed")
                self._send_json(500, {"status": "error", "message": str(exc)})
            finally:
                lock.release()

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.info("%s - %s", self.address_string(), fmt % args)

    return ReconcileHandler


def run_server(bucket: str, project: str, host: str = "0.0.0.0", port: int = 8080) -> None:
    daemon = SpotDaemon(bucket_name=bucket.replace("gs://", "").strip("/"), project=project)
    server = ThreadingHTTPServer((host, port), create_handler(daemon.reconcile_once))
    logger.info("Spot Orchestrator serverless endpoint listening on %s:%d (bucket=%s, project=%s)", host, port, daemon.bucket, project)
    server.serve_forever()


def main() -> None:
    bucket = os.environ["ORCHESTRATOR_BUCKET"]
    project = os.environ["GCP_PROJECT"]
    port = int(os.environ.get("PORT", "8080"))
    run_server(bucket=bucket, project=project, port=port)


if __name__ == "__main__":
    main()
