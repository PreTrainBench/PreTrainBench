"""Harbor job plugin that ties the gateway allocation to the agent's lifetime.

  agent starts -> the allocation's wall-clock starts (so setup time is not charged)
  agent ends   -> every process left on the agent's machine is stopped (before Harbor collects
                  its logs) and all its GPU jobs are stopped and new ones refused, before
                  scoring; then the gateway's record of the run is saved into the task's tests/
                  folder, which Harbor copies into the verifier (built after this hook) for the judge

Registered by the launcher: --plugin pretrainbench.harbor_plugin:RunClock --pk run_id=<id> --pk tests_dir=<dir>
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import urllib.request
from pathlib import Path

from harbor.models.job.plugin import BaseJobPlugin

from pretrainbench import capture

log = logging.getLogger("pretrainbench.plugin")


def _admin(path: str, method: str = "POST") -> dict:
    req = urllib.request.Request(os.environ["GATEWAY_URL"].rstrip("/") + path, method=method,
                                 data=b"{}" if method == "POST" else None)
    req.add_header("X-Admin-Token", os.environ["GATEWAY_ADMIN_TOKEN"])
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


class RunClock(BaseJobPlugin):
    def __init__(self, run_id: str, tests_dir: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.run_id = run_id
        self.tests_dir = Path(tests_dir)

    async def on_job_start(self, job) -> None:
        job.on_agent_started(self._started)
        job.on_agent_ended(self._ended)

    async def on_job_end(self, job_result) -> None:
        pass

    async def _call(self, path: str, method: str = "POST") -> dict | None:
        for attempt in range(5):
            try:
                result = await asyncio.to_thread(_admin, f"/admin/runs/{self.run_id}{path}", method)
                log.info("allocation %s %s %s ok", self.run_id, method, path)
                return result
            except Exception as e:  # noqa: BLE001
                log.warning("allocation %s %s %s failed (attempt %d): %s", self.run_id, method, path, attempt + 1, e)
                await asyncio.sleep(2 * (attempt + 1))
        return None

    async def _export_record(self) -> None:
        """The gateway's record of the run, for the judge: every job request, start, end,
        rejection and cancellation, and a per-job summary. The agent cannot change it."""
        report = await self._call("", "GET")
        events = await self._call("/events", "GET")
        if report is None or events is None:
            log.error("allocation %s: could not export the gateway record; the judge will report it missing", self.run_id)
            return
        # A continued run (launch.py --continue-from): the stopped run's record comes first.
        earlier_events = self.tests_dir / "earlier_gateway_events.jsonl"
        earlier_jobs = self.tests_dir / "earlier_gateway_jobs.json"
        with open(self.tests_dir / "gateway_events.jsonl", "w") as f:
            if earlier_events.exists():
                f.write(earlier_events.read_text())
            for e in events["events"]:
                f.write(json.dumps(e) + "\n")
        record = {"usage": report["usage"], "jobs": report["jobs"]}
        if earlier_jobs.exists():
            before = json.loads(earlier_jobs.read_text())
            record = {"usage": report["usage"], "usage_before_the_stop": before["usage"],
                      "jobs": before["jobs"] + report["jobs"]}
        (self.tests_dir / "gateway_jobs.json").write_text(json.dumps(record, indent=2))

    async def _started(self, event) -> None:
        capture.agent_started()
        await self._call("/start")

    async def _ended(self, event) -> None:
        await asyncio.gather(capture.stop_agent_processes(), self._call("/finish"))
        await self._export_record()
