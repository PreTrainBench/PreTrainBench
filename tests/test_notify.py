"""Slack message for a finished or crashed run."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from pretrainbench import notify

LOG = "harbor output\n...\n\n=== run r1 (harbor exit 0) ===\noutcome: valid: test BPB 1.2345\nGPU-hours used 1.200 of 4.000; 3 jobs\nresults in runs/r1\n"


def test_message_uses_the_end_of_run_summary():
    text = notify.message("r1", 0, LOG, "box")
    assert text.startswith("Run `r1` on box: valid: test BPB 1.2345")
    assert "GPU-hours used 1.200" in text and "harbor output" not in text


def test_stopped_by_hand():
    assert notify.message("r3", 130, "run stopped by hand\n", "box").startswith("Run `r3` on box: stopped by hand")


def test_message_for_a_crash_shows_only_the_last_line():
    log = "$ harbor run --ae SECRET=x ...\n" + "\n".join(f"line {i}" for i in range(100)) + "\nSystemExit: boom\n\n"
    text = notify.message("r2", 1, log, "box")
    assert "the launcher stopped with an error (exit 1)" in text
    assert "SystemExit: boom" in text and "line 99" not in text and "SECRET" not in text


def test_posts_to_the_webhook(tmp_path, monkeypatch):
    got = []

    class Hook(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Hook)
    threading.Thread(target=server.handle_request, daemon=True).start()
    log = tmp_path / "r1.log"
    log.write_text(LOG)
    monkeypatch.setattr(notify, "ROOT", tmp_path)  # no .env there
    monkeypatch.setenv("SLACK_WEBHOOK_URL", f"http://127.0.0.1:{server.server_port}/hook")
    assert notify.main(["r1", "0", str(log)]) == 0
    assert "GPU-hours used 1.200" in got[0]["text"]


def test_without_a_webhook_nothing_is_sent(monkeypatch, tmp_path):
    monkeypatch.setattr(notify, "ROOT", tmp_path)  # no .env there
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)
    assert notify.main(["r1", "0", str(tmp_path / "missing.log")]) == 0
