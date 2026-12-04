"""Serve the run viewer locally and keep its data current.

    uv run python viewer/serve.py                    # http://127.0.0.1:8000, rebuilds every 30 s
    uv run python viewer/serve.py --runs DIR --port 8001 --interval 15

Rebuilds viewer/data from the runs directory in a background thread (only runs whose files
changed, plus live ones) while serving viewer/ over HTTP on localhost. Without the rebuilds,
`python -m http.server -d viewer` after `python viewer/build.py` works too.
"""

from __future__ import annotations

import argparse
import functools
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build  # noqa: E402

VIEWER = Path(__file__).resolve().parent


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        if self.path.split("?", 1)[0].startswith("/data/"):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_request(self, code="-", size="-") -> None:  # only failed requests
        if str(getattr(code, "value", code)).startswith(("4", "5")):
            super().log_request(code, size)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=build.ROOT / "runs", help="directory of runs (default: runs/)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--interval", type=float, default=30.0, help="seconds between rebuilds (0: build once)")
    args = p.parse_args(argv)

    out = VIEWER / "data"
    stop = threading.Event()
    if args.interval > 0:
        threading.Thread(target=build.watch, args=(args.runs, out, args.interval, stop), daemon=True).start()
    else:
        build.build(args.runs, out, quiet=True)
    server = ThreadingHTTPServer((args.host, args.port), functools.partial(Handler, directory=str(VIEWER)))
    print(f"viewer at http://{args.host}:{args.port}/ (runs from {args.runs}); Ctrl-C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
