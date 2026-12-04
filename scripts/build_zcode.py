"""Build ZCode's command-line program for the agent's machine (pretrainbench.zcode explains why).

  uv run python scripts/build_zcode.py

Z.ai publishes ZCode's source but no command-line download, so this builds the release tag below
on a Modal CPU machine (about 10 minutes the first time) into one Linux x64 file with Node inside,
and saves it gzipped in ~/.cache/pretrainbench/zcode/ with a note of the tag, commit, CLI version
and SHA-256. The CLI version it prints must match launch.HARNESS_VERSIONS["zcode"].
"""
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pretrainbench.zcode import build_file  # noqa: E402

TAG = "v4.0.0"  # the ZCode release; its CLI calls itself 0.18.0
SRC = "/src"
BINARY = f"{SRC}/apps/zcode-cli/packages/cli/dist/zcode-linux-x64"

for line in (Path(__file__).resolve().parents[1] / ".env").read_text().splitlines():  # MODAL_ENVIRONMENT
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

image = (
    modal.Image.from_registry("node:24.14.0-bookworm", add_python="3.12")  # Node and pnpm as ZCode's mise.toml pins them
    .apt_install("git", "ca-certificates", "build-essential")
    .run_commands("npm install -g pnpm@10.33.2",
                  f"git clone --depth 1 --branch {TAG} https://github.com/zai-org/ZCode.git {SRC}")
    .run_commands(f"cd {SRC} && pnpm install --frozen-lockfile")
    .run_commands(f"cd {SRC} && pnpm --filter '@zcode/cli...' build")
    .run_commands(f"cd {SRC} && pnpm build:sea:prepare && pnpm --filter @zcode/cli sea --target linux-x64",
                  f"gzip -c {BINARY} > /zcode.gz")
)


def sh(sandbox, command: str) -> str:
    p = sandbox.exec("bash", "-c", command)
    out = p.stdout.read()
    if p.wait():
        raise SystemExit(f"{command}: {p.stderr.read()}")
    return out.strip()


if __name__ == "__main__":
    app = modal.App.lookup("zcode-build", create_if_missing=True)
    with modal.enable_output():
        sandbox = modal.Sandbox.create(image=image, app=app, cpu=2, memory=4096, timeout=1800)
    try:
        version = sh(sandbox, f"{BINARY} --version")
        note = {"zcode_release": TAG, "source_commit": sh(sandbox, f"git -C {SRC} rev-parse HEAD"), "cli_version": version,
                "sha256": sh(sandbox, f"sha256sum {BINARY}").split()[0], "node": sh(sandbox, "node --version")}
        out = build_file(version)
        out.parent.mkdir(parents=True, exist_ok=True)
        sandbox.filesystem.copy_to_local("/zcode.gz", out)
    finally:
        sandbox.terminate()
    with gzip.open(out) as f:
        digest = hashlib.sha256()
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != note["sha256"]:
        raise SystemExit(f"{out}: the download does not match the build ({digest.hexdigest()} != {note['sha256']})")
    out.with_suffix(".json").write_text(json.dumps(note, indent=2) + "\n")
    print(f"ZCode {TAG} (CLI {version}) saved to {out}, {out.stat().st_size >> 20} MB\n{json.dumps(note, indent=2)}")
