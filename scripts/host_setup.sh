#!/usr/bin/env bash
# Prepare this Linux machine to launch runs; safe to re-run. Run it from your clone of the
# repository, as the user who will launch runs (each person uses their own user and clone).
#
#   scripts/host_setup.sh
#
# Installs git, tmux and uv if missing, installs the launcher's dependencies, lets your runs
# outlive your SSH session, then lists what is still missing (logins, .env, held-out data).
set -euo pipefail
cd "$(dirname "$0")/.."
sudo=$([ "$(id -u)" = 0 ] || echo sudo)  # root needs no sudo
user=${USER:-$(id -un)}

missing=()
for c in git tmux curl; do command -v "$c" >/dev/null || missing+=("$c"); done
if ((${#missing[@]})); then
    command -v apt-get >/dev/null || { echo "install ${missing[*]} with your package manager, then re-run"; exit 1; }
    $sudo apt-get update -qq && $sudo apt-get install -y -qq "${missing[@]}"
fi

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Runs live in tmux sessions. Without "linger", systemd stops the user's manager once no login
# session is open, and with it everything tmux started: a run was stopped that way on 24 Nov 2026
# (tmux 3.4 puts each pane in a unit of the user's manager). Linger keeps the manager running.
if [ "$(loginctl show-user "$user" -p Linger --value 2>/dev/null)" != "yes" ]; then
    $sudo loginctl enable-linger "$user"
fi

uv sync --inexact
uv run python -m pretrainbench.hostcheck
