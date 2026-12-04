#!/usr/bin/env bash
# Start a run in the background in its own tmux session; when it ends, post its outcome to
# Slack (if SLACK_WEBHOOK_URL is set in .env), then score its final model on the few-shot benchmarks
# (pretrainbench.benchmarks; the launcher's --benchmarks off turns that off).
#
#   scripts/run.sh <name> <launch options...> [-- <harbor options>]
#   tmux attach -t <name>        watch it (leave with Ctrl-b d);  tmux ls: runs in progress
#   stop it early: attach and press Ctrl-C (closing the session leaves the run going)
#
# The name is ours: it labels the tmux session and the log, and is the run's --experiment in its
# manifest. The run id, which names its Modal apps and is visible to the agent, is generated
# (date, time and random hex). The launcher's output, then the benchmarks', goes to runs/<name>.log,
# whose first line gives the run id, and the results to runs/<run id>/ (the benchmarks' to its
# benchmarks/ folder). The log ends with "benchmarks exit" once both are done.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -lt 2 ]; then sed -n '2,14p' "$0"; exit 2; fi
name=$1; shift
log="runs/$name.log"
[[ $name =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] || { echo "name: use letters, digits, '.', '_' and '-'"; exit 2; }
for a in "$@"; do [ "$a" = "--" ] && break; [[ $a == --run-id* || $a == --experiment* ]] && { echo "the name is the first argument; drop $a"; exit 2; }; done
if [ -e "$log" ] || tmux has-session -t "=$name" 2>/dev/null; then
    echo "$name already exists ($log or tmux session $name); choose another name"; exit 1
fi
id="$(date +%m%d-%H%M%S)-$(od -An -N2 -tx1 /dev/urandom | tr -d ' \n')"
command -v uv >/dev/null || { echo "uv not found: run scripts/host_setup.sh"; exit 1; }
uv sync --frozen --inexact --quiet  # add what is missing, never remove (e.g. the eval group)
mkdir -p runs
# The session runs the project's Python directly (no wrapper process between the signals and the
# launcher), with the environment's tools on PATH and unbuffered output, so the log is live.
venv="$PWD/.venv/bin"
launch=$(printf '%q ' env "PATH=$venv:$PATH" PYTHONUNBUFFERED=1 "$venv/python" -m pretrainbench.launch --run-id "$id" --experiment "$name" "$@")
notify=$(printf '%q ' "$venv/python" -m pretrainbench.notify "$id")
# The benchmarks start only once the launcher has exited: the run's GPUs are released by then, its
# outcome is posted without waiting for them, and nothing they do can change the launcher's exit code.
bench=$(printf '%q ' env PYTHONUNBUFFERED=1 "$venv/python" -m pretrainbench.benchmarks "$id")
qlog=$(printf %q "$log")
# Ctrl-C stops the launcher, which then cleans up; closing the session does not stop the run.
# The log writer and this shell ignore both, so the log is complete and the outcome is posted.
# A Ctrl-C during the benchmarks stops them and terminates their sandboxes.
echo "run id $id" > "$log"
tmux new-session -d -s "$name" bash -c "trap true INT HUP; $launch 2>&1 | (trap '' INT HUP; exec tee -a $qlog); rc=\${PIPESTATUS[0]}; $notify \$rc $qlog >> $qlog 2>&1; echo \"launcher exit \$rc\" >> $qlog; $bench 2>&1 | (trap '' INT HUP; exec tee -a $qlog); echo \"benchmarks exit \${PIPESTATUS[0]}\" >> $qlog"
echo "started $name as run $id: tmux attach -t $name  (log: $log)"
