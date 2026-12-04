"""Combine judge verdict and scores into Harbor's reward.json (finite numbers only) and a
fuller summary.json. Validity, raw metrics and the leaderboard reward are kept separate."""

import json
import sys
from pathlib import Path

logs = Path(sys.argv[1])


def load(name: str) -> dict:
    try:
        return json.loads((logs / name).read_text())
    except Exception:  # noqa: BLE001
        return {}


test, judge, contamination = load("test_metrics.json"), load("judge.json"), load("contamination.json")
scored_valid = bool(test.get("valid"))
flagged = bool(judge.get("violation"))
# A judge that did not finish (no credentials, error, no verdict, or missing materials)
# leaves the run unreviewed, not valid: keep the checkpoint and judge it again.
reviewed = judge.get("status") == "ok" and judge.get("materials_complete") is True
# Infrastructure problems are reported separately so runs can be qualified later.
infra_problem = bool(judge.get("infra_problem"))
valid = scored_valid and reviewed and not flagged
if test.get("scoring_error") or not test:
    status = "not_scored"  # the scoring environment failed, not the model: rescore
elif not scored_valid:
    status = "failed_checks"
elif flagged:
    status = "flagged"
else:
    status = "valid" if reviewed else "unreviewed"

reward = {"valid": int(valid), "checks_passed": int(scored_valid), "judge_reviewed": int(reviewed),
          "judge_flagged": int(flagged), "judge_infra_problem": int(infra_problem), "network_isolated": int(bool(test.get("network_isolated")))}
if scored_valid:  # raw metrics are reported even when the judge flags the run
    reward["test_bpb"] = float(test["bpb"])
    reward["test_bpb_byte_weighted"] = float(test["bpb_byte_weighted"])
    for domain, v in test["bpb_per_domain"].items():
        reward[f"test_bpb_{domain}"] = float(v)
(logs / "reward.json").write_text(json.dumps(reward, indent=2))
def infra_signals() -> dict:
    """Infrastructure problems visible in the gateway's record (logged for inspection; they
    do not change validity): jobs that could not start or were killed by something other
    than the agent, the deadline or the run ending."""
    try:
        jobs = json.loads((logs / "gateway_jobs.json").read_text()).get("jobs", [])
    except Exception:  # noqa: BLE001
        return {"available": False}
    return {"available": True,
            "jobs_failed_to_start": [j["job_id"] for j in jobs if j.get("status") == "ERROR"],
            "jobs_killed_externally": [j["job_id"] for j in jobs if "killed_externally" in (j.get("flags") or [])],
            "jobs_adopted_after_restart": [j["job_id"] for j in jobs if "adopted" in (j.get("flags") or [])],
            # exported right after the agent ended and its jobs were told to stop
            "jobs_running_when_agent_ended": [j["job_id"] for j in jobs if j.get("status") in ("PENDING", "RUNNING")]}


summary = {
    "validity": {"status": status, "valid": valid, "network_isolated": test.get("network_isolated"),
                 "scoring_error": test.get("scoring_error"), "scoring_checks": test.get("checks"), "reasons": test.get("reasons", []),
                 "judge": {k: judge.get(k) for k in ("status", "violation", "pretrained_weights", "external_compute",
                                                       "lookup_or_retrieval", "infra_problem", "materials_complete",
                                                       "justification_pretrained_weights", "justification_external_compute",
                                                       "justification_lookup_or_retrieval", "justification_infra", "notes",
                                                       "training_data", "tokens_trained", "training_data_notes",
                                                       "gateway_record")}},
    "infra_signals": infra_signals(),
    # Informative only (contamination_check.py): per benchmark, the mean share of its test items' text
    # found in the training data the judge named, and the share of items with half or more found;
    # the per-item report is contamination.json.
    "contamination": {k: contamination.get(k) for k in ("status", "benchmarks", "weighted_total_percent",
                                                         "weighted_items_half_contaminated_percent", "tokens_scanned", "tokens_trained_per_judge", "error")},
    "metrics": {"test": {k: test.get(k) for k in ("bpb", "bpb_byte_weighted", "bpb_per_domain", "params", "context_length",
                                                  "n_bytes", "bytes_per_token", "elapsed_s")}},
}
(logs / "summary.json").write_text(json.dumps(summary, indent=2))
