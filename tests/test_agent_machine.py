"""The session paths the agent-machine archive saves match where Harbor's wrappers keep them."""

from harbor.agents.installed.codex import Codex
from harbor.models.trial.paths import EnvironmentPaths

from pretrainbench.gateway import agent_machine


def test_session_paths_match_harbor():
    paths = {"/" + p for p in agent_machine.SESSION_PATHS}
    assert str(Codex._REMOTE_CODEX_HOME / "sessions") in paths  # Codex's live sessions
    assert str(EnvironmentPaths.agent_dir) in paths  # Harbor's agent logs, incl. Claude Code's sessions
    assert "/root/.local/share/muse/sessions" in paths  # where Harbor's MuseCode copies muse's sessions from
