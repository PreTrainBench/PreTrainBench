"""Persistence for run records and the per-run event log.

The gateway runs as a single container and serialises writes per run with a lock, so the
store only needs simple get/put. State lives in a Modal Dict so a restarted container
picks up where the last one stopped.
"""

from __future__ import annotations

from typing import Protocol

from pretrainbench.gateway.models import RunRecord


class Store(Protocol):
    async def get_run(self, run_id: str) -> RunRecord | None: ...
    async def put_run(self, run: RunRecord) -> None: ...
    async def run_for_token(self, token_sha256: str) -> str | None: ...
    async def open_run_ids(self) -> list[str]: ...
    async def append_event(self, run_id: str, seq: int, event: dict) -> None: ...
    async def events(self, run_id: str) -> list[dict]: ...
    async def put_metrics(self, run_id: str, key: str, sample: dict) -> None: ...
    async def metrics(self, run_id: str) -> list[dict]: ...
    async def metrics_count(self, run_id: str) -> int: ...


class MemoryStore:
    def __init__(self) -> None:
        self.runs: dict[str, dict] = {}
        self.tokens: dict[str, str] = {}
        self._events: dict[str, dict[int, dict]] = {}
        self._metrics: dict[str, dict[str, dict]] = {}

    async def get_run(self, run_id: str) -> RunRecord | None:
        raw = self.runs.get(run_id)
        return RunRecord.model_validate(raw) if raw else None

    async def put_run(self, run: RunRecord) -> None:
        self.runs[run.run_id] = run.model_dump(mode="json")
        self.tokens[run.token_sha256] = run.run_id

    async def run_for_token(self, token_sha256: str) -> str | None:
        return self.tokens.get(token_sha256)

    async def open_run_ids(self) -> list[str]:
        return [rid for rid, r in self.runs.items() if r.get("closed_at") is None]

    async def append_event(self, run_id: str, seq: int, event: dict) -> None:
        self._events.setdefault(run_id, {})[seq] = event

    async def events(self, run_id: str) -> list[dict]:
        return [e for _, e in sorted(self._events.get(run_id, {}).items())]

    async def put_metrics(self, run_id: str, key: str, sample: dict) -> None:
        self._metrics.setdefault(run_id, {})[key] = sample

    async def metrics(self, run_id: str) -> list[dict]:
        return list(self._metrics.get(run_id, {}).values())

    async def metrics_count(self, run_id: str) -> int:
        return len(self._metrics.get(run_id, {}))


def run_dict_names(state_dict: str) -> tuple[str, str]:
    """The run's event log and GPU-metrics stores. Each gateway serves one run and its state
    store's name already contains the run id (gpu-cluster-<id>-state), so it is not repeated:
    Modal names must stay under 64 characters (tests/test_gateway.py checks the longest id)."""
    base = state_dict.removesuffix("-state")
    return f"{base}-events", f"{base}-gpu"


class ModalDictStore:
    """Keys: run:<id> -> record, token:<sha256> -> run id, open -> [run ids].
    Events and GPU metrics go to Dicts per run so the main Dict stays small."""

    def __init__(self, dict_name: str) -> None:
        import modal

        self._modal = modal
        self._dict_name = dict_name
        self._d = modal.Dict.from_name(dict_name, create_if_missing=True)
        self._event_dicts: dict = {}
        self._metric_dicts: dict = {}
        self._index_lock = None  # created lazily inside the event loop

    async def get_run(self, run_id: str) -> RunRecord | None:
        raw = await self._d.get.aio(f"run:{run_id}")
        return RunRecord.model_validate(raw) if raw else None

    async def put_run(self, run: RunRecord) -> None:
        await self._d.put.aio(f"run:{run.run_id}", run.model_dump(mode="json"))
        await self._d.put.aio(f"token:{run.token_sha256}", run.run_id)
        import asyncio

        if self._index_lock is None:
            self._index_lock = asyncio.Lock()
        async with self._index_lock:  # the open/closed index is shared across runs
            await self._update_index(run)

    async def _update_index(self, run: RunRecord) -> None:
        open_ids = set(await self._d.get.aio("open", default=[]))
        changed = False
        if run.closed and run.run_id in open_ids:
            open_ids.discard(run.run_id)
            changed = True
        elif not run.closed and run.run_id not in open_ids:
            open_ids.add(run.run_id)
            changed = True
        if changed:
            await self._d.put.aio("open", sorted(open_ids))
            if run.closed:  # the sweep keeps seeing closed runs, to retire their machines and gateway
                recent = set(await self._d.get.aio("recently_closed", default=[]))
                await self._d.put.aio("recently_closed", sorted(recent | {run.run_id}))

    async def run_for_token(self, token_sha256: str) -> str | None:
        return await self._d.get.aio(f"token:{token_sha256}", default=None)

    async def open_run_ids(self) -> list[str]:
        return list(await self._d.get.aio("open", default=[]))

    def _events_dict(self, run_id: str):
        if run_id not in self._event_dicts:
            self._event_dicts[run_id] = self._modal.Dict.from_name(run_dict_names(self._dict_name)[0], create_if_missing=True)
        return self._event_dicts[run_id]

    async def append_event(self, run_id: str, seq: int, event: dict) -> None:
        await self._events_dict(run_id).put.aio(f"{seq:09d}", event)

    async def events(self, run_id: str) -> list[dict]:
        d = self._events_dict(run_id)
        items = [(k, v) async for k, v in d.items.aio()]
        return [v for _, v in sorted(items)]

    def _metrics_dict(self, run_id: str):
        if run_id not in self._metric_dicts:
            self._metric_dicts[run_id] = self._modal.Dict.from_name(run_dict_names(self._dict_name)[1], create_if_missing=True)
        return self._metric_dicts[run_id]

    async def put_metrics(self, run_id: str, key: str, sample: dict) -> None:
        await self._metrics_dict(run_id).put.aio(key, sample)

    async def metrics(self, run_id: str) -> list[dict]:
        return [v async for _, v in self._metrics_dict(run_id).items.aio()]

    async def metrics_count(self, run_id: str) -> int:
        return await self._metrics_dict(run_id).len.aio()
