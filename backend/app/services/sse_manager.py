"""SSE (Server-Sent Events) manager — pub/sub for run progress events."""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, Optional

from app.models.schemas import SseEventData


class SseManager:
    """In-process SSE broadcaster. Each run has its own subscriber set."""

    def __init__(self):
        self._queues: Dict[str, list[asyncio.Queue]] = defaultdict(list)
        self._seq: Dict[str, int] = defaultdict(int)

    def _next_seq(self, run_id: str) -> int:
        self._seq[run_id] += 1
        return self._seq[run_id]

    async def publish(
        self,
        run_id: str,
        event_type: str,
        stage_name: Optional[str] = None,
        status: Optional[str] = None,
        message: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        cost_usd: Optional[float] = None,
        seq: Optional[int] = None,          # caller may supply DB seq for correlation
    ) -> None:
        event = SseEventData(
            event_type=event_type,
            run_id=run_id,
            stage_name=stage_name,
            status=status,
            message=message,
            metrics=metrics,
            cost_usd=cost_usd,
            seq=seq if seq is not None else self._next_seq(run_id),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        payload = f"event: {event_type}\ndata: {event.model_dump_json()}\n\n"
        for q in list(self._queues[run_id]):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    async def subscribe(self, run_id: str) -> AsyncIterator[str]:
        """Yield SSE-formatted strings for a run. Sends keepalive pings."""
        q: asyncio.Queue[str | None] = asyncio.Queue(maxsize=100)
        self._queues[run_id].append(q)
        try:
            # Send initial connection event
            yield f"data: {json.dumps({'event_type': 'connected', 'run_id': run_id})}\n\n"
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=15.0)
                    if item is None:
                        # Sentinel — close stream
                        break
                    yield item
                except asyncio.TimeoutError:
                    # Keepalive ping
                    yield ": keepalive\n\n"
        finally:
            self._queues[run_id].remove(q)

    async def close_stream(self, run_id: str) -> None:
        """Send sentinel to all subscribers to close their streams."""
        for q in list(self._queues[run_id]):
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass


# Singleton
sse_manager = SseManager()
