"""Loopback-only access to a container's loopback-only Caido listener."""

from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
from typing import Any


class CaidoTunnel:
    def __init__(self, container_id: str, port: int) -> None:
        if not re.fullmatch(r"[0-9a-f]{12,64}", container_id):
            raise ValueError("Invalid Docker container ID")
        if not 1 <= port <= 65535:
            raise ValueError("Invalid tunnel port")
        executable = shutil.which("docker")
        if not executable:
            raise RuntimeError("Docker CLI is required for the private Caido tunnel")
        self._executable = executable
        self._container_id = container_id
        self._port = port
        self._server: asyncio.Server | None = None
        self._tasks: set[asyncio.Task[Any]] = set()

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0)
        sockets = self._server.sockets
        if not sockets:
            raise RuntimeError("Could not bind private Caido tunnel")
        return int(sockets[0].getsockname()[1])

    def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._handle(reader, writer))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        process: asyncio.subprocess.Process | None = None
        try:
            process = await asyncio.create_subprocess_exec(
                self._executable,
                "exec",
                "-i",
                self._container_id,
                "nc",
                "127.0.0.1",
                str(self._port),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            if process.stdin is None or process.stdout is None:
                return

            async def pump(source: asyncio.StreamReader, destination: asyncio.StreamWriter) -> None:
                while data := await source.read(65536):
                    destination.write(data)
                    await destination.drain()
                if destination.can_write_eof():
                    destination.write_eof()

            upstream = asyncio.create_task(pump(reader, process.stdin))
            downstream = asyncio.create_task(pump(process.stdout, writer))
            try:
                done, _ = await asyncio.wait(
                    (upstream, downstream), return_when=asyncio.FIRST_COMPLETED
                )
                if downstream in done:
                    upstream.cancel()
                await asyncio.gather(upstream, downstream, return_exceptions=True)
            finally:
                upstream.cancel()
                downstream.cancel()
                await asyncio.gather(upstream, downstream, return_exceptions=True)
        except (OSError, ConnectionError, asyncio.CancelledError):
            pass
        finally:
            if process is not None:
                if process.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        process.kill()
                await process.wait()
            writer.close()
            with contextlib.suppress(OSError, ConnectionError):
                await writer.wait_closed()

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
