"""Exercise tunnel streaming and shutdown without a Docker daemon."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from strix.runtime.caido_tunnel import CaidoTunnel


if TYPE_CHECKING:
    from pathlib import Path


def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    executable = tmp_path / "docker"
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "data = sys.stdin.buffer.read()\n"
        "sys.stdout.buffer.write(data)\n"
        "sys.stdout.buffer.flush()\n"
    )
    executable.chmod(0o700)
    monkeypatch.setattr("strix.runtime.caido_tunnel.shutil.which", lambda _: str(executable))


def test_streams_data_and_closes_connections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_docker(tmp_path, monkeypatch)

    async def run() -> None:
        tunnel = CaidoTunnel("a" * 64, 48080)
        port = await tunnel.start()
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"fixture")
        await writer.drain()
        writer.write_eof()
        assert await asyncio.wait_for(reader.read(), 5) == b"fixture"
        writer.close()
        await writer.wait_closed()
        await tunnel.close()
        with pytest.raises(OSError):
            await asyncio.open_connection("127.0.0.1", port)

    asyncio.run(run())


def test_multiple_messages_share_one_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executable = tmp_path / "docker"
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "for line in sys.stdin.buffer:\n"
        " sys.stdout.buffer.write(line)\n"
        " sys.stdout.buffer.flush()\n"
    )
    executable.chmod(0o700)
    monkeypatch.setattr("strix.runtime.caido_tunnel.shutil.which", lambda _: str(executable))

    async def run() -> None:
        tunnel = CaidoTunnel("b" * 64, 48080)
        port = await tunnel.start()
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        for message in (b"first\n", b"second\n"):
            writer.write(message)
            await writer.drain()
            assert await asyncio.wait_for(reader.readline(), 5) == message
        writer.close()
        await writer.wait_closed()
        await tunnel.close()

    asyncio.run(run())


def test_rejects_invalid_container_and_missing_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="container ID"):
        CaidoTunnel("--invalid", 48080)
    monkeypatch.setattr("strix.runtime.caido_tunnel.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="Docker CLI"):
        CaidoTunnel("a" * 64, 48080)
