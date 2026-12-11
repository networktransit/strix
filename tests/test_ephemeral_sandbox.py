"""Privacy-mode sandbox configuration is fail-closed and opt-in."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from agents.sandbox.sandboxes.docker import DockerSandboxSession
from agents.sandbox.types import ExposedPortEndpoint

from strix.runtime import session_manager
from strix.runtime.docker_client import (
    StrixDockerSandboxSession,
    _apply_ephemeral_sandbox,
    _validate_ephemeral_image,
)


def test_default_container_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STRIX_EPHEMERAL_SANDBOX", raising=False)
    options: dict[str, Any] = {"command": ["tail"]}
    _apply_ephemeral_sandbox(options)
    assert options == {"command": ["tail"]}


def test_private_runtime_uses_read_only_and_temporary_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STRIX_EPHEMERAL_SANDBOX", "1")
    options: dict[str, Any] = {
        "cap_add": ["NET_ADMIN", "NET_RAW"],
        "ports": {"48080/tcp": ("127.0.0.1", None), "8080/tcp": ("127.0.0.1", None)},
    }
    _apply_ephemeral_sandbox(options)
    assert options["read_only"] is True
    assert "48080/tcp" not in options["ports"]
    assert "8080/tcp" in options["ports"]
    assert options["entrypoint"] == ["/bin/bash", "-c"]
    assert options["log_config"]["Type"] == "none"
    # The SDK executes its workspace helper from /tmp.
    assert "exec" in options["tmpfs"]["/tmp"].split(",")  # noqa: S108
    for path in (
        "/workspace",
        "/tmp",  # noqa: S108 - checking an isolated tmpfs mount
        "/home/pentester/.local/share/caido",
        "/home/pentester/.pki",
        "/home/pentester/.agent-browser",
    ):
        assert "size=" in options["tmpfs"][path]


@pytest.mark.parametrize(
    "unsafe", [{"mounts": [object()]}, {"devices": ["/dev/fuse"]}, {"cap_add": ["SYS_ADMIN"]}]
)
def test_private_runtime_rejects_persistent_or_privileged_access(
    monkeypatch: pytest.MonkeyPatch, unsafe: dict[str, Any]
) -> None:
    monkeypatch.setenv("STRIX_EPHEMERAL_SANDBOX", "1")
    with pytest.raises(ValueError, match="Ephemeral sandbox"):
        _apply_ephemeral_sandbox(unsafe)


def test_private_runtime_rejects_image_declared_volumes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRIX_EPHEMERAL_SANDBOX", "1")
    _validate_ephemeral_image({"Config": {"Volumes": None}})
    with pytest.raises(ValueError, match="image volumes"):
        _validate_ephemeral_image({"Config": {"Volumes": {"/data": {}}}})
    with pytest.raises(TypeError, match="cannot inspect"):
        _validate_ephemeral_image({})


@pytest.mark.asyncio
async def test_other_ports_use_standard_docker_resolution() -> None:
    session = StrixDockerSandboxSession.__new__(StrixDockerSandboxSession)
    session.ephemeral_sandbox = True
    session.sandbox_network = ""
    endpoint = ExposedPortEndpoint(host="127.0.0.1", port=12345)
    with patch.object(
        DockerSandboxSession, "_resolve_exposed_port", AsyncMock(return_value=endpoint)
    ):
        assert await session._resolve_exposed_port(8080) == endpoint


def test_ephemeral_mode_rejects_other_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRIX_EPHEMERAL_SANDBOX", "1")
    monkeypatch.setattr(
        session_manager,
        "load_settings",
        lambda: SimpleNamespace(runtime=SimpleNamespace(backend="other")),
    )
    with pytest.raises(ValueError, match="requires the Docker backend"):
        session_manager._selected_backend()
