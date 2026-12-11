"""StrixDockerSandboxClient — preserves the image's ENTRYPOINT and adds
NET_ADMIN/NET_RAW capabilities + host-gateway.

The SDK's ``DockerSandboxClient._create_container`` does not expose a hook for
extending ``create_kwargs`` before ``containers.create`` is called. We subclass
and reimplement the method body verbatim from the SDK source, with three
deltas:

1. Drop the SDK's ``entrypoint=["tail"]`` override; supply ``["tail", "-f",
   "/dev/null"]`` as ``command`` instead. This lets our image's
   ``docker-entrypoint.sh`` actually run — without it, ``caido-cli`` never
   starts inside the container and ``bootstrap_caido`` retries against a
   dead port.
2. Append NET_ADMIN/NET_RAW to ``cap_add`` (required by ``nmap -sS`` and
   other raw-socket tools).
3. Add ``host.docker.internal`` → host-gateway to ``extra_hosts`` so the
   agent can reach host-served apps.

Pinned to ``openai-agents==0.14.6``. Bumping the SDK requires
re-merging the parent body. Track upstream for an injection hook.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import uuid
from typing import Any, cast

from agents.sandbox.errors import ExposedPortUnavailableError
from agents.sandbox.manifest import Manifest
from agents.sandbox.sandboxes.docker import (
    DockerSandboxClient,
    DockerSandboxSession,
    _build_docker_volume_mounts,  # pyright: ignore[reportPrivateUsage]
    _docker_port_key,  # pyright: ignore[reportPrivateUsage]
    _manifest_requires_fuse,  # pyright: ignore[reportPrivateUsage]
    _manifest_requires_sys_admin,  # pyright: ignore[reportPrivateUsage]
)
from agents.sandbox.session.sandbox_session import SandboxSession
from agents.sandbox.types import ExposedPortEndpoint
from docker import errors as docker_errors  # type: ignore[import-untyped, unused-ignore]
from docker.models.containers import Container  # type: ignore[import-untyped, unused-ignore]
from docker.types import LogConfig  # type: ignore[import-untyped, unused-ignore]
from docker.types import Mount as DockerSDKMount  # type: ignore[import-untyped, unused-ignore]
from docker.utils import parse_repository_tag  # type: ignore[import-untyped, unused-ignore]
from requests.exceptions import RequestException

from strix.runtime.caido_tunnel import CaidoTunnel


logger = logging.getLogger(__name__)


_SANDBOX_NETWORK_ENV = "STRIX_DOCKER_SANDBOX_NETWORK"


def _sandbox_network() -> str | None:
    value = os.environ.get(_SANDBOX_NETWORK_ENV, "").strip()
    return value or None


def _apply_sandbox_network(create_kwargs: dict[str, Any]) -> None:
    network = _sandbox_network()
    if network:
        create_kwargs["network"] = network
        create_kwargs.pop("ports", None)


_SANDBOX_DEVICES_ENV = "STRIX_DOCKER_SANDBOX_DEVICES"


def _sandbox_devices() -> list[str]:
    raw = os.environ.get(_SANDBOX_DEVICES_ENV, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def _apply_sandbox_devices(create_kwargs: dict[str, Any]) -> None:
    """Pass the host devices listed in ``STRIX_DOCKER_SANDBOX_DEVICES`` through.

    Comma-separated device paths, each mapped to the same path in the container
    with ``rwm`` access. A tunnel brought up inside the sandbox (OpenVPN,
    Tailscale) needs ``/dev/net/tun``: Docker's default device cgroup denies it
    even with ``NET_ADMIN``. Unset means no extra devices.
    """
    devices = _sandbox_devices()
    if not devices:
        return
    existing = [str(item) for item in cast("list[Any]", create_kwargs.get("devices") or [])]
    for path in devices:
        spec = f"{path}:{path}:rwm"
        if spec not in existing and path not in existing:
            existing.append(spec)
    create_kwargs["devices"] = existing


def _apply_resource_limits(create_kwargs: dict[str, Any]) -> None:
    """Apply optional cgroup resource caps from the environment. Unset/blank
    values leave docker's default (unbounded), so this is opt-in per host."""
    mem_limit = os.environ.get("STRIX_SANDBOX_MEM_LIMIT", "").strip()
    if mem_limit:
        create_kwargs["mem_limit"] = mem_limit

    shm_size = os.environ.get("STRIX_SANDBOX_SHM_SIZE", "").strip()
    if shm_size:
        create_kwargs["shm_size"] = shm_size

    cpus = os.environ.get("STRIX_SANDBOX_CPUS", "").strip()
    if cpus:
        with contextlib.suppress(ValueError, OverflowError):
            nano_cpus = int(float(cpus) * 1_000_000_000)
            if 0 < nano_cpus <= 2**63 - 1:
                create_kwargs["nano_cpus"] = nano_cpus

    pids_limit = os.environ.get("STRIX_SANDBOX_PIDS_LIMIT", "").strip()
    if pids_limit:
        with contextlib.suppress(ValueError):
            create_kwargs["pids_limit"] = int(pids_limit)


def _apply_log_limits(create_kwargs: dict[str, Any]) -> None:
    """Bound the container's json-file log so a runaway process in the sandbox
    (e.g. a tool that busy-loops writing to stdout) cannot fill the host disk
    and take the Docker daemon down with it.

    Unlike the cgroup caps above, this defaults **on** — docker's own default
    is an unbounded json-file, which is unsafe for an autonomous agent that
    executes arbitrary commands. ``max-file`` rotation means the on-disk cap is
    ``max-size * max-file``. Set ``STRIX_SANDBOX_LOG_MAX_SIZE`` to ``0``/``off``
    to opt back out to docker's default."""
    max_size = os.environ.get("STRIX_SANDBOX_LOG_MAX_SIZE", "50m").strip()
    if max_size.lower() in ("0", "off", "none", "unlimited"):
        return
    max_file = os.environ.get("STRIX_SANDBOX_LOG_MAX_FILE", "3").strip() or "3"
    create_kwargs["log_config"] = LogConfig(
        type=LogConfig.types.JSON,
        config={"max-size": max_size, "max-file": max_file},
    )


def _apply_run_labels(create_kwargs: dict[str, Any]) -> None:
    run_id = os.getenv("STRIX_RUN_ID")
    if not run_id:
        return
    labels = create_kwargs.setdefault("labels", {})
    if not isinstance(labels, dict):
        return
    labels["strix-run-id"] = run_id
    run_type = os.getenv("STRIX_RUN_TYPE")
    if run_type:
        labels["strix-run-type"] = run_type


# This mode is opt-in until the complete authenticated workflow can protect
# host-side agent output as well. A memory-backed mount is not a guarantee
# against host or virtual-machine swap.
_EPHEMERAL_BOOTSTRAP = r"""set -eu
if [ "${STRIX_DISABLE_PROXY:-}" != "1" ]; then
  args=()
  IFS=',' read -ra domains <<< "${STRIX_CAIDO_ALLOWED_DOMAINS:-}"
  for domain in "${domains[@]}"; do
    [ -z "$domain" ] || args+=(--ui-domain "$domain")
  done
  caido-cli --listen 127.0.0.1:48080 --allow-guests --no-logging --no-open \
    "${args[@]}" --import-ca-cert /app/certs/ca.p12 --import-ca-cert-pass "" \
    >/tmp/caido-startup.log 2>&1 &
  caido_pid=$!
  ready=0
  for attempt in {1..30}; do
    kill -0 "$caido_pid" 2>/dev/null || exit 1
    code=$(curl --noproxy '*' -s -o /dev/null -w '%{http_code}' \
      http://127.0.0.1:48080/graphql/ || true)
    if [[ "$code" = 200 || "$code" = 400 ]]; then
      ready=1
      break
    fi
    sleep 1
  done
  [ "$ready" = 1 ] || exit 1
  mkdir -p /home/pentester/.pki/nssdb
  certutil -N -d sql:/home/pentester/.pki/nssdb --empty-password
  certutil -A -n 'Testing Root CA' -t 'C,,' -i /app/certs/ca.crt -d sql:/home/pentester/.pki/nssdb
fi
mkdir -p /workspace/.agent-browser-screenshots
cd /workspace
exec tail -f /dev/null
"""


def _validate_ephemeral_image(attributes: dict[str, Any]) -> None:
    if os.environ.get("STRIX_EPHEMERAL_SANDBOX") != "1":
        return
    image_config = attributes.get("Config")
    if not isinstance(image_config, dict):
        raise TypeError("Ephemeral sandbox cannot inspect image volumes")
    if cast("dict[str, Any]", image_config).get("Volumes"):
        raise ValueError("Ephemeral sandbox does not support image volumes")


def _apply_ephemeral_sandbox(create_kwargs: dict[str, Any]) -> None:
    """Use a read-only image and temporary browser/proxy storage when requested."""
    if os.environ.get("STRIX_EPHEMERAL_SANDBOX") != "1":
        return
    if create_kwargs.get("mounts") or create_kwargs.get("devices"):
        raise ValueError("Ephemeral sandbox does not support host mounts or devices")
    if "SYS_ADMIN" in create_kwargs.get("cap_add", []):
        raise ValueError("Ephemeral sandbox does not support SYS_ADMIN")
    options = "uid=1000,gid=1000,mode=0700"
    create_kwargs.update(
        read_only=True,
        entrypoint=["/bin/bash", "-c"],
        command=[_EPHEMERAL_BOOTSTRAP],
        tmpfs={
            "/tmp": f"{options},size=512m,exec",  # nosec B108  # noqa: S108 - tmpfs mount
            "/workspace": f"{options},size=512m,exec",
            "/home/pentester/.local/share/caido": f"{options},size=512m",
            "/home/pentester/.pki": f"{options},size=16m",
            "/home/pentester/.agent-browser": f"{options},size=256m",
            "/home/pentester/.cache": f"{options},size=256m",
            "/home/pentester/.config": f"{options},size=128m",
        },
        log_config=LogConfig(type=LogConfig.types.NONE),
    )
    ports = create_kwargs.get("ports")
    if isinstance(ports, dict):
        cast("dict[str, Any]", ports).pop("48080/tcp", None)
    create_kwargs.setdefault("shm_size", "256m")


def _prepare_ephemeral_sandbox(
    create_kwargs: dict[str, Any], docker_client: Any, image: str
) -> None:
    if os.environ.get("STRIX_EPHEMERAL_SANDBOX") == "1":
        _validate_ephemeral_image(docker_client.images.get(image).attrs)
    _apply_ephemeral_sandbox(create_kwargs)


class StrixDockerSandboxSession(DockerSandboxSession):
    sandbox_network: str = ""
    ephemeral_sandbox: bool = False
    caido_tunnel: CaidoTunnel | None = None
    tunnel_lock: asyncio.Lock | None = None
    caido_tunnel_port: int = 0

    async def _resolve_exposed_port(self, port: int) -> ExposedPortEndpoint:
        if self.ephemeral_sandbox and port == 48080:
            if self.tunnel_lock is None:
                self.tunnel_lock = asyncio.Lock()
            async with self.tunnel_lock:
                if self.caido_tunnel is None:
                    tunnel = CaidoTunnel(str(self._container.id), port)
                    host_port = await tunnel.start()
                    self.caido_tunnel = tunnel
                    self.caido_tunnel_port = host_port
                return ExposedPortEndpoint(host="127.0.0.1", port=self.caido_tunnel_port)
        if not self.sandbox_network:
            return await super()._resolve_exposed_port(port)
        try:
            self._container.reload()
        except docker_errors.APIError as e:
            raise ExposedPortUnavailableError(
                port=port,
                exposed_ports=self.state.exposed_ports,
                reason="backend_unavailable",
                context={
                    "backend": "docker",
                    "detail": "container_reload_failed",
                    "network": self.sandbox_network,
                },
                cause=e,
            ) from e

        attrs: dict[str, Any] = getattr(self._container, "attrs", {}) or {}
        networks: dict[str, Any] = attrs.get("NetworkSettings", {}).get("Networks", {})
        endpoint: dict[str, Any] = networks.get(self.sandbox_network) or {}
        ip = endpoint.get("IPAddress") or endpoint.get("GlobalIPv6Address")
        if not isinstance(ip, str) or not ip:
            raise ExposedPortUnavailableError(
                port=port,
                exposed_ports=self.state.exposed_ports,
                reason="backend_unavailable",
                context={
                    "backend": "docker",
                    "detail": "container_not_on_network",
                    "network": self.sandbox_network,
                },
            )
        host = f"[{ip}]" if ":" in ip else ip
        return ExposedPortEndpoint(host=host, port=port, tls=False)


class StrixDockerSandboxClient(DockerSandboxClient):
    # Host directories to bind-mount into the container, set by the docker
    # backend before ``create()``. Each item is ``{source, target, read_only}``.
    strix_bind_mounts: list[dict[str, Any]] | None = None

    async def _create_container(
        self,
        image: str,
        *,
        manifest: Manifest | None = None,
        exposed_ports: tuple[int, ...] = (),
        session_id: uuid.UUID | None = None,
    ) -> Container:
        # ----- BEGIN VERBATIM COPY of DockerSandboxClient._create_container -----
        # SDK ref: src/agents/sandbox/sandboxes/docker.py:1434-1477 (v0.14.6).
        if not self.image_exists(image):
            repo, tag = parse_repository_tag(image)
            self.docker_client.images.pull(repo, tag=tag or None, all_tags=False)

        assert self.image_exists(image)
        environment: dict[str, str] | None = None
        if manifest:
            environment = await manifest.environment.resolve()
        # Strix delta from the SDK body: drop ``entrypoint`` override and
        # supply ``tail -f /dev/null`` as ``command`` so the image's
        # ENTRYPOINT (``docker-entrypoint.sh``) runs setup, then ``exec
        # "$@"`` becomes ``exec tail -f /dev/null`` for the keep-alive.
        # Without this, caido-cli + the in-container CA trust never get
        # initialized.
        create_kwargs: dict[str, Any] = {
            "image": image,
            "detach": True,
            "command": ["tail", "-f", "/dev/null"],
            "environment": environment,
        }
        if manifest is not None:
            docker_mounts = _build_docker_volume_mounts(
                manifest,
                session_id=session_id,
            )
            if docker_mounts:
                create_kwargs["mounts"] = docker_mounts
            if _manifest_requires_fuse(manifest):
                create_kwargs.update(
                    devices=["/dev/fuse"],
                    cap_add=["SYS_ADMIN"],
                    security_opt=["apparmor:unconfined"],
                )
            elif _manifest_requires_sys_admin(manifest):
                create_kwargs.update(
                    cap_add=["SYS_ADMIN"],
                    security_opt=["apparmor:unconfined"],
                )
        if exposed_ports:
            create_kwargs["ports"] = {
                _docker_port_key(port): ("127.0.0.1", None) for port in exposed_ports
            }
        # ----- END VERBATIM COPY -----

        # Strix injections — append, don't overwrite, so FUSE/SYS_ADMIN survives.
        cap_add: Any = create_kwargs.setdefault("cap_add", [])
        if not isinstance(cap_add, list):
            cap_add = list(cap_add)
            create_kwargs["cap_add"] = cap_add
        cap_add = cast("list[Any]", cap_add)
        for cap in ("NET_ADMIN", "NET_RAW"):
            if cap not in cap_add:
                cap_add.append(cap)

        extra_hosts = create_kwargs.setdefault("extra_hosts", {})
        extra_hosts["host.docker.internal"] = "host-gateway"

        _apply_sandbox_network(create_kwargs)
        _apply_sandbox_devices(create_kwargs)
        _apply_resource_limits(create_kwargs)
        _apply_log_limits(create_kwargs)
        _apply_run_labels(create_kwargs)

        # Strix injection: local source trees, sorted shallowest-first so a
        # nested spec lands on top of the tree it covers.
        bind_mounts = self.strix_bind_mounts or ()
        if bind_mounts:
            mounts = create_kwargs.setdefault("mounts", [])
            for spec in sorted(bind_mounts, key=lambda s: str(s["target"]).count("/")):
                mounts.append(
                    DockerSDKMount(
                        target=spec["target"],
                        source=spec["source"],
                        type="bind",
                        read_only=spec.get("read_only", False),
                    )
                )

        _prepare_ephemeral_sandbox(create_kwargs, self.docker_client, image)

        logger.debug(
            "Creating sandbox container: image=%s caps=%s exposed_ports=%s",
            image,
            cap_add,
            list(exposed_ports),
        )
        container = self.docker_client.containers.create(**create_kwargs)
        logger.info(
            "Sandbox container created: id=%s image=%s",
            container.short_id if hasattr(container, "short_id") else "?",
            image,
        )
        return container

    async def create(self, **kwargs: Any) -> SandboxSession:
        session = await super().create(**kwargs)
        network = _sandbox_network()
        inner = session._inner  # pyright: ignore[reportPrivateUsage]
        ephemeral = os.environ.get("STRIX_EPHEMERAL_SANDBOX") == "1"
        if (network or ephemeral) and isinstance(inner, DockerSandboxSession):
            inner.__class__ = StrixDockerSandboxSession
            private = cast("StrixDockerSandboxSession", inner)
            private.sandbox_network = network or ""
            private.ephemeral_sandbox = ephemeral
        return session

    async def delete(self, session: SandboxSession) -> SandboxSession:
        inner = session._inner  # pyright: ignore[reportPrivateUsage]
        if isinstance(inner, StrixDockerSandboxSession) and inner.caido_tunnel is not None:
            await inner.caido_tunnel.close()
            inner.caido_tunnel = None
        container_id = getattr(getattr(session._inner, "state", None), "container_id", None)  # pyright: ignore[reportPrivateUsage]
        if container_id:
            # Best-effort kill: NotFound/APIError cover a gone or unhappy
            # container. RequestException covers a torn-down daemon socket —
            # containers.get() -> inspect_container raises requests'
            # ConnectionError, which is a sibling of docker.errors.APIError
            # under requests.RequestException (not a subclass), so it escapes
            # an APIError-only suppress and surfaces a full traceback even
            # though this teardown is meant to be best-effort.
            with contextlib.suppress(
                docker_errors.NotFound, docker_errors.APIError, RequestException
            ):
                self.docker_client.containers.get(container_id).kill()
        return await super().delete(session)
