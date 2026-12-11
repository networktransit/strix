"""The report data required by scan-end telemetry."""

from typing import Any, Protocol


class TelemetryReport(Protocol):
    posthog_scan_ended_sent: bool
    scarf_scan_ended_sent: bool
    scan_ended_exit_reason: str | None
    vulnerability_reports: list[dict[str, Any]]
    run_record: dict[str, Any]

    def get_process_duration_seconds(self) -> float: ...
    def get_process_llm_usage(self) -> dict[str, int | float]: ...
    def get_process_llm_providers(self) -> dict[str, dict[str, float]]: ...
