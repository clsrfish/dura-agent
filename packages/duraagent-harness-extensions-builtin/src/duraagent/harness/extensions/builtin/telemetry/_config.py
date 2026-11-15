from dataclasses import dataclass
from math import isfinite
from typing import Literal


@dataclass(frozen=True, kw_only=True)
class TelemetryConfig:
    enabled: bool = False
    traces: bool = True
    logs: bool = True
    exporter: Literal["console", "otlp_http"] = "console"
    service_name: str = "duraagent"
    capture_content: Literal["NO_CONTENT", "SPAN_ONLY", "EVENT_ONLY", "SPAN_AND_EVENT"] = (
        "NO_CONTENT"
    )
    export_timeout: float | int = 2.0

    def __post_init__(self):
        if any(type(value) is not bool for value in (self.enabled, self.traces, self.logs)):
            raise ValueError("Telemetry switches must be booleans")
        if self.exporter not in ("console", "otlp_http"):
            raise ValueError("Unsupported telemetry exporter")
        if self.capture_content not in ("NO_CONTENT", "SPAN_ONLY", "EVENT_ONLY", "SPAN_AND_EVENT"):
            raise ValueError("Unsupported telemetry content mode")
        if not isinstance(self.service_name, str) or not self.service_name.strip():
            raise ValueError("Telemetry service_name must be nonblank text")
        if (
            type(self.export_timeout) not in (float, int)
            or not isfinite(self.export_timeout)
            or not 0 < self.export_timeout <= 30
        ):
            raise ValueError("Telemetry export_timeout must be in (0, 30] seconds")
