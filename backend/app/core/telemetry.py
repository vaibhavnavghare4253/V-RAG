import json
import logging
import time
import uuid
from fastapi import Request
from opentelemetry import trace
from starlette.middleware.base import BaseHTTPMiddleware


class JsonFormatter(logging.Formatter):
    """Formats application logs as structured JSON lines."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)
        return json.dumps(payload)


def configure_structured_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("adaptivedocai")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def get_tracer(name: str = "adaptivedocai"):
    return trace.get_tracer(name)


app_logger = configure_structured_logging()


class RequestTelemetryMiddleware(BaseHTTPMiddleware):
    """Attaches X-Request-ID, starts an OpenTelemetry span, and logs structured request metrics."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        start = time.perf_counter()
        tracer = get_tracer()

        with tracer.start_as_current_span(f"{request.method} {request.url.path}") as span:
            span.set_attribute("http.method", request.method)
            span.set_attribute("http.target", request.url.path)
            span.set_attribute("request.id", request_id)

            response = await call_next(request)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            span.set_attribute("http.status_code", response.status_code)
            response.headers["X-Request-ID"] = request_id

            app_logger.info(
                "http_request",
                extra={
                    "extra_fields": {
                        "request_id": request_id,
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": response.status_code,
                        "latency_ms": latency_ms,
                    }
                },
            )
            return response

