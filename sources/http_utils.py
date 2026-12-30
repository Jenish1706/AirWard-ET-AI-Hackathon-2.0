"""Shared, retrying HTTP client helpers for source adapters."""

from __future__ import annotations

from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sources.config import HTTP_TIMEOUT

RETRY_STATUS_CODES = (429, 500, 502, 503, 504)


def build_session(
    total_retries: int = 3,
    connect_retries: int = 3,
    read_retries: int = 3,
    status_retries: int = 3,
) -> requests.Session:
    """Create an HTTP session with bounded retries for idempotent source calls."""

    retry = Retry(
        total=total_retries,
        connect=connect_retries,
        read=read_retries,
        status=status_retries,
        backoff_factor=0.5,
        status_forcelist=RETRY_STATUS_CODES,
        allowed_methods=frozenset({"GET", "POST"}),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


HTTP_SESSION = build_session()


def response_json(response: requests.Response, source: str) -> dict[str, Any]:
    """Return an object JSON response or raise a source-specific, useful error."""

    try:
        payload = response.json()
    except ValueError as exc:
        content_type = response.headers.get("Content-Type", "unknown")
        raise RuntimeError(
            f"{source} returned invalid JSON (content type: {content_type})."
        ) from exc

    if not isinstance(payload, dict):
        raise RuntimeError(f"{source} returned JSON that is not an object.")

    return payload


def request_timeout() -> tuple[float, float]:
    """Return the explicit connect/read timeout used by all source HTTP calls."""

    return HTTP_TIMEOUT
