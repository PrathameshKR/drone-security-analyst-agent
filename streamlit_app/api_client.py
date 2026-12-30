"""Small, consistent HTTP client for the embedded FastAPI service."""
from __future__ import annotations

from typing import Any

import requests


class APIClient:
    """Callable API client preserving the existing api(method, path, ...) interface."""

    def __init__(self, base_url: str, default_timeout: float = 90) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_timeout = default_timeout
        self.session = requests.Session()

    def __call__(self, method: str, path: str, **kwargs: Any) -> Any:
        timeout = kwargs.pop("timeout", self.default_timeout)
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            response = self.session.request(
                method=method.upper(), url=url, timeout=timeout, **kwargs
            )
        except requests.Timeout as exc:
            raise RuntimeError(
                f"API request timed out after {timeout} seconds: {method.upper()} {path}"
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not reach the application API: {exc}") from exc

        if not response.ok:
            try:
                payload = response.json()
                detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
            except (ValueError, requests.JSONDecodeError):
                detail = response.text
            if isinstance(detail, (dict, list)):
                detail = str(detail)
            detail = str(detail).strip()[:1500] or response.reason
            raise RuntimeError(f"API returned HTTP {response.status_code}: {detail}")

        if response.status_code == 204 or not response.content:
            return None
        try:
            return response.json()
        except requests.JSONDecodeError as exc:
            raise RuntimeError(
                f"API returned invalid JSON for {method.upper()} {path}."
            ) from exc
