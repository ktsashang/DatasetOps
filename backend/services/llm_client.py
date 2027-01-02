"""The only code that talks to an LLM, over an OpenAI-compatible HTTP API.

The key is used in one header. No message, log entry or repr here contains it, and no
redirect or proxy can carry it to another server.
"""

import ipaddress
import os
import time
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlsplit

import httpx2

MAX_RESPONSE_BYTES = 64 * 1024
RETRY_STATUSES = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """A failed request. The message is written by this app, so it can be stored."""

    def __init__(self, message: str, *, can_retry: bool) -> None:
        super().__init__(message)
        self.can_retry = can_retry


class LLMSetupError(ValueError):
    """Raised when a setting is unsafe or unusable. The message never repeats it."""


@dataclass(frozen=True)
class LLMSettings:
    """Where the LLM is. Printing this never shows the key."""

    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)


class LLM(Protocol):
    """What the agent needs from an LLM. Tests use a fake one."""

    model: str
    host: str  # with scheme and port, such as http://localhost:11434

    def complete(self, body: str, seconds: float) -> str:
        """Send a request body unchanged. Return the answer, or raise LLMError."""
        ...


def _is_this_computer(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check_address(address: str) -> str:
    """Return the address without a final slash, or raise LLMSetupError."""
    try:
        parts = urlsplit(address)
        host, _ = parts.hostname, parts.port
    except ValueError:
        host = None
    if not host or parts.scheme not in ("http", "https"):
        raise LLMSetupError("LLM_BASE_URL is not a valid web address.")
    if "@" in parts.netloc or parts.query or parts.fragment:
        raise LLMSetupError("LLM_BASE_URL must not contain a user name, password or query.")
    if parts.scheme == "http" and not _is_this_computer(host):
        raise LLMSetupError("LLM_BASE_URL must start with https, except for localhost.")
    return address.rstrip("/")


def _server_of(address: str) -> str:
    """Return the scheme, name and port of a checked address, always spelled the same way.

    The path is left out, because some services put a secret there.
    """
    parts = urlsplit(address)
    name = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    is_usual = parts.port in (None, {"http": 80, "https": 443}[parts.scheme])
    return f"{parts.scheme}://{name}" + ("" if is_usual else f":{parts.port}")


def read_settings() -> LLMSettings | None:
    """Read the environment. Return None if no LLM is set up.

    The key is optional, because many local models do not need one.
    """
    address, model = (os.environ.get(name, "").strip() for name in ("LLM_BASE_URL", "LLM_MODEL"))
    if not address or not model:
        return None
    key = os.environ.get("LLM_API_KEY") or None
    # Python's own error for such a header would quote the key.
    if key and not (key.isascii() and key.isprintable() and " " not in key):
        raise LLMSetupError("LLM_API_KEY contains characters that cannot be sent.")
    return LLMSettings(_check_address(address), model, key)


class HttpLLM:
    """Sends requests to the address in the settings, and nowhere else."""

    def __init__(self, settings: LLMSettings) -> None:
        self._settings = settings
        self.model = settings.model
        self.host = _server_of(settings.base_url)

    def complete(self, body: str, seconds: float) -> str:
        """Send a request body unchanged. Return the answer, or raise LLMError."""
        try:
            return self._send(body, time.monotonic() + seconds, seconds)
        except LLMError:
            raise
        except httpx2.TimeoutException:
            raise LLMError("The LLM did not answer in time.", can_retry=True) from None
        except httpx2.TransportError:
            raise LLMError("The LLM could not be reached.", can_retry=True) from None
        except Exception:
            # The original message could contain the header with the key.
            raise LLMError("The request to the LLM failed.", can_retry=False) from None

    def _send(self, body: str, deadline: float, seconds: float) -> str:
        headers = {"Content-Type": "application/json"}
        if self._settings.api_key:
            headers["Authorization"] = f"Bearer {self._settings.api_key}"
        # trust_env would allow proxies and a .netrc file to change where the key goes.
        with (
            httpx2.Client(follow_redirects=False, trust_env=False, timeout=seconds) as client,
            client.stream(
                "POST", f"{self._settings.base_url}/chat/completions",
                content=body.encode(), headers=headers,
            ) as response,
        ):
            if response.is_redirect:
                raise LLMError(
                    "The LLM sent the request on to another address, which is not followed.",
                    can_retry=False,
                )
            if response.status_code != 200:
                raise LLMError(
                    f"The LLM answered with status {response.status_code}.",
                    can_retry=response.status_code in RETRY_STATUSES,
                )
            contents = b""
            for part in response.iter_bytes():
                contents += part
                if len(contents) > MAX_RESPONSE_BYTES:
                    raise LLMError("The answer of the LLM was too long.", can_retry=False)
                if time.monotonic() > deadline:
                    raise LLMError("The LLM did not answer in time.", can_retry=True)
        return contents.decode(errors="replace")


def create_llm() -> LLM | None:
    """Return the LLM from the settings, or None if there is none."""
    settings = read_settings()
    return HttpLLM(settings) if settings else None
