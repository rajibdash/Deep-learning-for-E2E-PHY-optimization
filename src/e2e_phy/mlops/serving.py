"""Minimal HTTP inference service for a model bundle (standard library only).

Endpoints (JSON)::

    GET  /healthz       liveness
    GET  /v1/model      system parameters and provenance of the loaded model
    GET  /metrics       request counters in Prometheus text format
    POST /v1/encode     {"messages": [3, 7]} or {"bits": [[0, 1, ...]]}   -> {"symbols": [[...2n floats...]]}
    POST /v1/decode     {"received": [[...2n floats...]], "soft": false}  -> {"messages": [...], "bits": [[...]]}
    POST /v1/transmit   {"messages": [...], "ebn0_db": 5.0, "seed": 0}    -> decoded messages and error counts

The request handling lives in :class:`InferenceService`, which is independent
of the socket layer. The server binds to ``127.0.0.1`` unless told otherwise
and has no authentication; put it behind a gateway before exposing it.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping

import numpy as np

from e2e_phy import __version__
from e2e_phy.bits import messages_to_bits, popcount
from e2e_phy.channels.awgn import noise_std
from e2e_phy.config import to_plain
from e2e_phy.models.runtime import AutoencoderRuntime

MAX_BATCH = 10_000
MAX_BODY_BYTES = 4 * 1024 * 1024
_LOGGER = logging.getLogger("e2e_phy.serving")


class RequestError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _array(value: Any, dtype: Any, name: str, ndim: int) -> np.ndarray:
    if not isinstance(value, list) or not value:
        raise RequestError(400, f"'{name}' must be a non-empty list")
    if len(value) > MAX_BATCH:
        raise RequestError(413, f"'{name}' exceeds the batch limit of {MAX_BATCH}")
    try:
        array = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RequestError(400, f"'{name}' is not a rectangular numeric list") from exc
    if array.ndim != ndim:
        raise RequestError(400, f"'{name}' must have {ndim} dimension(s)")
    if not np.isfinite(array).all():
        raise RequestError(400, f"'{name}' contains non-finite numbers")
    return array


def _integers(value: Any, name: str, ndim: int) -> np.ndarray:
    array = _array(value, np.float64, name, ndim)
    if not np.equal(np.mod(array, 1), 0).all():
        raise RequestError(400, f"'{name}' must contain integers")
    return array.astype(np.int64)


class InferenceService:
    def __init__(self, runtime: AutoencoderRuntime, model_info: Mapping[str, Any] | None = None) -> None:
        self.runtime = runtime
        self.model_info = dict(model_info or {})
        runtime.prepare()  # build the lookup table before serving concurrent requests
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, int], int] = {}
        self._seconds: dict[str, float] = {}

    # ------------------------------------------------------------------ dispatch
    def handle(self, method: str, path: str, body: bytes | None = None) -> tuple[int, str, bytes]:
        """Process one request and return ``(status, content type, payload)``."""
        route = path.split("?", 1)[0].rstrip("/") or "/"
        started = time.perf_counter()
        try:
            status, content_type, payload = self._dispatch(method.upper(), route, body)
        except RequestError as error:
            status, content_type = error.status, "application/json"
            payload = json.dumps({"error": error.message}).encode("utf-8")
        with self._lock:
            key = (route if status != 404 else "unknown", status)
            self._requests[key] = self._requests.get(key, 0) + 1
            self._seconds[key[0]] = self._seconds.get(key[0], 0.0) + time.perf_counter() - started
        return status, content_type, payload

    def _dispatch(self, method: str, route: str, body: bytes | None) -> tuple[int, str, bytes]:
        getters = {"/healthz": self._health, "/v1/model": self._model}
        posters = {"/v1/encode": self._encode, "/v1/decode": self._decode, "/v1/transmit": self._transmit}
        if route == "/metrics":
            if method != "GET":
                raise RequestError(405, "use GET")
            return 200, "text/plain; version=0.0.4", self._metrics().encode("utf-8")
        if route in getters:
            if method != "GET":
                raise RequestError(405, "use GET")
            return 200, "application/json", json.dumps(getters[route]()).encode("utf-8")
        if route in posters:
            if method != "POST":
                raise RequestError(405, "use POST")
            return 200, "application/json", json.dumps(posters[route](self._json(body))).encode("utf-8")
        raise RequestError(404, "unknown path")

    @staticmethod
    def _json(body: bytes | None) -> dict[str, Any]:
        try:
            document = json.loads((body or b"").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RequestError(400, "request body is not valid JSON") from exc
        if not isinstance(document, dict):
            raise RequestError(400, "request body must be a JSON object")
        return document

    # ----------------------------------------------------------------- endpoints
    def _health(self) -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    def _model(self) -> dict[str, Any]:
        system = self.runtime.system
        return {
            "system": to_plain(system),
            "M": system.M,
            "n": system.n,
            "real_dims": system.real_dims,
            "parameters": self.runtime.parameter_count,
            "info": to_plain(self.model_info),
        }

    def _messages(self, document: Mapping[str, Any]) -> np.ndarray:
        system = self.runtime.system
        if ("messages" in document) == ("bits" in document):
            raise RequestError(400, "provide exactly one of 'messages' and 'bits'")
        if "messages" in document:
            messages = _integers(document["messages"], "messages", 1)
        else:
            bits = _integers(document["bits"], "bits", 2)
            if bits.shape[1] != system.k or not np.isin(bits, (0, 1)).all():
                raise RequestError(400, f"'bits' must be rows of {system.k} values in {{0, 1}}")
            messages = bits @ (1 << np.arange(system.k - 1, -1, -1, dtype=np.int64))
        if messages.min() < 0 or messages.max() >= system.M:
            raise RequestError(400, f"messages must lie in [0, {system.M})")
        return messages

    def _encode(self, document: Mapping[str, Any]) -> dict[str, Any]:
        symbols = self.runtime.encode(self._messages(document))
        return {"symbols": symbols.astype(float).tolist()}

    def _received(self, document: Mapping[str, Any]) -> np.ndarray:
        received = _array(document.get("received"), np.float32, "received", 2)
        if received.shape[1] != self.runtime.system.real_dims:
            raise RequestError(400, f"'received' rows must have {self.runtime.system.real_dims} values")
        return received

    def _decode(self, document: Mapping[str, Any]) -> dict[str, Any]:
        received = self._received(document)
        soft = document.get("soft", False)
        if not isinstance(soft, bool):
            raise RequestError(400, "'soft' must be a boolean")
        messages = self.runtime.decode(received)
        response: dict[str, Any] = {
            "messages": messages.tolist(),
            "bits": messages_to_bits(messages, self.runtime.system.k).tolist(),
        }
        if soft:
            response["probabilities"] = self.runtime.soft_outputs(received).astype(float).tolist()
        return response

    def _transmit(self, document: Mapping[str, Any]) -> dict[str, Any]:
        system = self.runtime.system
        messages = self._messages(document)
        ebn0_db = document.get("ebn0_db")
        if isinstance(ebn0_db, bool) or not isinstance(ebn0_db, (int, float)) or not -50.0 <= ebn0_db <= 100.0:
            raise RequestError(400, "'ebn0_db' must be a number between -50 and 100")
        seed = document.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
            raise RequestError(400, "'seed' must be a non-negative integer")
        rng = np.random.default_rng(seed)
        std = np.float32(noise_std(float(ebn0_db), float(system.bits_per_channel_use)))
        sent = self.runtime.encode(messages)
        received = sent + std * rng.standard_normal(sent.shape, dtype=np.float32)
        decoded = self.runtime.decode(received)
        wrong_bits = popcount(messages ^ decoded)
        return {
            "decoded": decoded.tolist(),
            "bit_errors": int(wrong_bits.sum()),
            "message_errors": int(np.count_nonzero(wrong_bits)),
            "ber": float(wrong_bits.sum()) / (messages.size * system.k),
        }

    def _metrics(self) -> str:
        with self._lock:
            requests = sorted(self._requests.items())
            seconds = sorted(self._seconds.items())
        lines = ["# TYPE e2e_phy_requests_total counter"]
        lines += [f'e2e_phy_requests_total{{route="{r}",status="{s}"}} {count}' for (r, s), count in requests]
        lines.append("# TYPE e2e_phy_request_seconds_total counter")
        lines += [f'e2e_phy_request_seconds_total{{route="{r}"}} {total:.6f}' for r, total in seconds]
        return "\n".join(lines) + "\n"


def _handler(service: InferenceService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = f"e2e-phy/{__version__}"

        def _respond(self, status: int, content_type: str, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802 - name fixed by http.server
            self._respond(*service.handle("GET", self.path))

        def do_POST(self) -> None:  # noqa: N802 - name fixed by http.server
            header = self.headers.get("Content-Length")
            if header is None or not header.isdigit():
                self._respond(411, "application/json", b'{"error": "Content-Length required"}')
                return
            if int(header) > MAX_BODY_BYTES:
                self._respond(413, "application/json", b'{"error": "request body too large"}')
                return
            self._respond(*service.handle("POST", self.path, self.rfile.read(int(header))))

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature of the base class
            _LOGGER.info("%s - %s", self.address_string(), format % args)

    return Handler


def make_server(
    runtime: AutoencoderRuntime,
    host: str = "127.0.0.1",
    port: int = 8080,
    model_info: Mapping[str, Any] | None = None,
) -> ThreadingHTTPServer:
    """Create the HTTP server; call ``serve_forever()`` on it. Port 0 picks a free port."""
    return ThreadingHTTPServer((host, port), _handler(InferenceService(runtime, model_info)))
