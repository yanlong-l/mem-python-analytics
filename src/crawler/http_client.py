"""礼貌限速、自动指数退避重试的跨平台 HTTP 客户端。"""

from __future__ import annotations

import random
import threading
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from src.utils.logging_setup import setup_logger

logger = setup_logger(__name__)

DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Connection": "keep-alive",
}


class PoliteHttpClient:
    """带全局速率限制、随机抖动与指数退避重试的线程安全 HTTP 会话封装。"""

    def __init__(
        self,
        min_interval: float = 0.25,
        jitter: float = 0.15,
        timeout: float = 15.0,
        max_retries: int = 4,
        pool_maxsize: int = 16,
    ) -> None:
        self.min_interval = min_interval
        self.jitter = jitter
        self.timeout = timeout
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._last_request_ts = 0.0

        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)
        adapter = HTTPAdapter(pool_connections=pool_maxsize, pool_maxsize=pool_maxsize)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last_request_ts)
            if wait > 0:
                time.sleep(wait + random.uniform(0, self.jitter))
            self._last_request_ts = time.monotonic()

    def get_bytes(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> bytes:
        """执行带重试的 GET 请求并返回原始字节流。"""
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
                if resp.status_code == 200:
                    return resp.content
                if resp.status_code in (429, 500, 502, 503, 504):
                    backoff = (1.5 ** attempt) + random.uniform(0.2, 0.8)
                    logger.warning("HTTP %s on %s (attempt %d/%d), backoff %.1fs", resp.status_code, url, attempt, self.max_retries, backoff)
                    time.sleep(backoff)
                    continue
                resp.raise_for_status()
            except (requests.RequestException, TimeoutError) as exc:
                last_err = exc
                backoff = (1.5 ** attempt) + random.uniform(0.2, 0.8)
                logger.warning("Request error on %s (attempt %d/%d): %s; retry in %.1fs", url, attempt, self.max_retries, exc, backoff)
                time.sleep(backoff)

        raise RuntimeError(f"Failed to fetch {url} after {self.max_retries} retries: {last_err}")

    def get_text(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        encodings: tuple[str, ...] = ("utf-8", "gb18030"),
    ) -> str:
        raw = self.get_bytes(url, params=params)
        for enc in encodings:
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="ignore")

    def get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        text = self.get_text(url, params=params, encodings=("utf-8",))
        import json

        return json.loads(text)

    def close(self) -> None:
        self.session.close()
