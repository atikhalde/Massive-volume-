from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor

log = logging.getLogger(__name__)


class TelegramNotifier:
    """Low-latency Telegram Bot API sender with retry and async dispatch.

    Credentials are read only from environment unless explicitly passed.
    """

    def __init__(
        self,
        token: str | None = None,
        chat_id: str | None = None,
        *,
        timeout: float = 6.0,
        max_retries: int = 3,
        max_workers: int = 4,
    ) -> None:
        self.token = token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
        if not self.token or not self.chat_id:
            raise ValueError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in the environment")
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="tg-send")

    def send(self, text: str, *, parse_mode: str | None = None) -> None:
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        payload: dict = {
            "chat_id": self.chat_id,
            "text": text,
            "disable_web_page_preview": True,
        }
        if parse_mode:
            payload["parse_mode"] = parse_mode
        body = json.dumps(payload).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            request = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
                    if result.get("ok"):
                        return
                    last_err = RuntimeError("Telegram API rejected the message")
            except urllib.error.HTTPError as exc:
                # Never leak the token-bearing URL into logs.
                if exc.code == 429:
                    retry_after = float(exc.headers.get("Retry-After", "1.0") or "1.0")
                    time.sleep(min(retry_after, 3.0))
                    last_err = RuntimeError("Telegram rate-limited (HTTP 429)")
                    continue
                if 400 <= exc.code < 500:
                    raise RuntimeError(f"Telegram send failed with HTTP {exc.code}") from None
                last_err = RuntimeError(f"Telegram send failed with HTTP {exc.code}")
            except urllib.error.URLError as exc:
                last_err = RuntimeError(f"Telegram connection failed: {exc.reason}")
            except TimeoutError:
                last_err = RuntimeError("Telegram send timed out")

            if attempt + 1 < self.max_retries:
                time.sleep(0.25 * (3 ** attempt))

        raise (last_err or RuntimeError("Telegram send failed")) from None

    def send_async(self, text: str, *, parse_mode: str | None = None) -> Future:
        """Fire-and-forget Telegram alert on a background thread for zero scan-loop blocking."""

        def _worker() -> None:
            try:
                self.send(text, parse_mode=parse_mode)
            except Exception as exc:
                log.error("Async Telegram delivery failed: %s", exc)

        return self._executor.submit(_worker)

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)
