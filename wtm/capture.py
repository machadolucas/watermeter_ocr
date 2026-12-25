"""One lit photo from the ESP32 camera."""
from __future__ import annotations

import hashlib
import time

import cv2
import numpy as np
import requests

PHOTO_MAX_SEC = 15.0    # hard limit for receiving one image body
SNAPSHOT_AGE_SEC = 0.15  # exposure to response headers in "snapshot" mode


def _read_capped(r, cap, deadline=None):
    """Read a streamed response body, raising if it exceeds `cap` bytes or is
    still arriving at `deadline` (monotonic). The HTTP timeout only bounds the
    pause between two packets."""
    buf = bytearray()
    try:
        for chunk in r.iter_content(chunk_size=65536):
            buf.extend(chunk)
            if len(buf) > cap:
                raise ValueError(f"image body exceeds max_image_bytes={cap}")
            if deadline is not None and time.monotonic() > deadline:
                raise ValueError(f"image body still arriving after {PHOTO_MAX_SEC:.0f} s")
    finally:
        close = getattr(r, "close", None)
        if close:
            close()
    return bytes(buf)


def _never_connected(exc):
    """True when the request cannot have reached the board."""
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return True
    reason = getattr(exc.args[0], "reason", None) if exc.args else None
    return type(reason).__name__ in ("NewConnectionError", "ConnectTimeoutError")


def _fetch_jpeg(cfg, session, log, stamp=None):
    """Return the raw JPEG bytes of one flash-lit frame; raises on HTTP failure.

    When `stamp` is a dict, stamp["t_frame"] is set to the time.monotonic()
    midpoint from starting the kept GET to receiving its headers (stream=True).
    This is a host-side exposure proxy, NOT a camera timestamp. A constant
    buffering bias cancels between phase observations and scheduling; variable
    buffering does not. The sync margin must cover that variation plus edge
    jitter. Body transfer, flash-off and OCR are deliberately excluded. Do not
    move this stamp to the end of the transfer without camera timing evidence.
    """
    base = cfg.esp32_base_url.rstrip("/")
    timeout = (cfg.esp32_connect_timeout_sec, cfg.image_timeout)
    snapshot_url = cfg.esp32_snapshot_url or (base + ":8080/")
    if cfg.esp32_capture_mode == "snapshot":
        # The board lights the flash itself (capture_delay, on_capture_start /
        # on_capture_end) and answers once the lit frame is there, so the
        # exposure is just before the headers, not halfway through the request.
        t_a = time.monotonic()
        r = session.get(snapshot_url, timeout=timeout, stream=True)
        r.raise_for_status()
        if stamp is not None:
            stamp["t_frame"] = time.monotonic() - SNAPSHOT_AGE_SEC
        return _read_capped(r, cfg.max_image_bytes, t_a + PHOTO_MAX_SEC)
    if cfg.esp32_capture_mode != "esphome":
        t_a = time.monotonic()
        r = session.get(base + "/capture_with_flashlight", timeout=timeout, stream=True)
        r.raise_for_status()
        if stamp is not None:
            stamp["t_frame"] = (t_a + time.monotonic()) / 2.0
        return _read_capped(r, cfg.max_image_bytes, t_a + PHOTO_MAX_SEC)
    maybe_lit = True
    try:
        try:
            session.post(base + cfg.esp32_flash_on_path, timeout=timeout).raise_for_status()
        except requests.RequestException as e:
            maybe_lit = not _never_connected(e)
            raise
        time.sleep(cfg.esp32_flash_settle_sec)
        for _ in range(cfg.esp32_discard_frames):
            session.get(snapshot_url, timeout=timeout).raise_for_status()
        t_a = time.monotonic()
        r = session.get(snapshot_url, timeout=timeout, stream=True)
        r.raise_for_status()
        if stamp is not None:
            stamp["t_frame"] = (t_a + time.monotonic()) / 2.0
        return _read_capped(r, cfg.max_image_bytes, t_a + PHOTO_MAX_SEC)
    finally:
        # Never leave the LEDs on if the snapshot failed. Retry once; never
        # raise. Pointless (2 x timeout) when the board was never reached.
        for attempt in (1, 2) if maybe_lit else ():
            try:
                session.post(base + cfg.esp32_flash_off_path, timeout=timeout).raise_for_status()
                break
            except Exception as e:
                if attempt == 2:
                    log.warning(f"Flash off failed: {e}")


def needs_image_files(cfg):
    """Do the OCR helpers read frames by path? The per-digit classifier works
    on the frame in memory; only Apple Vision needs files."""
    if cfg.meter_type != "digital" or cfg.digital_ocr_preprocess != "none":
        return True
    split = cfg.digital_total_int_digits and cfg.digital_total_frac_digits
    flow_by_path = bool(cfg.digital_flow_roi) and not cfg.digital_flow_digits
    return not split or flow_by_path


class CameraHealth:
    """Reachability of the camera: one line when it is lost, one when it returns."""

    def __init__(self, log, clock=time.monotonic):
        self.log = log
        self.clock = clock
        self.lost_at = None
        self.failures = 0
        self.error = ""
        self._last_photo = None

    def is_repeat(self, content):
        """True when the camera sent the very same bytes again. Sensor noise
        makes every real photo different, so a repeat is an old picture: read
        as a photo, it would look like a healthy meter with no water use."""
        digest = hashlib.blake2b(content, digest_size=16).digest()
        repeat, self._last_photo = digest == self._last_photo, digest
        return repeat

    @property
    def reachable(self):
        return self.lost_at is None

    def ok(self):
        if self.lost_at is not None:
            self.log.warning("Camera is back after %.0f s (%d failed photos, last: %s)",
                             self.clock() - self.lost_at, self.failures, self.error)
        self.lost_at, self.failures, self.error = None, 0, ""

    def failed(self, exc):
        self.failures += 1
        self.error = f"{type(exc).__name__}: {exc}"[:200]
        if self.lost_at is None:
            self.lost_at = self.clock()
            self.log.warning("Capture failed: %s", self.error)
        else:
            self.log.debug("Capture failed: %s", self.error)


def capture_frame(cfg, session, log, stamp=None, health=None):
    """Fetch + decode one JPEG from the ESP32 camera.

    Returns the decoded BGR ndarray on success, or None on HTTP/decode failure.
    A connection the board dropped (it restarted, or an idle keep-alive) is
    retried once at once. Callers own backoff policy (mechanical retries on the
    next loop iteration; run_digital_cycle retries within the same cycle).
    """
    try:
        try:
            content = _fetch_jpeg(cfg, session, log, stamp=stamp)
        except requests.exceptions.ConnectionError as e:
            if _never_connected(e):
                raise
            content = _fetch_jpeg(cfg, session, log, stamp=stamp)
        if not content:
            raise ValueError("empty image body")
        if health is not None and health.is_repeat(content):
            raise ValueError("the camera repeats its previous picture")
        raw = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError("image decode failed")
        if needs_image_files(cfg):
            with open(cfg.image_path, "wb") as f:
                f.write(content)
        if stamp is not None:
            stamp["jpeg"] = content
    except Exception as e:  # includes cv2.error
        if health is not None:
            health.failed(e)
        else:
            log.warning(f"Capture failed: {e}")
        return None
    if health is not None:
        health.ok()
    return raw
