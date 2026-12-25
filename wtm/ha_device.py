"""Home Assistant: one device with all entities, its controls, and the move
from the older one-topic-per-entity discovery.

`mqtt.discovery: device` switches it on. The first time, the entities HA
already knows are handed over with HA's own migration message, so their
entity ids, history and the Energy dashboard stay: same `unique_id`, same
device identifier. `mqtt.discovery: components` hands them back.
Which one HA was told last is remembered in `discovery.json` beside state.json.
"""
from __future__ import annotations

import json
import random
import threading

from .util import read_json, save_json

REPO_URL = "https://github.com/machadolucas/watermeter_ocr"
DEVICE_ID = "water_cam_mac"
STATUS = ["ok", "parse_failed", "wrong_view", "align_failed", "dark_frame", "no_frame", "unstable",
          "candidate", "backward", "too_fast", "unresolved", "doubtful", "validate_failed", "error", "paused", "starting"]
ALIGNMENT = ["tracking", "searching", "checking", "moved", "lost", "off"]
MIGRATE = json.dumps({"migrate_discovery": True})


class HaDevice:
    """Builds the device payload and runs the hand-over."""

    def __init__(self, cfg, mqttc, log, version, marker_path, features, meter_since=None,
                 timer=threading.Timer):
        self.cfg, self.mqttc, self.log, self.version = cfg, mqttc, log, version
        self.marker_path = marker_path
        self.features = set(features)       # flow, margin, alignment, overlay
        self.meter_since = meter_since      # set only by "New meter installed"
        self._timer = timer
        self._handed_over = False       # in this process
        self.base = cfg.mqtt_main_topic
        self.topic = f"{cfg.ha_discovery_prefix}/device/{DEVICE_ID}/config"

    # -- payload ------------------------------------------------------------

    def payload(self):
        base, cfg = self.base, self.cfg
        service = {"topic": self.mqttc.service_topic}
        fresh = {"topic": self.mqttc.availability_topic}
        expire = self.mqttc.expire_after()
        measured = {"availability": [service, fresh], "availability_mode": "all"}
        if expire:
            measured["expire_after"] = expire
        diag = {"availability": [service], "state_topic": f"{base}/diag",
                "entity_category": "diagnostic"}
        leak = {"availability": [service, fresh], "availability_mode": "all",
                "state_topic": f"{base}/leak", "platform": "binary_sensor", "device_class": "problem"}
        total = {
            "platform": "sensor", "name": "Water Total", "unique_id": "water_total_macocr",
            "state_topic": f"{base}/main/value", "unit_of_measurement": "m³",
            # Net register: the meter is bidirectional and corrections can lower it.
            "state_class": "total", "device_class": "water", "suggested_display_precision": 3,
            **measured}
        if self.meter_since:
            # HA adds the whole reading as new use whenever last_reset changes, the
            # first time it appears included. So it is only ever sent after a meter swap.
            total["last_reset_value_template"] = f"{{{{ '{self.meter_since}' }}}}"
        parts = {
            "water_total": total,
            "water_rate_lpm": {
                "platform": "sensor", "name": "Water Rate L/min", "unique_id": "water_rate_lpm_macocr",
                "state_topic": f"{base}/main/rate_lpm", "unit_of_measurement": "L/min",
                "device_class": "volume_flow_rate", "state_class": "measurement",
                "suggested_display_precision": 1, "icon": "mdi:water-pump", **measured},
            "water_15min": {
                "platform": "sensor", "name": "Water last 15 min", "unique_id": "water_15min_macocr",
                "default_entity_id": "sensor.water_meter_last_15_min", "state_topic": f"{base}/leak",
                "value_template": "{{ value_json.litres_15min }}", "unit_of_measurement": "L",
                "json_attributes_topic": f"{base}/leak",
                "json_attributes_template": "{{ {'steps': value_json.steps_15min} | tojson }}",
                "state_class": "measurement", "icon": "mdi:water-outline",
                "availability": [service, fresh], "availability_mode": "all"},
            "water_60min": {
                "platform": "sensor", "name": "Water last hour", "unique_id": "water_60min_macocr",
                "default_entity_id": "sensor.water_meter_last_hour", "state_topic": f"{base}/leak",
                "value_template": "{{ value_json.litres_60min }}", "unit_of_measurement": "L",
                "json_attributes_topic": f"{base}/leak",
                "json_attributes_template": "{{ {'steps': value_json.steps_60min} | tojson }}",
                "state_class": "measurement", "icon": "mdi:water-outline",
                "availability": [service, fresh], "availability_mode": "all"},
            "last_reading": {
                "platform": "sensor", "name": "Last reading", "unique_id": "water_last_reading_macocr",
                "default_entity_id": "sensor.water_meter_last_reading", "device_class": "timestamp",
                "value_template": "{{ value_json.last_reading }}", **diag},
            "status": {
                "platform": "sensor", "name": "Reading status", "unique_id": "water_status_macocr",
                "default_entity_id": "sensor.water_meter_reading_status", "device_class": "enum",
                "options": STATUS, "value_template": "{{ value_json.status }}", **diag},
            "success": {
                "platform": "sensor", "name": "Reading success", "unique_id": "water_success_macocr",
                "default_entity_id": "sensor.water_meter_reading_success", "unit_of_measurement": "%",
                "state_class": "measurement", "icon": "mdi:check-decagram-outline",
                "value_template": "{{ value_json.success }}", **diag},
            "first_try": {
                "platform": "sensor", "name": "First photo success", "unique_id": "water_first_try_macocr",
                "default_entity_id": "sensor.water_meter_first_photo_success",
                "unit_of_measurement": "%", "state_class": "measurement", "icon": "mdi:camera-outline",
                "value_template": "{{ value_json.first_try }}", **diag},
            "photo_time": {
                "platform": "sensor", "name": "Photo time", "unique_id": "water_photo_time_macocr",
                "default_entity_id": "sensor.water_meter_photo_time", "device_class": "duration",
                "unit_of_measurement": "s", "state_class": "measurement",
                "value_template": "{{ value_json.photo_time }}", **diag},
            "camera_reachable": {
                "platform": "binary_sensor", "name": "Camera reachable",
                "unique_id": "water_camera_reachable_macocr",
                "default_entity_id": "binary_sensor.water_meter_camera_reachable",
                "device_class": "connectivity", "value_template": "{{ value_json.camera }}", **diag},
            "leak_burst": {
                "name": "Water burst", "unique_id": "water_leak_burst_macocr",
                "default_entity_id": "binary_sensor.water_meter_burst",
                "value_template": "{{ value_json.burst }}", **leak},
            "leak_tap": {
                "name": "Water left running", "unique_id": "water_leak_tap_macocr",
                "default_entity_id": "binary_sensor.water_meter_left_running",
                "value_template": "{{ value_json.tap }}", **leak},
            "leak_toilet": {
                "name": "Water never pauses", "unique_id": "water_leak_toilet_macocr",
                "default_entity_id": "binary_sensor.water_meter_never_pauses",
                "value_template": "{{ value_json.toilet }}", **leak},
            "leak_slow": {
                "name": "Slow water leak", "unique_id": "water_leak_slow_macocr",
                "default_entity_id": "binary_sensor.water_meter_slow_leak",
                "value_template": "{{ value_json.slow }}", **leak},
            "read_now": self._button("Read now", "read_now", "mdi:camera"),
            "new_meter": self._button("New meter installed", "new_meter", "mdi:counter"),
            "pause": {
                "platform": "switch", "name": "Pause for aiming", "unique_id": "water_pause_macocr",
                "default_entity_id": "switch.water_meter_pause_for_aiming",
                "command_topic": f"{base}/cmd/pause", "state_topic": f"{base}/diag",
                "value_template": "{{ value_json.paused }}", "entity_category": "config",
                "icon": "mdi:pause-circle-outline", "availability": [service]},
        }
        if "flow" in self.features:
            parts["water_flow_m3h"] = {
                "platform": "sensor", "name": "Water Flow", "unique_id": "water_flow_m3h_macocr",
                "state_topic": f"{base}/main/flow_m3h", "unit_of_measurement": "m³/h",
                "device_class": "volume_flow_rate", "state_class": "measurement",
                "icon": "mdi:water-pump", **measured}
        if "margin" in self.features:
            parts["digit_margin"] = {
                "platform": "sensor", "name": "Lowest digit margin", "unique_id": "water_margin_macocr",
                "default_entity_id": "sensor.water_meter_lowest_digit_margin",
                "state_class": "measurement", "icon": "mdi:format-text-variant-outline",
                "value_template": "{{ value_json.margin }}", **diag}
        if "alignment" in self.features:
            parts["alignment"] = {
                "platform": "sensor", "name": "Camera alignment", "unique_id": "water_alignment_macocr",
                "default_entity_id": "sensor.water_meter_camera_alignment", "device_class": "enum",
                "options": ALIGNMENT, "availability": [service], "entity_category": "diagnostic",
                "state_topic": f"{base}/alignment", "value_template": "{{ value_json.state }}",
                "json_attributes_topic": f"{base}/alignment"}
            parts["find_display"] = self._button("Find display again", "find_display", "mdi:image-search")
        if "overlay" in self.features:
            parts["water_overlay"] = {
                "platform": "camera", "name": cfg.overlay_camera_name,
                "unique_id": cfg.overlay_camera_unique_id, "encoding": "",
                "topic": cfg.overlay_camera_topic or f"{base}/debug/overlay"}
        return {
            "device": {"identifiers": [DEVICE_ID], "name": "Water Meter (Mac OCR)",
                       "manufacturer": "watermeter_ocr", "model": "Camera reading of a digital meter",
                       "sw_version": self.version},
            "origin": {"name": "watermeter_ocr", "sw_version": self.version, "support_url": REPO_URL},
            "components": parts,
        }

    def _button(self, name, cmd, icon):
        return {"platform": "button", "name": name, "unique_id": f"water_{cmd}_macocr",
                "default_entity_id": f"button.water_meter_{cmd}", "icon": icon,
                "command_topic": f"{self.base}/cmd/{cmd}", "entity_category": "config",
                "availability": [{"topic": self.mqttc.service_topic}]}

    # -- hand-over ----------------------------------------------------------

    def _old_topics(self):
        pre = self.cfg.ha_discovery_prefix
        kept = [f"{pre}/sensor/water_total/config", f"{pre}/sensor/water_rate_lpm/config",
                f"{pre}/camera/water_overlay/config"]
        if "flow" in self.features:
            kept.append(f"{pre}/sensor/water_flow_m3h/config")
        return kept, [f"{pre}/sensor/water_rate/config"]       # m³/min duplicate: dropped

    def told(self):
        raw = read_json(self.marker_path, None)
        return raw.get("mode", "components") if isinstance(raw, dict) else "components"

    def _remember(self, mode):
        try:
            save_json(self.marker_path, {"mode": mode})
        except OSError as e:
            self.log.warning("Saving %s failed: %s", self.marker_path, e)

    def _later(self, sec, fn):
        t = self._timer(sec, fn)
        t.daemon = True
        t.start()

    def announce(self):
        """Tell HA about the device. Runs on every (re)connect and HA start.

        The hand-over runs once per process, not once ever: an older release
        that ran in between, or a broker that went away in the middle, leaves
        old configs behind. For entities HA already has from the device it
        changes nothing.
        """
        send = self.mqttc.publish
        body = json.dumps(self.payload(), ensure_ascii=False)
        if self._handed_over:
            send(self.topic, body, retain=True, qos=1)
            return
        if self.told() == "device":
            send(self.topic, body, retain=True, qos=1)      # HA needn't wait for it
        kept, dropped = self._old_topics()
        self.log.warning("Handing %d entities over to device discovery", len(kept))
        for t in kept:
            send(t, MIGRATE, qos=1)
        for t in dropped:
            send(t, "", retain=True, qos=1)

        def second():
            send(self.topic, body, retain=True, qos=1)
            self._later(7.0, third)

        def third():
            if not self.mqttc.connected:
                return                              # again at the next connect
            for t in kept:
                send(t, "", retain=True, qos=1)     # clears the broker, not the entities
            self._handed_over = True
            self._remember("device")
            self.log.info("Device discovery is in place")
        self._later(3.0, second)

    def withdraw(self, announce_components):
        """Back to one topic per entity (`mqtt.discovery: components`)."""
        if self.told() != "device":
            return False
        self.log.warning("Handing the entities back to single-component discovery")
        self.mqttc.publish(self.topic, MIGRATE, qos=1)

        def second():
            announce_components()
            self._later(7.0, third)

        def third():
            if not self.mqttc.connected:
                return
            self.mqttc.publish(self.topic, "", retain=True, qos=1)
            self._remember("components")
        self._later(3.0, second)
        return True

    def on_ha_start(self):
        """HA restarted: send discovery and states again after a short random
        delay, so all publishers don't answer at once."""
        def again():
            self.mqttc.discovery()      # the configured mode decides, also after a hand-back
            self.mqttc.resend()
        self._later(random.uniform(1.0, 5.0), again)
