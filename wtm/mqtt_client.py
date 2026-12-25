"""MQTT connection, Home Assistant discovery and availability."""
from __future__ import annotations

import json
import queue

import paho.mqtt.client as mqtt

from .config import flow_tracked


class MqttClient:
    """MQTT publisher with HA discovery, an LWT and an availability topic.

    Paho's network thread (loop_start) owns connecting and reconnecting: the
    first connect is connect_async(), so a broker that is down at startup is
    retried by paho with backoff (reconnect_delay_set). The main loop never
    calls reconnect()/connect() itself — two owners raced and reset sockets.

    Availability: the broker publishes the retained LWT "offline" when the
    connection drops uncleanly; `set_available()` publishes "online"/"offline"
    (retained, QoS 1) when freshness changes; every (re)connect republishes
    discovery and then the current availability.
    """
    def __init__(self,cfg,log):
        self.cfg=cfg; self.log=log
        self.client=mqtt.Client(
            client_id=cfg.mqtt_client_id,
            clean_session=True,
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,)
        if cfg.mqtt_username: self.client.username_pw_set(cfg.mqtt_username,cfg.mqtt_password)
        self.availability_topic = (getattr(cfg, "mqtt_availability_topic", "")
                                   or f"{cfg.mqtt_main_topic}/status")
        self.available = False
        self.flow_from_layout = False   # the geometric reader reads the flow line
        # With device discovery "is the service there" and "is the reading fresh"
        # are two topics: diagnostics must stay readable while readings fail.
        self.service_topic = f"{cfg.mqtt_main_topic}/service"
        self.device = None              # HaDevice, set before connect()
        self.meter_since = None         # set only once another meter was installed
        self.commands = queue.Queue(maxsize=20)     # (name, payload) from HA
        self._latest = {}               # topic -> (payload, retain, qos)
        two_topics = getattr(cfg, "mqtt_discovery", "components") == "device"
        try:
            self.client.will_set(self.service_topic if two_topics else self.availability_topic,
                                 "offline", qos=1, retain=True)
            self.client.reconnect_delay_set(min_delay=1, max_delay=60)
        except Exception as e:
            self.log.warning(f"MQTT will/reconnect setup failed: {e}")
        self.connected=False
        self._loop_started=False
        def _on_connect(client, userdata, flags, reason_code, properties=None):
            # reason_code 0 == Success. Anything else means the broker rejected
            # the CONNECT (bad credentials, protocol mismatch, etc). Publishing
            # in that state silently no-ops because `if self.connected:` passes,
            # so keep the flag False on failure.
            if reason_code == 0:
                self.connected = True
                self.log.info(f"MQTT connected rc={reason_code}")
                # Republish HA discovery payloads on every (re)connect. These are
                # retained on the broker so we do NOT need to republish every loop.
                try:
                    self.discovery()
                except Exception as e:
                    self.log.warning(f"MQTT discovery publish failed: {e}")
                # Replace the LWT's retained "offline" (or confirm it) with the
                # current freshness-derived state.
                self._publish_availability()
                if self.device is not None:
                    client.subscribe([(f"{self.cfg.mqtt_main_topic}/cmd/+", 1),
                                      (f"{self.cfg.ha_discovery_prefix}/status", 1)])
                self.resend()
            else:
                self.connected = False
                self.log.error(f"MQTT connect rejected rc={reason_code}")

        def _on_disconnect(client, userdata, disconnect_flags, reason_code, properties=None):
            self.connected = False
            self.log.warning(f"MQTT disconnected rc={reason_code}")

        def _on_message(client, userdata, msg):
            text = msg.payload.decode("utf-8", "replace").strip()
            if msg.topic == f"{self.cfg.ha_discovery_prefix}/status":
                if text == "online" and not msg.retain:
                    self.device.on_ha_start()
                return
            # A retained command would run again on every reconnect.
            if msg.retain or len(text) > 20:
                self.log.warning("Ignored a retained or odd command on %s", msg.topic)
                return
            name = msg.topic.rsplit("/", 1)[-1]
            # Clearing a retained command arrives as a live, empty message.
            if text not in (("ON", "OFF") if name == "pause" else ("PRESS",)):
                self.log.warning("Ignored %r on %s", text, msg.topic)
                return
            try:
                self.commands.put_nowait((name, text))
            except queue.Full:
                self.log.warning("Too many commands waiting; dropped %s", msg.topic)

        self.client.on_message = _on_message
        self.client.on_connect = _on_connect
        self.client.on_disconnect = _on_disconnect
    def _ensure_loop(self):
        if not self._loop_started:
            try:
                self.client.loop_start()
                self._loop_started = True
            except Exception as e:
                self.log.error(f"MQTT loop_start failed: {e}")
    def connect(self):
        try:
            self.client.connect_async(self.cfg.mqtt_host, self.cfg.mqtt_port, keepalive=30)
        except Exception as e:
            self.log.error(f"MQTT connect failed: {e}")
        self._ensure_loop()
    def publish(self,t,p,retain=False,qos=0):
        if self.connected: self.client.publish(t,p,retain=retain,qos=qos)
    def ensure_connection(self):
        """Kept for callers; paho's loop thread owns reconnection."""
        self._ensure_loop()
    def publish_state(self, t, p, retain=True, qos=1):
        """Publish a state and remember it, so a reconnect or an HA restart can
        send it again. Unchanged states are not repeated."""
        if self._latest.get(t, (None,))[0] == p and self.connected:
            return
        self._latest[t] = (p, retain, qos)
        self.publish(t, p, retain=retain, qos=qos)
    def resend(self):
        for t, (p, retain, qos) in list(self._latest.items()):
            self.publish(t, p, retain=retain, qos=qos)
    def _publish_availability(self):
        if self.device is not None:
            self.publish(self.service_topic, "online", retain=True, qos=1)
        self.publish(self.availability_topic,
                     "online" if self.available else "offline", retain=True, qos=1)
    def set_available(self, available):
        available = bool(available)
        if available == self.available:
            return
        self.available = available
        if available:
            self.log.info("Availability -> online")
        else:
            self.log.warning("Availability -> offline (no accepted reading for >= %ss)",
                             getattr(self.cfg, "mqtt_stale_after_sec", "?"))
        self._publish_availability()
    def _availability(self):
        """Discovery fields shared by the measurements.

        `expire_after` is HA's own check: every accepted reading republishes
        the value, so silence means the service hangs while paho's thread
        still keeps the connection (and "online") alive.
        """
        out = {"availability_topic": self.availability_topic,
               "payload_available": "online",
               "payload_not_available": "offline"}
        if self.expire_after():
            out["expire_after"] = self.expire_after()
        return out
    def expire_after(self):
        stale = float(getattr(self.cfg, "mqtt_stale_after_sec", 0) or 0)
        if stale <= 0:
            return 0
        slowest = max(getattr(self.cfg, "interval_sec", 0), getattr(self.cfg, "quiet_interval_sec", 0))
        return int(max(1.5 * stale, 5 * slowest))
    def close(self, timeout=2.0):
        """Say "offline" and disconnect, so no last will is needed."""
        try:
            if self.connected:
                self.available = False
                info = self.client.publish(self.availability_topic, "offline", retain=True, qos=1)
                if self.device is not None:
                    info = self.client.publish(self.service_topic, "offline", retain=True, qos=1)
                info.wait_for_publish(timeout)
            self.client.disconnect()
            self.client.loop_stop()
        except Exception as e:
            self.log.warning(f"MQTT close failed: {e}")
    def discovery(self):
        """Announce the entities, in the form `mqtt.discovery` asks for."""
        if self.device is None:
            self._components()
        elif self.cfg.mqtt_discovery == "device":
            self.device.announce()
        elif not self.device.withdraw(self._components):
            self._components()
    def _components(self):
        base = self.cfg.mqtt_main_topic
        pre  = self.cfg.ha_discovery_prefix

        total = {
            "name": "Water Total",
            "state_topic": f"{base}/main/value",
            "unit_of_measurement": "m³",
            # Net register: the meter is bidirectional and corrections can
            # lower it, so "total" (dips are legitimate) not total_increasing.
            "state_class": "total",
            "device_class": "water",
            "unique_id": "water_total_macocr",
            "device": {"identifiers": ["water_cam_mac"], "name": "Water Meter (Mac OCR)"},
            **self._availability(),
        }
        if self.meter_since:
            # As in wtm/ha_device.py: only ever after a meter swap.
            total["last_reset_value_template"] = f"{{{{ '{self.meter_since}' }}}}"
        rate = {
            "name": "Water Rate",
            "state_topic": f"{base}/main/rate",
            "unit_of_measurement": "m³/min",
            "state_class": "measurement",
            "unique_id": "water_rate_macocr",
            **self._availability(),
            "device": {"identifiers": ["water_cam_mac"], "name": "Water Meter (Mac OCR)"},
        }
        rate_lpm = {
            "name": "Water Rate L/min",
            "state_topic": f"{base}/main/rate_lpm",
            "unit_of_measurement": "L/min",
            "state_class": "measurement",
            "unique_id": "water_rate_lpm_macocr",
            **self._availability(),
            "icon": "mdi:water-pump",
            "device": {"identifiers": ["water_cam_mac"], "name": "Water Meter (Mac OCR)"},
        }
        self.publish(f"{pre}/sensor/water_total/config",json.dumps(total),retain=True, qos=1)
        self.publish(f"{pre}/sensor/water_rate/config",json.dumps(rate),retain=True, qos=1)
        self.publish(f"{pre}/sensor/water_rate_lpm/config", json.dumps(rate_lpm), retain=True, qos=1)

        # Digital meters publish an on-meter instantaneous flow in m³/h directly
        # (no need to infer it from deltas). Advertise the sensor only when
        # (a) we're in digital mode AND (b) a flow ROI is actually configured —
        # some installs capture only the total line because of flash glare.
        digital_flow_tracked = (
            getattr(self.cfg, "meter_type", "mechanical") == "digital"
            and (flow_tracked(self.cfg) or self.flow_from_layout)
        )
        if digital_flow_tracked:
            flow_m3h = {
                "name": "Water Flow",
                "state_topic": f"{base}/main/flow_m3h",
                "unit_of_measurement": "m³/h",
                "state_class": "measurement",
                "device_class": "volume_flow_rate",
                "unique_id": "water_flow_m3h_macocr",
            **self._availability(),
                "icon": "mdi:water-pump",
                "device": {"identifiers": ["water_cam_mac"], "name": "Water Meter (Mac OCR)"},
            }
            self.publish(f"{pre}/sensor/water_flow_m3h/config", json.dumps(flow_m3h), retain=True, qos=1)

        cam = {
            "name": self.cfg.overlay_camera_name,
            "topic": self.cfg.overlay_camera_topic,
            "encoding": "",    # we publish raw JPEG bytes
            "unique_id": self.cfg.overlay_camera_unique_id,
            "device": {"identifiers": ["water_cam_mac"], "name": "Water Meter (Mac OCR)"},
        }
        self.publish(f"{pre}/camera/water_overlay/config", json.dumps(cam), retain=True, qos=1)
