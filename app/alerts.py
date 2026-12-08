"""Alerting: rule-based thresholds with webhook + email (SMTP) channels.

Config persisted as JSON:
{
  "rules": [{"name":..., "metric": "occupancy"|"queue"|"no_detections_minutes",
             "threshold": N, "cooldown_s": 300}],
  "webhook": {"url": "...", "headers": {"Authorization": "Bearer ..."}},
  "email": {"smtp_host":..., "smtp_port": 587, "username":..., "password":...,
            "from":..., "to": [...]}
}
"""
import json
import smtplib
import threading
import time
import urllib.request
from email.message import EmailMessage
from pathlib import Path


class AlertManager:
    def __init__(self, path: str):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.config = {"rules": [], "webhook": {}, "email": {}}
        self.last_fired = {}   # rule name -> ts
        self.load()

    def load(self):
        try:
            if self.path.exists():
                self.config = json.loads(self.path.read_text())
        except Exception as e:
            print(f"[alerts] load failed: {e}", flush=True)

    def save(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock:
                self.path.write_text(json.dumps(self.config, indent=2))
        except Exception as e:
            print(f"[alerts] save failed: {e}", flush=True)

    def update_config(self, cfg):
        with self.lock:
            self.config = cfg
        self.save()

    def snapshot_config(self):
        with self.lock:
            return json.loads(json.dumps(self.config))

    def _send_webhook(self, rule, value):
        wh = self.config.get("webhook") or {}
        url = wh.get("url")
        if not url:
            return
        try:
            import json as _j
            payload = _j.dumps({"rule": rule["name"], "metric": rule["metric"],
                                "value": value, "threshold": rule["threshold"],
                                "ts": time.time()}).encode()
            req = urllib.request.Request(url, data=payload,
                                        headers={"Content-Type": "application/json",
                                                 **(wh.get("headers") or {})})
            urllib.request.urlopen(req, timeout=10)
        except Exception as e:
            print(f"[alerts] webhook failed: {e}", flush=True)

    def _send_email(self, rule, value):
        em = self.config.get("email") or {}
        if not em.get("smtp_host") or not em.get("to"):
            return
        try:
            msg = EmailMessage()
            msg["Subject"] = f"Alert: {rule['name']}"
            msg["From"] = em.get("from", em.get("username", ""))
            msg["To"] = ", ".join(em["to"])
            msg.set_content(f"Rule '{rule['name']}' triggered.\n"
                            f"Metric: {rule['metric']}\nValue: {value}\n"
                            f"Threshold: {rule['threshold']}\nTime: {time.ctime()}")
            with smtplib.SMTP(em["smtp_host"], em.get("smtp_port", 587), timeout=15) as s:
                s.starttls()
                if em.get("username"):
                    s.login(em["username"], em.get("password", ""))
                s.send_message(msg)
        except Exception as e:
            print(f"[alerts] email failed: {e}", flush=True)

    def evaluate(self, metrics: dict):
        now = time.time()
        for rule in self.config.get("rules", []):
            name = rule.get("name", "rule")
            metric = rule.get("metric")
            thr = rule.get("threshold", 0)
            cooldown = rule.get("cooldown_s", 300)
            value = metrics.get(metric)
            if value is None:
                continue
            triggered = False
            if metric == "no_detections_minutes":
                triggered = value >= thr
            else:
                triggered = value >= thr
            if not triggered:
                continue
            if now - self.last_fired.get(name, 0) < cooldown:
                continue
            self.last_fired[name] = now
            self._send_webhook(rule, value)
            self._send_email(rule, value)
            print(f"[alerts] fired '{name}' ({metric}={value} >= {thr})", flush=True)
