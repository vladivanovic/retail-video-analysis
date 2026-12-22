"""FastAPI webapp: MJPEG annotated stream + live telemetry (WebSocket + REST).

Run:  RVA_SOURCE=rtsp://... python -m app.webapp   (or RVA_SOURCE=demo)
CLI:  python -m app.webapp --device mps --source demo --port 8099
"""
import asyncio
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

# Optional CLI overrides (only when run as a script; env vars still work).
if __name__ == "__main__":
    import argparse
    _p = argparse.ArgumentParser(add_help=False)
    _p.add_argument("--source", default=None)
    _p.add_argument("--model", default=None)
    _p.add_argument("--conf", type=float, default=None)
    _p.add_argument("--imgsz", type=int, default=None)
    _p.add_argument("--device", default=None)
    _p.add_argument("--port", type=int, default=None)
    _p.add_argument("--export", default=None)
    _args, _ = _p.parse_known_args(sys.argv[1:])
    if _args.source is not None:
        os.environ["RVA_SOURCE"] = _args.source
    if _args.model is not None:
        os.environ["RVA_MODEL"] = _args.model
    if _args.conf is not None:
        os.environ["RVA_CONF"] = str(_args.conf)
    if _args.imgsz is not None:
        os.environ["RVA_IMGSZ"] = str(_args.imgsz)
    if _args.device is not None:
        os.environ["RVA_DEVICE"] = _args.device
    if _args.port is not None:
        os.environ["RVA_PORT"] = str(_args.port)
    if _args.export is not None:
        os.environ["RVA_EXPORT"] = _args.export

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import (HTMLResponse, JSONResponse, Response,
                               StreamingResponse)

from .config import load_settings
from .detector import Detector
from .dwell import DwellTracker
from .heatmap import GRID_H, GRID_W, Heatmap, cell_index
from .ingest import FrameSource
from .store import Store
from .telemetry import Telemetry
from .zones import ZoneSet
from .entryexit import LineCounter
from .alerts import AlertManager
from .metrics import (INFERENCE_MS, FRAMES, DETECTIONS, OCCUPANCY, ENTRIES,
                      EXITS, available as metrics_available, render as metrics_render)
from .reid import ReIDGallery

settings = load_settings()
source = FrameSource(settings)
detector = None  # may be replaced by ProcessDetector
process_detector = None

telemetry = Telemetry()
store = Store(tz_offset_h=settings.tz_offset_h)
heatmap = Heatmap()
dwell = DwellTracker(hysteresis_s=settings.dwell_hysteresis_s)
zones = ZoneSet(settings.zones_file)
line_counter = LineCounter(axis=settings.line_axis, position=settings.line_position)
alerts = AlertManager(settings.alerts_file)
reid = ReIDGallery(ttl_s=settings.reid_ttl_s, model_path=settings.reid_model) if settings.reid else None

_state_lock = threading.Lock()
_state = {"jpeg": None, "seq": 0, "raw_jpeg": None}
_extra_lock = threading.Lock()
_extra = {"zones": {}, "occupancy": 0, "capacity": settings.capacity,
          "entries": 0, "exits": 0, "net": 0,
          "unique_visitors": 0, "privacy": settings.privacy, "reid_map": {}}
_pipeline_stop = threading.Event()
_pipeline_thread = None


def _adaptive_imgsz(frame):
    if settings.imgsz and settings.imgsz > 0:
        base = settings.imgsz
    else:
        m = max(frame.shape[:2])
        if m >= 960:
            base = 640
        elif m >= 640:
            base = 480
        else:
            base = 320
    if settings.adaptive_imgsz and settings.imgsz > 0:
        m = max(frame.shape[:2])
        cap = 640 if m >= 960 else (480 if m >= 640 else 320)
        base = min(base, cap)
    return base


def _infer(frame):
    eff = _adaptive_imgsz(frame)
    global process_detector, detector
    if process_detector is not None:
        try:
            if not process_detector.alive():
                raise RuntimeError("process detector not alive")
            dets, annotated, ms = process_detector.infer(frame, eff)
        except Exception as e:
            print(f"[webapp] process detector error: {e}; falling back to in-process", flush=True)
            try:
                process_detector.close()
            except Exception:
                pass
            process_detector = None
            dets, annotated, ms = None, None, 0.0
        if annotated is None:
            if detector is None:
                detector = Detector(settings.model, settings.conf, settings.imgsz or 640,
                                    settings.device, settings.classes, settings.tracker)
            t0 = time.time()
            dets, annotated = detector.infer(frame, eff)
            ms = (time.time() - t0) * 1000
        return dets, annotated, ms, eff
    else:
        if detector is None:
            detector = Detector(settings.model, settings.conf, settings.imgsz or 640,
                                settings.device, settings.classes)
        t0 = time.time()
        dets, annotated = detector.infer(frame, eff)
        ms = (time.time() - t0) * 1000
        return dets, annotated, ms, eff


def _blur_persons(frame, dets):
    if settings.privacy not in ("blur", "box"):
        return frame
    out = frame.copy()
    for d in dets:
        if d.get("class") != "person":
            continue
        x1, y1, x2, y2 = [int(v) for v in d["xyxy"]]
        h, w = out.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if settings.privacy == "blur":
            roi = out[y1:y2, x1:x2]
            k = max(3, (min(x2 - x1, y2 - y1) // 4) | 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def _pipeline():
    """Grabs the freshest frame, infers, publishes annotated JPEG + telemetry."""
    last_seq = -1
    minute_buf = {}
    cur_minute = int(time.time() // 60)
    last_snap = 0.0
    last_alert_eval = 0.0
    last_det_time = time.time()
    while not _pipeline_stop.is_set():
        frame, seq = source.latest()
        if frame is None or seq == last_seq:
            time.sleep(0.01)
            continue
        last_seq = seq
        t0 = time.time()
        dets, annotated, ms, eff = _infer(frame)
        # adaptive imgsz note: process detector used eff; in-process uses configured
        if annotated is None:
            annotated = frame.copy()
        annotated = _blur_persons(annotated, dets)
        # dwell seconds label (+ stable visitor id when reid is on)
        dwell_events = dwell.update(dets, frame.shape)
        for d in dets:
            if d["id"] in dwell_events:
                x1, y1 = int(d["xyxy"][0]), int(d["xyxy"][1])
                base = f"{dwell_events[d['id']]:.0f}s"
                vid = reid_map.get(d["id"]) if "reid_map" in locals() else None
                label = f"V{vid} {base}" if vid else f"{base}"  # clean: stable V only
                cv2.putText(annotated, label,
                            (x1, max(14, y1 - 20)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2)
        if dets:
            last_det_time = time.time()
        # entry/exit
        line_counter.update(dets, frame.shape)
        le = line_counter.snapshot()
        # zones
        zcounts = zones.count(dets, frame.shape)
        # reid
        unique_visitors = 0
        reid_map = {}
        if reid is not None:
            reid_map = reid.assign(frame, dets)
            unique_visitors = reid.unique_count()
        # telemetry
        telemetry.update(dets, ms)
        store.record(dets)
        heatmap.update(dets, frame.shape)
        # minute cell buffer
        m = int(time.time() // 60)
        if m != cur_minute:
            store.record_cells(minute_buf, cur_minute * 60)
            minute_buf, cur_minute = {}, m
        for d in dets:
            if d["class"] == "person":
                c = cell_index(d.get("xyxy"), frame.shape[0], frame.shape[1])
                if c is not None:
                    idx = c[0] * GRID_W + c[1]
                    minute_buf[idx] = minute_buf.get(idx, 0) + 1
        # raw snapshot (privacy-blurred)
        if time.time() - last_snap > 10.0:
            snap_frame = _blur_persons(frame, dets) if settings.privacy != "none" else frame
            ok2, raw = cv2.imencode(".jpg", snap_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok2:
                with _state_lock:
                    _state["raw_jpeg"] = raw.tobytes()
            last_snap = time.time()
        # jpeg encode (dynamic quality)
        q = settings.jpeg_quality
        if ms and ms > 40:
            q = max(50, q - 20)
        ok, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            with _state_lock:
                _state["jpeg"], _state["seq"] = jpg.tobytes(), seq
        # update extra state
        occupancy = sum(1 for d in dets if d.get("class") == "person")
        with _extra_lock:
            _extra["zones"] = zcounts
            _extra["occupancy"] = occupancy
            _extra["entries"] = le["entries"]
            _extra["exits"] = le["exits"]
            _extra["net"] = le["net"]
            _extra["unique_visitors"] = unique_visitors if reid else unique_track_count()
            _extra["reid_map"] = {str(k): v for k,v in (reid_map.items() if reid else {})}
        # metrics
        try:
            FRAMES.inc()
            INFERENCE_MS.observe(ms)
            for d in dets:
                DETECTIONS.labels(cls=d["class"]).inc()
            OCCUPANCY.set(occupancy)
        except Exception:
            pass
        # alert eval (throttled)
        if time.time() - last_alert_eval > settings.alert_check_s:
            last_alert_eval = time.time()
            no_det_min = (time.time() - last_det_time) / 60.0 if not dets else 0.0
            alert_metrics = {
                "occupancy": occupancy,
                "capacity_utilization": (occupancy / settings.capacity * 100.0) if settings.capacity else 0.0,
                "no_detections_minutes": no_det_min,
            }
            # zone counts as metrics
            for zn, zc in zcounts.items():
                alert_metrics[f"zone_{zn}"] = zc
            try:
                alerts.evaluate(alert_metrics)
            except Exception as e:
                print(f"[alerts] eval error: {e}", flush=True)

        # retention rollup (daily, best-effort) - handled by separate thread


def unique_track_count():
    try:
        return telemetry.snapshot().get("unique_tracks_seen", 0)
    except Exception:
        return 0


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global detector, process_detector, store, source
    # Fresh per-lifecycle instances (threads are not restartable).
    source = FrameSource(settings)
    store = Store(tz_offset_h=settings.tz_offset_h)
    # CoreML export on demand
    if settings.export:
        try:
            from ultralytics import YOLO
            m = YOLO(settings.model)
            out = m.export(format=settings.export, imgsz=settings.imgsz or 640)
            print(f"[webapp] exported model to {out}", flush=True)
        except Exception as e:
            print(f"[webapp] export failed: {e}", flush=True)
    if settings.use_mp and process_detector is None and detector is None:
        try:
            from .process_detector import ProcessDetector
            process_detector = ProcessDetector(settings.model, settings.conf,
                                              settings.imgsz, settings.device,
                                              settings.classes, settings.tracker)
        except Exception as e:
            print(f"[webapp] multiprocessing detector failed ({e}); using in-process", flush=True)
            process_detector = None
    if process_detector is None and detector is None:
        detector = Detector(settings.model, settings.conf, settings.imgsz, settings.device,
                            settings.classes)
    global _pipeline_thread
    _pipeline_thread = threading.Thread(target=_pipeline, daemon=True, name="pipeline")
    _pipeline_thread.start()
    source.start()
    store.start()
    threading.Thread(target=_background, daemon=True, name="background").start()
    yield
    # graceful shutdown
    try:
        _pipeline_stop.set()
    except Exception:
        pass
    try:
        source.stop()
    except Exception:
        pass
    # kill worker early so pipeline isn't stuck in 30s infer
    try:
        if process_detector is not None:
            process_detector.close()
    except Exception:
        pass
    try:
        if _pipeline_thread is not None:
            _pipeline_thread.join(timeout=1.5)
    except Exception:
        pass
    try:
        store.stop()
    except Exception:
        pass
    if process_detector is not None:
        try:
            process_detector.close()
        except Exception:
            pass


def _background():
    """Periodic retention rollup."""
    while True:
        try:
            _rollup()
        except Exception as e:
            print(f"[bg] rollup error: {e}", flush=True)
        time.sleep(86400)


def _rollup():
    # aggregate minute_counts older than 7 days? Keep simple: prune track_events older than retention.
    import sqlite3
    db = store.conn if hasattr(store, "conn") else None
    if db is None:
        return
    cutoff = int(time.time()) - settings.retention_days * 86400
    try:
        cur = db.cursor()
        cur.execute("DELETE FROM track_events WHERE ts < ?", (cutoff,))
        cur.execute("DELETE FROM minute_counts WHERE bucket < ?", (cutoff,))
        cur.execute("DELETE FROM cell_counts WHERE bucket < ?", (cutoff,))
        db.commit()
        print(f"[bg] pruned data older than {settings.retention_days} days", flush=True)
    except Exception as e:
        print(f"[bg] prune failed: {e}", flush=True)


app = FastAPI(title="retail-video-analysis", lifespan=lifespan)

# Optional simple per-IP rate limiting (RVA_RATE_LIMIT req/min, 0 = disabled).
_RL_LIMIT = int(os.getenv("RVA_RATE_LIMIT", "0") or "0")
if _RL_LIMIT > 0:
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse as _RLResp

    class _RateLimitMiddleware(BaseHTTPMiddleware):
        def __init__(self, app):
            super().__init__(app)
            self._buckets = {}

        async def dispatch(self, request, call_next):
            import time as _t
            ip = request.client.host if request.client else "unknown"
            now = _t.time()
            b = self._buckets.get(ip)
            if b is None or now - b[0] >= 60:
                b = [now, 0]
                self._buckets[ip] = b
            b[1] += 1
            if b[1] > _RL_LIMIT:
                return _RLResp({"error": "rate limit exceeded"}, status_code=429)
            return await call_next(request)

    app.add_middleware(_RateLimitMiddleware)


@app.get("/", response_class=HTMLResponse)
async def index():
    return Path(__file__).with_name("static").joinpath("index.html").read_text()


@app.get("/admin", response_class=HTMLResponse)
async def admin():
    p = Path(__file__).with_name("static").joinpath("admin.html")
    if p.exists():
        return p.read_text()
    return HTMLResponse("<h1>admin page missing</h1>", status_code=404)

@app.get("/monitor", response_class=HTMLResponse)
async def monitor():
    p = Path(__file__).with_name("static").joinpath("monitor.html")
    if p.exists():
        return p.read_text()
    return HTMLResponse("<h1>monitor page missing</h1>", status_code=404)


@app.get("/healthz")
async def healthz():
    return {"status": "ok", "source": settings.source}


@app.get("/metrics")
async def metrics():
    if not settings.metrics:
        return Response(status_code=404)
    return Response(content=metrics_render(), media_type="text/plain; version=0.0.4")


@app.get("/api/telemetry")
async def api_telemetry():
    snap = telemetry.snapshot()
    snap["capture_fps"] = round(source.capture_fps, 2)
    snap["source"] = "rtsp://<redacted>" if settings.source.startswith("rtsp") else settings.source
    with _extra_lock:
        snap["zones"] = dict(_extra["zones"])
        snap["occupancy"] = _extra["occupancy"]
        snap["capacity"] = _extra["capacity"]
        snap["entries"] = _extra["entries"]
        snap["exits"] = _extra["exits"]
        snap["net_flow"] = _extra["net"]
        snap["unique_visitors"] = _extra["unique_visitors"]
        snap["reid_map"] = _extra.get("reid_map", {})
        snap["privacy"] = _extra["privacy"]
    return JSONResponse(snap)


@app.get("/api/heatmap")
async def api_heatmap():
    return JSONResponse(heatmap.snapshot())


@app.get("/api/dwell")
async def api_dwell():
    return JSONResponse(dwell.snapshot())


@app.get("/api/zones")
async def api_zones_get():
    return JSONResponse({"zones": zones.snapshot()})


@app.post("/api/zones")
async def api_zones_set(request: Request):
    body = await request.json()
    zones.set_zones(body.get("zones", []))
    return JSONResponse({"ok": True, "zones": zones.snapshot()})


@app.get("/api/alerts")
async def api_alerts_get():
    return JSONResponse(alerts.snapshot_config())


@app.post("/api/alerts")
async def api_alerts_set(request: Request):
    body = await request.json()
    alerts.update_config(body)
    return JSONResponse({"ok": True})


@app.get("/api/entryexit")
async def api_entryexit():
    return JSONResponse(line_counter.snapshot())


@app.get("/api/snapshot")
async def api_snapshot():
    with _state_lock:
        jpg = _state.get("raw_jpeg")
    if jpg is None:
        return Response(status_code=503)
    return Response(content=jpg, media_type="image/jpeg")


@app.get("/api/footfall")
async def api_footfall(from_hour: int = 0, to_hour: int = 24, days: int = 7):
    from_hour = max(0, min(from_hour, 23))
    to_hour = max(0, min(to_hour, 24))
    return JSONResponse(store.footfall(from_hour, to_hour, max(1, min(days, 30))))


@app.get("/api/history")
async def api_history(hours: int = 24):
    return JSONResponse(store.history(hours=max(1, min(hours, 24 * 30))))


async def _mjpeg():
    last = -1
    header = b"Content-Type: image/jpeg\r\nContent-Length: "
    while True:
        with _state_lock:
            jpg, seq = _state["jpeg"], _state["seq"]
        if jpg is None or seq == last:
            await asyncio.sleep(0.05)
            continue
        last = seq
        yield b"--frame\r\n" + header + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"


@app.get("/video.mjpg")
async def video():
    return StreamingResponse(_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    try:
        while True:
            await sock.send_json(await _ws_payload())
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass


async def _ws_payload():
    snap = telemetry.snapshot()
    snap["capture_fps"] = round(source.capture_fps, 2)
    with _extra_lock:
        snap["zones"] = dict(_extra["zones"])
        snap["occupancy"] = _extra["occupancy"]
        snap["capacity"] = _extra["capacity"]
        snap["entries"] = _extra["entries"]
        snap["exits"] = _extra["exits"]
        snap["net_flow"] = _extra["net"]
    return snap


_MERAKI_CFG = Path(__file__).resolve().parent.parent / "data" / "meraki.json"


def _meraki_load_cfg():
    try:
        if _MERAKI_CFG.exists():
            return json.loads(_MERAKI_CFG.read_text())
    except Exception:
        pass
    return {}


def _meraki_save_cfg(cfg):
    try:
        _MERAKI_CFG.parent.mkdir(parents=True, exist_ok=True)
        _MERAKI_CFG.write_text(json.dumps(cfg))
    except Exception as e:
        print(f"[meraki] save cfg failed: {e}", flush=True)


def _meraki_request(api_key, path):
    url = "https://api.meraki.com/api/v1" + path
    req = urllib.request.Request(url, headers={"X-Cisco-Meraki-API-Key": api_key,
                                              "Accept": "application/json"})
    # honor Cisco TLS inspection if configured
    ctx = None
    try:
        import ssl
        ca = os.getenv("REQUESTS_CA_BUNDLE") or os.getenv("SSL_CERT_FILE")
        if ca:
            ctx = ssl.create_default_context(cafile=ca)
    except Exception:
        ctx = None
    with urllib.request.urlopen(req, timeout=30, context=ctx) as r:
        data = json.loads(r.read().decode())
        # pagination via Link header (best-effort) handled by caller
        return data, r.headers.get("Link")


def _meraki_sync(api_key):
    db = store.conn
    orgs = _meraki_request(api_key, "/organizations")[0]
    cur = db.cursor()
    for o in orgs:
        cur.execute("INSERT OR REPLACE INTO meraki_orgs(id,name,url) VALUES(?,?,?)",
                    (o.get("id"), o.get("name"), o.get("url")))
    db.commit()
    net_count = 0
    dev_count = 0
    for o in orgs:
        nets = _meraki_request(api_key, f"/organizations/{o['id']}/networks?perPage=1000")[0]
        for n in nets:
            cur.execute("INSERT OR REPLACE INTO meraki_networks(id,org_id,name,product_types,timezone) VALUES(?,?,?,?,?)",
                        (n.get("id"), o.get("id"), n.get("name"),
                         ",".join(n.get("productTypes") or []), n.get("timeZone")))
            net_count += 1
            try:
                devs = _meraki_request(api_key, f"/networks/{n['id']}/devices?perPage=1000")[0]
            except Exception as e:
                print(f"[meraki] devices fetch failed for {n.get('id')}: {e}", flush=True)
                devs = []
            for d in devs:
                cur.execute("INSERT OR REPLACE INTO meraki_devices(serial,network_id,name,model,mac,lan_ip,firmware) VALUES(?,?,?,?,?,?,?)",
                            (d.get("serial"), n.get("id"), d.get("name"), d.get("model"),
                             d.get("mac"), d.get("lanIp"), d.get("firmware")))
                dev_count += 1
    db.commit()
    return {"orgs": len(orgs), "networks": net_count, "devices": dev_count}


@app.get("/api/meraki/status")
async def api_meraki_status():
    cfg = _meraki_load_cfg()
    cur = store.conn.cursor()
    try:
        orgs = cur.execute("SELECT COUNT(*) FROM meraki_orgs").fetchone()[0]
        nets = cur.execute("SELECT COUNT(*) FROM meraki_networks").fetchone()[0]
        devs = cur.execute("SELECT COUNT(*) FROM meraki_devices").fetchone()[0]
    except Exception:
        orgs = nets = devs = 0
    return JSONResponse({"configured": bool(cfg.get("api_key")),
                        "last_sync": cfg.get("last_sync"),
                        "orgs": orgs, "networks": nets, "devices": devs})


@app.post("/api/meraki/config")
async def api_meraki_config(request: Request):
    body = await request.json()
    key = (body.get("api_key") or "").strip()
    cfg = _meraki_load_cfg()
    cfg["api_key"] = key
    _meraki_save_cfg(cfg)
    return JSONResponse({"ok": True})


@app.post("/api/meraki/sync")
async def api_meraki_sync():
    cfg = _meraki_load_cfg()
    key = cfg.get("api_key")
    if not key:
        return JSONResponse({"ok": False, "error": "no api key configured"}, status_code=400)
    try:
        res = _meraki_sync(key)
        cfg["last_sync"] = time.time()
        _meraki_save_cfg(cfg)
        return JSONResponse({"ok": True, **res})
    except Exception as e:
        print(f"[meraki] sync failed: {e}", flush=True)
        return JSONResponse({"ok": False, "error": str(e)}, status_code=500)


@app.get("/api/status")
async def api_status():
    return JSONResponse({
        "model": settings.model,
        "device": settings.device,
        "detector": "process" if process_detector is not None else "in-process",
        "process_alive": bool(process_detector.alive()) if process_detector is not None else None,
        "frames_processed": telemetry.snapshot().get("frames_processed", 0),
        "inference_ms": telemetry.snapshot().get("inference_ms", 0),
        "capture_fps": round(source.capture_fps, 2),
        "privacy": settings.privacy,
        "capacity": settings.capacity,
        "uptime_s": telemetry.snapshot().get("uptime_s", 0),
        "schema_version": getattr(store, "_schema_version", None),
    })


import csv as _csv
import io as _io


@app.get("/api/export/history.csv")
async def api_export_history(hours: int = 24):
    hours = max(1, min(hours, 24 * 30))
    data = store.history(hours=hours)
    buf = _io.StringIO()
    w = _csv.writer(buf)
    w.writerow(["hour_ts", "class", "count"])
    for cls, series in (data.get("per_class") or {}).items():
        for pt in series:
            w.writerow([pt.get("ts"), cls, pt.get("n")])
    w.writerow([])
    w.writerow(["hour_ts", "unique_tracks"])
    for pt in (data.get("unique_tracks_per_hour") or []):
        w.writerow([pt.get("ts"), pt.get("n")])
    return Response(content=buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=history.csv"})


@app.get("/api/export/footfall.csv")
async def api_export_footfall(from_hour: int = 0, to_hour: int = 24, days: int = 7):
    data = store.footfall(from_hour, to_hour, max(1, min(days, 30)))
    buf = _io.StringIO()
    w = _csv.writer(buf)
    w.writerow(["cell_y", "cell_x", "count"])
    for y, row in enumerate(data.get("cells") or []):
        for x, v in enumerate(row):
            w.writerow([y, x, v])
    w.writerow([])
    w.writerow(["hour", "count"])
    for pt in (data.get("per_hour") or []):
        w.writerow([pt.get("h"), pt.get("n")])
    return Response(content=buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=footfall.csv"})



def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
