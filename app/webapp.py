"""FastAPI webapp: MJPEG annotated stream + live telemetry (WebSocket + REST).

Run:  RVA_SOURCE=rtsp://... python -m app.webapp   (or RVA_SOURCE=demo)
"""
import asyncio
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import (HTMLResponse, JSONResponse, Response,
                               StreamingResponse)

from .config import load_settings
from .detector import Detector
from .dwell import DwellTracker
from .heatmap import GRID_H, GRID_W, Heatmap, cell_index
from .ingest import FrameSource
from .store import Store
from .telemetry import Telemetry

settings = load_settings()
source = FrameSource(settings)
detector = Detector(settings.model, settings.conf, settings.imgsz, settings.device,
                    settings.classes)
telemetry = Telemetry()
store = Store()
heatmap = Heatmap()
dwell = DwellTracker()

_state_lock = threading.Lock()
_state = {"jpeg": None, "seq": 0, "raw_jpeg": None}


def _pipeline():
    """Grabs the freshest frame, infers, publishes annotated JPEG + telemetry."""
    last_seq = -1
    minute_buf = {}  # cell_idx -> person hits this minute (flushed to store)
    cur_minute = int(time.time() // 60)
    last_snap = 0.0
    while True:
        frame, seq = source.latest()
        if frame is None or seq == last_seq:
            time.sleep(0.01)
            continue
        last_seq = seq
        t0 = time.time()
        dets, annotated = detector.infer(frame)
        ms = (time.time() - t0) * 1000
        ok, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        telemetry.update(dets, ms)
        store.record(dets)
        heatmap.update(dets, frame.shape)
        dwell_events = dwell.update(dets, frame.shape)
        for d in dets:  # seconds-in-spot label next to each tracked person
            if d["id"] in dwell_events:
                x1, y1 = int(d["xyxy"][0]), int(d["xyxy"][1])
                cv2.putText(annotated, f"{dwell_events[d['id']]:.0f}s",
                            (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 255), 2)
        # per-minute per-cell person counts -> SQLite (time-filtered footfall)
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
        # throttled raw-frame snapshot for the static footfall background
        if time.time() - last_snap > 10.0:
            ok2, raw = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok2:
                with _state_lock:
                    _state["raw_jpeg"] = raw.tobytes()
            last_snap = time.time()
        if ok:
            with _state_lock:
                _state["jpeg"], _state["seq"] = jpg.tobytes(), seq


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_pipeline, daemon=True, name="pipeline").start()
    source.start()
    store.start()
    yield


app = FastAPI(title="retail-video-analysis", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index():
    return Path(__file__).with_name("static").joinpath("index.html").read_text()


@app.get("/api/telemetry")
async def api_telemetry():
    snap = telemetry.snapshot()
    snap["capture_fps"] = round(source.capture_fps, 2)
    snap["source"] = "rtsp://<redacted>" if settings.source.startswith("rtsp") else settings.source
    return JSONResponse(snap)


@app.get("/api/heatmap")
async def api_heatmap():
    return JSONResponse(heatmap.snapshot())


@app.get("/api/dwell")
async def api_dwell():
    return JSONResponse(dwell.snapshot())


@app.get("/api/snapshot")
async def api_snapshot():
    """Latest raw camera frame as JPEG (static background for footfall panel)."""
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
            await sock.send_json(telemetry.snapshot())
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
