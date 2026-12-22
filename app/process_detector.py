"""Optional multiprocessing detector: runs YOLO in a separate process to avoid
the GIL. Degrades to in-process Detector if disabled or on failure.
"""
import multiprocessing as mp
import threading
import time
import numpy as np


def _worker(model_path, conf, imgsz, device, classes, tracker, in_q, out_q):
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        names = model.names
        wanted = {c.strip() for c in classes.split(",") if c.strip()}
        class_ids = [i for i, n in names.items() if n in wanted] or None
    except Exception as e:
        try:
            out_q.put(("err", str(e)))
        except Exception:
            pass
        return
    try:
        out_q.put(("ready",))
    except Exception:
        pass
    while True:
        try:
            item = in_q.get()
        except Exception:
            break
        if item is None:
            break
        seq, frame, eff_imgsz = item
        t0 = time.time()
        try:
            res = model.track(
                frame, persist=True, conf=conf, iou=0.5, imgsz=eff_imgsz,
                device=device, tracker=tracker, verbose=False,
                classes=class_ids,
            )[0]
            boxes = res.boxes
            n = len(boxes)
            ids = boxes.id.int().tolist() if boxes.id is not None else [None] * n
            dets = []
            for i in range(n):
                dets.append({
                    "id": ids[i],
                    "class": names[int(boxes.cls[i])],
                    "conf": round(float(boxes.conf[i]), 3),
                    "xyxy": [round(float(v), 1) for v in boxes.xyxy[i]],
                })
            annotated = res.plot()
            ms = (time.time() - t0) * 1000
            out_q.put((seq, dets, annotated, ms))
        except Exception as e:
            try:
                out_q.put((seq, [], None, 0.0, str(e)))
            except Exception:
                pass


class ProcessDetector:
    def __init__(self, model_path, conf, imgsz, device, classes="", tracker="bytetrack.yaml",
                 ready_timeout: float = 60.0):
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz if imgsz and imgsz > 0 else 640
        self.device = device
        self.classes = classes
        self.tracker = tracker
        self.in_q = mp.Queue(maxsize=2)
        self.out_q = mp.Queue(maxsize=2)
        ctx = mp.get_context("spawn")
        self.proc = ctx.Process(target=_worker,
                                args=(model_path, conf, self.imgsz, device, classes, tracker,
                                      self.in_q, self.out_q),
                                daemon=True)
        self.proc.start()
        self._ready = False
        self._seq = 0
        self._seq_lock = threading.Lock()
        deadline = time.time() + ready_timeout
        while time.time() < deadline:
            try:
                item = self.out_q.get(timeout=1)
            except Exception:
                if not self.proc.is_alive():
                    break
                continue
            if not isinstance(item, tuple) or not item:
                continue
            if item[0] == "ready":
                self._ready = True
                break
            if item[0] == "err":
                raise RuntimeError(item[1] if len(item) > 1 else "detector failed to start")
        if not self._ready:
            self.close()
            raise RuntimeError("detector process failed to become ready")

    def alive(self) -> bool:
        return bool(self._ready and self.proc.is_alive())

    def infer(self, frame, eff_imgsz=None):
        if not self.alive():
            return [], None, 0.0
        if eff_imgsz is None or not eff_imgsz or eff_imgsz <= 0:
            eff_imgsz = self.imgsz
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        try:
            self.in_q.put((seq, frame, eff_imgsz), timeout=1)
        except Exception:
            return [], None, 0.0
        deadline = time.time() + 8
        while time.time() < deadline:
            try:
                item = self.out_q.get(timeout=1)
            except Exception:
                if not self.proc.is_alive():
                    return [], None, 0.0
                continue
            if not isinstance(item, tuple) or not item:
                continue
            if item[0] == "ready":
                continue
            if item[0] == "err":
                raise RuntimeError(item[1] if len(item) > 1 else "detector error")
            if item[0] == seq:
                # (seq, dets, annotated, ms) or (seq, dets, annotated, ms, err)
                dets = item[1] if len(item) > 1 else []
                annotated = item[2] if len(item) > 2 else None
                ms = item[3] if len(item) > 3 else 0.0
                return dets, annotated, ms
            # stale result for a previous seq; drop
        return [], None, 0.0

    def close(self):
        try:
            self.in_q.put(None, timeout=1)
        except Exception:
            pass
        try:
            self.proc.join(timeout=1.5)
        except Exception:
            pass
        if self.proc.is_alive():
            try:
                self.proc.terminate()
            except Exception:
                pass
        for q in (self.in_q, self.out_q):
            try:
                q.cancel_join_thread()
                q.close()
            except Exception:
                pass
