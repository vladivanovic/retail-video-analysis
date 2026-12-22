"""YOLO26 wrapper: tracking inference + annotated rendering."""
import numpy as np
from ultralytics import YOLO


class Detector:
    def __init__(self, model_path: str, conf: float, imgsz: int, device: str,
                 classes: str = "", tracker: str = "bytetrack.yaml"):
        self.model = YOLO(model_path)
        self.names = self.model.names
        self.conf = conf
        self.imgsz = imgsz if imgsz and imgsz > 0 else 640
        self.device = device
        self.tracker = tracker or "bytetrack.yaml"
        raw = (classes or "").strip() or "person"
        wanted = {c.strip() for c in raw.split(",") if c.strip()} or {"person"}
        self.class_ids = [i for i, n in self.names.items() if n in wanted]
        # hard-person: if YOLO build has no person id (unlikely), fall back to None
        if not self.class_ids:
            # try to find person id explicitly
            for k,v in self.names.items():
                if v=="person":
                    self.class_ids=[k]; break
        if not self.class_ids:
            self.class_ids=None
            print("[detector] WARNING: no person class found", flush=True)
        else:
            print(f"[detector] filtering to {wanted} -> ids {self.class_ids}", flush=True)

    def infer(self, frame: np.ndarray, imgsz: int = None):
        sz = imgsz if imgsz and imgsz > 0 else self.imgsz
        res = self.model.track(
            frame, persist=True, conf=self.conf, iou=0.5, imgsz=sz,
            device=self.device, tracker=self.tracker, verbose=False,
            classes=self.class_ids,
        )[0]
        boxes = res.boxes
        n = len(boxes)
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * n
        dets = []
        for i in range(n):
            dets.append({
                "id": ids[i],
                "class": self.names[int(boxes.cls[i])],
                "conf": round(float(boxes.conf[i]), 3),
                "xyxy": [round(float(v), 1) for v in boxes.xyxy[i]],
            })
        return dets, res.plot()
