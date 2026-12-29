import os, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (quantize_static, CalibrationDataReader,
                                      CalibrationMethod, QuantFormat, QuantType)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import non_max_suppression, scale_boxes

VIDEO, IMG, SCALE, CONF, MAX_FRAMES = "video.mp4", 640, 0.5, 0.25, 300
N_CALIB = 100

yolo = YOLO("yolov8n.pt")
det = yolo.model.float().eval()

class CompressedYOLO(nn.Module):
    def __init__(self, det, scale):
        super().__init__()
        self.det, self.scale = det, scale
    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        y = self.det(x)
        return y[0] if isinstance(y, (list, tuple)) else y

model = CompressedYOLO(det, SCALE).eval()
dummy = torch.zeros(1, 3, IMG, IMG)
with torch.no_grad():
    print("Выход обёртки:", model(dummy).shape)
torch.onnx.export(model, dummy, "yolo_compressed.onnx",
                  input_names=["images"], output_names=["output"], opset_version=13)

lb = LetterBox((IMG, IMG), auto=False)
def preprocess(frame):
    im = lb(image=frame)
    x = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255
    return x[None]

class VideoCalib(CalibrationDataReader):
    def __init__(self, path, n):
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n
        self.items = []
        # калибровка только на кадрах, которые НЕ участвуют в сравнении (после MAX_FRAMES)
        assert total > MAX_FRAMES, "нужны кадры после MAX_FRAMES для калибровки"
        for i in np.linspace(MAX_FRAMES, total - 1, n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if ok: self.items.append({"images": preprocess(fr)})
        cap.release()
        self.it = iter(self.items)
    def get_next(self):
        return next(self.it, None)

quant_pre_process("yolo_compressed.onnx", "yolo_compressed_prep.onnx")

# Смешанная точность: чувствительный головок Detect (model.22) оставляем в fp32.
# Его финальный Concat смешивает регрессию (большие значения) и class-score (0..1);
# общий uint8-масштаб уничтожает class-score -> обвал детекций.
g = onnx.load("yolo_compressed_prep.onnx").graph
head = [n.name for n in g.node if "model.22" in n.name]
print(f"Узлов головка Detect, оставляем fp32: {len(head)}")

quantize_static("yolo_compressed_prep.onnx", "yolo_compressed_int8.onnx",
                VideoCalib(VIDEO, N_CALIB),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
                reduce_range=True,   # CPU без VNNI: без этого U8S8 насыщается
                nodes_to_exclude=head)
print("Статическое INT8 (backbone int8, head fp32): yolo_compressed_int8.onnx")

base_path = yolo.export(format="onnx", imgsz=IMG)
def session(p): return ort.InferenceSession(p, providers=["CPUExecutionProvider"])
S = {"baseline 640 (fp32)":   (session(base_path), 1.0),
     "compressed 320 (fp32)": (session("yolo_compressed.onnx"), SCALE),
     "compressed 320 (int8)": (session("yolo_compressed_int8.onnx"), SCALE)}

def postprocess(out, orig_shape, scale):
    d = non_max_suppression(torch.from_numpy(out), conf_thres=CONF, iou_thres=0.45)[0]
    if len(d):
        d[:, :4] /= scale
        d[:, :4] = scale_boxes((IMG, IMG), d[:, :4], orig_shape)
    return d

def draw(frame, dets):
    for x1, y1, x2, y2, c, k in dets.numpy():
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, (0, 200, 0), 2)
        cv2.putText(frame, f"{yolo.names[int(k)]} {c:.2f}", (p1[0], max(0, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
    return frame

cap = cv2.VideoCapture(VIDEO); assert cap.isOpened()
fps = cap.get(cv2.CAP_PROP_FPS) or 25
W, H = int(cap.get(3)), int(cap.get(4))
writer = cv2.VideoWriter("out_int8.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
times = {k: [] for k in S}; boxes = {k: 0 for k in S}; n = 0
while n < MAX_FRAMES:
    ok, frame = cap.read()
    if not ok: break
    x = preprocess(frame)
    for k, (sess, sc) in S.items():
        t = time.perf_counter()
        out = sess.run(None, {"images": x})[0]
        d = postprocess(out, frame.shape[:2], sc)
        times[k].append(time.perf_counter() - t); boxes[k] += len(d)
        if n == 0:
            cv2.imwrite(f"frame_{k.split()[0]}_{k.split()[-1].strip('()')}.jpg", draw(frame.copy(), d))
        if k.endswith("(int8)"): writer.write(draw(frame, d))
    n += 1
cap.release(); writer.release()

paths = {"baseline 640 (fp32)": base_path,
         "compressed 320 (fp32)": "yolo_compressed.onnx",
         "compressed 320 (int8)": "yolo_compressed_int8.onnx"}
print(f"\nКадров: {n}")
print(f"{'Модель':28s} {'мс/кадр':>9s} {'FPS':>7s} {'боксов':>7s} {'размер, МБ':>10s}")
for k in S:
    ms = 1000 * np.mean(times[k])
    print(f"{k:28s} {ms:9.1f} {1000/ms:7.1f} {boxes[k]:7d} {os.path.getsize(paths[k])/1e6:10.1f}")
