import os
import cv2
import torch
import base64
import uvicorn
import tempfile
from pathlib import Path
from ultralytics import YOLO
from fastapi.responses import JSONResponse
from fastapi import FastAPI, UploadFile, File, HTTPException



# ── Пути ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "TrafficViolationDetector.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(
    title="Traffic Violation Detector",
    description="YOLOv8 — детекция нарушений на видео",
    version="1.0.0"
)

model = YOLO(MODEL_PATH)


# ── Эндпоинты ──────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "model": str(MODEL_PATH)}


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    if not file.filename.endswith((".mp4", ".avi", ".mov", ".mkv")):
        raise HTTPException(status_code=400, detail="Только видео файлы: mp4, avi, mov, mkv")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Не удалось открыть видео")

        all_detections = []
        preview_frame_b64 = None
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % 10 == 0:
                results = model(frame, conf=0.25, iou=0.45, verbose=False)[0]

                frame_detections = []
                for box in results.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = round(float(box.conf[0]), 3)
                    cls_id = int(box.cls[0])
                    cls_name = model.names[cls_id]

                    frame_detections.append({
                        "class": cls_name,
                        "confidence": conf,
                        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
                    })

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"{cls_name} {conf}",
                        (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2
                    )

                if frame_detections:
                    all_detections.append({
                        "frame": frame_idx,
                        "detections": frame_detections
                    })

                if preview_frame_b64 is None and frame_detections:
                    _, buffer = cv2.imencode(".jpg", frame)
                    preview_frame_b64 = base64.b64encode(buffer).decode("utf-8")

            frame_idx += 1

        cap.release()

        return JSONResponse(content={
            "status": "success",
            "filename": file.filename,
            "total_frames_processed": frame_idx // 10,
            "frames_with_detections": len(all_detections),
            "detections": all_detections,
            "preview_frame_base64": preview_frame_b64
        })

    finally:
        os.remove(tmp_path)



# ── Запуск ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


# ── Streamlit ──────────────────────────────────────────────────────────────────
# import streamlit as st
#
# st.title("Traffic Violation Detector")
# st.text("Загрузите видео (.mp4, .avi, .mov, .mkv) для детекции нарушений")
#
# file = st.file_uploader("Загрузить видео", type=["mp4", "avi", "mov", "mkv"])
#
# if not file:
#     st.warning("Загрузите видео файл")
# else:
#     st.video(file)
#     if st.button("Детектировать"):
#         try:
#             with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
#                 tmp.write(file.read())
#                 tmp_path = tmp.name
#
#             cap = cv2.VideoCapture(tmp_path)
#             all_detections = []
#             preview_frame = None
#             frame_idx = 0
#
#             while True:
#                 ret, frame = cap.read()
#                 if not ret:
#                     break
#
#                 if frame_idx % 10 == 0:
#                     results = model(frame, conf=0.25, iou=0.45, verbose=False)[0]
#
#                     for box in results.boxes:
#                         x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
#                         conf = round(float(box.conf[0]), 3)
#                         cls_id = int(box.cls[0])
#                         cls_name = model.names[cls_id]
#
#                         all_detections.append({
#                             "frame": frame_idx,
#                             "class": cls_name,
#                             "confidence": conf,
#                             "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
#                         })
#
#                         cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
#                         cv2.putText(
#                             frame,
#                             f"{cls_name} {conf}",
#                             (x1, y1 - 8),
#                             cv2.FONT_HERSHEY_SIMPLEX,
#                             0.6, (0, 255, 0), 2
#                         )
#
#                     if preview_frame is None and all_detections:
#                         preview_frame = frame
#
#                 frame_idx += 1
#
#             cap.release()
#             os.remove(tmp_path)
#
#             st.success(f"Обработано кадров: {frame_idx // 10} | Обнаружений: {len(all_detections)}")
#
#             if preview_frame is not None:
#                 st.image(
#                     cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB),
#                     caption="Первый кадр с детекцией"
#                 )
#
#             if all_detections:
#                 st.subheader("Детекции")
#                 st.json(all_detections[:20])  # первые 20 для читаемости
#             else:
#                 st.info("Нарушений не обнаружено")
#
#         except Exception as e:
#             st.error(f"Ошибка: {e}")




