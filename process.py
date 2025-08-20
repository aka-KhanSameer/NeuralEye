"""
NeuralEye – video‑analysis module
Runs YOLOv5 on an uploaded video and writes an annotated copy.
Returns a dict mapping each detected animal class to a list of HH:MM:SS
timestamps where that class appeared.
"""

import cv2
import torch
from datetime import timedelta
from pathlib import Path

# ---------- load YOLOv5 once (weights come from the local yolov5 repo you cloned)
#   - yolov5s is the small, general‑purpose model shipped with the repo
#   - source='local' tells torch.hub to look in ./yolov5 instead of downloading
model = torch.hub.load("yolov5", "yolov5s", source="local")  # first call may take a few sec


def _sec_to_hms(seconds: int) -> str:
    """Convert plain seconds → HH:MM:SS string."""
    return str(timedelta(seconds=int(seconds)))


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    skip_rate: int = 5,
) -> dict[str, list[str]]:
    """
    Parameters
    ----------
    input_path : str | Path
        Path to the uploaded video.
    output_path : str | Path
        Path where the annotated video will be written.
    skip_rate : int
        Process every N‑th frame (>=1). 1 = analyse every single frame.

    Returns
    -------
    dict {animal_name: [timestamp, …]}
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- open video
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30  # fallback to 30 if fps not reported
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    detections: dict[str, set[str]] = {}
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # --- run model on every N‑th frame
        if frame_idx % skip_rate == 0:
            results = model(frame, size=640)  # inference
            names = results.names  # class‑index → label mapping

            # collect animal labels + timestamps
            for *box, conf, cls in results.xyxy[0]:
                label = names[int(cls)]
                timestamp = _sec_to_hms(frame_idx / fps)
                detections.setdefault(label, set()).add(timestamp)

            # annotate the frame
            # annotated = results.render()[0]
            # writer.write(annotated)  
            results.render() # BGR numpy array
            writer.write(results.ims[0])  # write the annotated frame
            
        else:
            # write the original frame (un‑annotated) so video length ≈ original
            writer.write(frame)

        frame_idx += 1

    cap.release()
    writer.release()

    # convert timestamp sets → sorted lists so Streamlit can JSON‑serialise them
    return {k: sorted(v) for k, v in detections.items()}
