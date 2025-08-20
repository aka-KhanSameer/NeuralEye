"""
NeuralEye – Streamlit front‑end
Run with:  streamlit run app.py
"""

import os
import io
import uuid
import wikipedia
import streamlit as st
from clear_temp import clear_temp_folders
from pathlib import Path

from process import process_video

# ---------- folders -----------------------------------------------------------------
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------- Streamlit page config ---------------------------------------------------
st.set_page_config(page_title="NeuralEye", layout="centered", page_icon="🦁")
st.title("NeuralEye — Endangered Wildlife Monitoring System")
st.markdown(
    "Upload a wildlife video, choose how densely to sample frames, "
    "and NeuralEye will detect animals, mark when they appear, "
    "show you an annotated copy of the video, and pull live facts from Wikipedia."
)

# ---------- Optional: Clear folders button ------------------------------------------
if st.button("Clear Uploads & Outputs"):
    clear_temp_folders()
    st.success("Uploads and outputs folders cleared successfully.")

# ---------- UI controls -------------------------------------------------------------
skip_rate = st.slider(
    "Process every N‑th frame",
    min_value=1,
    max_value=15,
    value=5,
    help="Lower = slower but more accurate; higher = faster but may miss quick appearances.",
)

uploaded_file = st.file_uploader(
    "Choose a video file",
    type=("mp4", "avi", "mov", "mkv"),
    accept_multiple_files=False,
)

# ---------- main workflow -----------------------------------------------------------
if uploaded_file is not None:
    # ----- save upload to disk -------------------------------------------------------
    uid = uuid.uuid4().hex
    in_path = UPLOAD_DIR / f"{uid}_{uploaded_file.name}"
    out_path = OUTPUT_DIR / f"{uid}_annotated.mp4"

    with open(in_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # preview original video
    st.video(str(in_path))

    # ----- run processing ------------------------------------------------------------
    with st.spinner("Running YOLOv5 … this can take a bit for long videos ⏳"):
        detections = process_video(in_path, out_path, skip_rate=skip_rate)

    st.success("Done!")

    # show annotated video
    st.subheader("🎞️ Annotated video")
    if out_path.exists() and out_path.stat().st_size > 0:
        with open(out_path, "rb") as f:
            video_bytes = f.read()
            st.video(io.BytesIO(video_bytes))
    else:
        st.error("Annotated video could not be generated. Please try again.")



    # ----- show results table --------------------------------------------------------
    st.subheader("Detected animals & timestamps")
    if detections:
        for animal, times in detections.items():
            st.markdown(f"### 🐾 {animal.capitalize()}")
            st.markdown(f"**Timestamps:** {', '.join(times)}")

            # pull Wikipedia summary
            try:
                summary = wikipedia.summary(animal, sentences=2, auto_suggest=False)
                st.info(summary)
            except Exception:
                st.warning("No short Wikipedia summary found.")
    else:
        st.info("No animals were detected with the current settings. "
                "Try lowering the 'Process every N‑th frame' value or another video.")
        
    

