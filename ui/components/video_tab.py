import tempfile

import cv2
import streamlit as st

from config.settings import AppConfig
from core.pipeline import ANPRPipeline


class VideoTab:
    def __init__(self, pipeline: ANPRPipeline):
        self._pipeline = pipeline

    def render(self, config: AppConfig) -> None:
        uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
        if not uploaded:
            return

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as f:
            f.write(uploaded.read())
            tmp_path = f.name

        cap = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        st.info(f"{total} frames @ {fps:.0f} fps  |  {w}×{h} px")

        col1, col2 = st.columns([2, 1])
        with col1:
            vid_ph = st.empty()
        with col2:
            st.subheader("Live detections")
            live_ph = st.empty()
            st.subheader("Confirmed plates")
            conf_ph = st.empty()

        prog = st.progress(0)
        stop_btn = st.button("Stop")

        tracker = self._pipeline.create_tracker(config)
        all_confirmed: dict[str, dict] = {}
        frame_idx = 0

        while cap.isOpened() and not stop_btn:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            prog.progress(min(frame_idx / total, 1.0))

            if frame_idx % config.frame_skip != 0:
                continue

            annotated, plates = self._pipeline.process_frame(frame, tracker, config)

            display_w = min(w * 2, 640)
            display_h = min(h * 2, int(640 * h / w))
            display = cv2.resize(annotated, (display_w, display_h))
            vid_ph.image(cv2.cvtColor(display, cv2.COLOR_BGR2RGB), use_container_width=True)

            with live_ph.container():
                for p in plates:
                    if p.text and p.text_conf > config.text_conf_display_min:
                        color = "green" if p.text_conf > 0.55 else "orange"
                        st.markdown(f":{color}[**{p.text}**] `{p.text_conf:.0%}`")

            for c in tracker.get_confirmed_plates(min_votes=config.min_votes):
                all_confirmed[c.plate] = {"votes": c.votes, "confidence": c.confidence}

            with conf_ph.container():
                for plate, data in sorted(all_confirmed.items(), key=lambda x: -x[1]["votes"]):
                    st.success(f"**{plate}** — {data['votes']} votes ({data['confidence']:.0%})")

        cap.release()
        prog.progress(1.0)
        st.success(f"Done! Found {len(all_confirmed)} unique plates.")
        self._render_summary(all_confirmed)

    @staticmethod
    def _render_summary(all_confirmed: dict[str, dict]) -> None:
        if not all_confirmed:
            return
        st.subheader("All confirmed plates")
        cols = st.columns(4)
        for i, (plate, data) in enumerate(
            sorted(all_confirmed.items(), key=lambda x: -x[1]["votes"])
        ):
            with cols[i % 4]:
                st.metric(plate, f"{data['votes']} votes", f"{data['confidence']:.0%} conf")
