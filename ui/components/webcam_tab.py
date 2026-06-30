import os

import cv2
import streamlit as st

from config.settings import AppConfig
from core.pipeline import ANPRPipeline


class WebcamTab:
    def __init__(self, pipeline: ANPRPipeline):
        self._pipeline = pipeline

    def render(self, config: AppConfig) -> None:
        st.info("Webcam streams plate readings in real-time.")
        col_a, col_b = st.columns([2, 1])
        with col_a:
            cam_ph = st.empty()
        with col_b:
            cam_plates = st.empty()

        if not st.button("Start Webcam"):
            return

        os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"
        cap = cv2.VideoCapture(0)
        tracker = self._pipeline.create_tracker(config)
        frame_idx = 0
        stop = st.button("Stop Webcam")

        while not stop:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % config.frame_skip != 0:
                continue

            annotated, _ = self._pipeline.process_frame(frame, tracker, config)
            cam_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

            with cam_plates.container():
                for c in tracker.get_confirmed_plates(min_votes=config.min_votes):
                    st.success(f"**{c.plate}** ({c.confidence:.0%})")

        cap.release()
