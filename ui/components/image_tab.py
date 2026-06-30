import cv2
import numpy as np
import streamlit as st

from config.settings import AppConfig
from core.pipeline import ANPRPipeline


class ImageTab:
    def __init__(self, pipeline: ANPRPipeline):
        self._pipeline = pipeline

    def render(self, config: AppConfig) -> None:
        img_file = st.file_uploader(
            "Upload image", type=["jpg", "jpeg", "png"], key="img"
        )
        if not img_file:
            return

        data = np.frombuffer(img_file.read(), np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)

        with st.spinner("Detecting..."):
            annotated, plates = self._pipeline.process_image(frame, config)

        c1, c2 = st.columns(2)
        with c1:
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                     caption="Original", use_container_width=True)
        with c2:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                     caption="Detected", use_container_width=True)

        if plates:
            for p in plates:
                if p.text:
                    st.success(f"**{p.text}** — OCR conf: {p.text_conf:.0%}")
        else:
            st.warning(
                "No plates found. Try lowering detection confidence or increasing upscale."
            )
