import streamlit as st
from config.settings import AppConfig


class Sidebar:
    def render(self) -> AppConfig:
        with st.sidebar:
            st.header("Settings")
            detection_conf = st.slider(
                "Vehicle detection confidence", 0.1, 0.9, 0.3, 0.05
            )
            upscale = st.slider(
                "Upscale factor (higher = better for small plates)", 1, 5, 3
            )
            frame_skip = st.slider(
                "Process every N frames", 1, 10, 2,
                help="Lower = more plates found, slower",
            )
            min_votes = st.slider(
                "Min votes to confirm a plate", 1, 8, 2,
                help="Lower = confirms plates seen fewer times",
            )
            st.divider()
            st.markdown("""
            **Pipeline:**
            1. YOLOv8n → vehicle regions
            2. Upscale ROI (helps with small video)
            3. EasyOCR CRAFT → text detection + OCR
            4. Indian format validation + char correction
            5. Multi-frame voting → final confirmed plates
            """)

        return AppConfig(
            detection_conf=detection_conf,
            upscale=upscale,
            frame_skip=frame_skip,
            min_votes=min_votes,
        )
