import streamlit as st

from config.settings import AppConfig
from core.pipeline import ANPRPipeline
from ui.components.image_tab import ImageTab
from ui.components.sidebar import Sidebar
from ui.components.video_tab import VideoTab
from ui.components.webcam_tab import WebcamTab


@st.cache_resource(show_spinner="Loading models (first run only)...")
def _build_pipeline() -> ANPRPipeline:
    return ANPRPipeline(model_path="yolov8n.pt", gpu=False)


def main() -> None:
    st.set_page_config(page_title="Indian ANPR", page_icon="🚗", layout="wide")
    st.title("Indian Vehicle Number Plate Recognition")
    st.caption("YOLOv8 vehicle detection + EasyOCR CRAFT + Multi-frame voting")

    config: AppConfig = Sidebar().render()
    pipeline: ANPRPipeline = _build_pipeline()

    tab_video, tab_webcam, tab_image = st.tabs(["Upload Video", "Live Webcam", "Single Image"])

    with tab_video:
        VideoTab(pipeline).render(config)
    with tab_webcam:
        WebcamTab(pipeline).render(config)
    with tab_image:
        ImageTab(pipeline).render(config)
