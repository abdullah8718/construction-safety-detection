
import streamlit as st
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from PIL import Image
import numpy as np
import io

st.set_page_config(
    page_title="Construction Safety Detection",
    page_icon="🏗️",
    layout="wide"
)

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="abdullah8718/construction-safety-yolov8",
        filename="best.pt"
    )
    return YOLO(model_path)

model = load_model()

st.title("🏗️ Construction Site Safety Detection")
st.write(
    "AI-powered detection of construction workers, "
    "PPE and construction-site objects."
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload construction-site image",
    type=["jpg", "jpeg", "png"]
)

confidence = st.slider(
    "Detection Confidence",
    0.1, 0.9, 0.25, 0.05
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    if st.button("Detect Safety Objects"):

        with st.spinner("Analyzing image..."):

            results = model.predict(
                source=np.array(image),
                conf=confidence,
                imgsz=640
            )

            result = results[0]

            annotated = result.plot()[:, :, ::-1]

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Image")
                st.image(image, use_container_width=True)

            with col2:
                st.subheader("Detection Results")
                st.image(annotated, use_container_width=True)

            st.subheader("Detected Objects")

            if len(result.boxes) > 0:

                for box in result.boxes:
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    score = float(box.conf[0])

                    st.write(
                        f"**{class_name}** — {score:.2%}"
                    )

                buffer = io.BytesIO()
                Image.fromarray(annotated).save(buffer, format="PNG")

                st.download_button(
                    "Download Detection Image",
                    buffer.getvalue(),
                    "construction_safety_result.png",
                    "image/png"
                )

            else:
                st.warning("No objects detected.")
