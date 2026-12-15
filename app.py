
import streamlit as st
from PIL import Image
import os
import time

st.set_page_config(
    page_title="EcoRoad-EV",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 EcoRoad-EV")
st.subheader("Green AI for Smarter Roads and Sustainable EV Travel")

st.markdown("""
Assess road conditions using Computer Vision and explore
energy-aware EV travel estimates.
""")

tab1, tab2, tab3, tab4 = st.tabs([
    "🛣️ Road Detection",
    "⚡ EV Energy",
    "🌍 Route Comparison",
    "📊 Green AI"
])

with tab1:
    st.header("Road Damage Detection")
    uploaded_file = st.file_uploader(
        "Upload a road image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Road Image",
                 use_container_width=True)

        model_path = "models/best.pt"

        if os.path.exists(model_path):
            from ultralytics import YOLO

            if "road_model" not in st.session_state:
                st.session_state.road_model = YOLO(model_path)

            if st.button("Detect Road Damage"):
                start = time.time()

                results = st.session_state.road_model.predict(
                    image, conf=0.10, verbose=False
                )

                elapsed = time.time() - start

                st.image(
                    results[0].plot(),
                    caption="Detection Results",
                    use_container_width=True
                )

                st.metric("Inference Time", f"{elapsed:.3f} seconds")

                if results[0].boxes is not None:
                    for box in results[0].boxes:
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        class_name = st.session_state.road_model.names[class_id]

                        st.write(
                            f"**{class_name}** — "
                            f"{confidence * 100:.1f}% confidence"
                        )
        else:
            st.info("The trained YOLO model will be connected here.")

with tab2:
    st.header("EV Energy Prediction")
    st.info("The EV energy prediction model will be integrated here.")
    distance = st.number_input(
        "Trip distance (km)", min_value=1.0, value=20.0
    )
    st.write(f"Selected trip distance: {distance} km")

with tab3:
    st.header("Energy-Aware Route Comparison")
    st.info(
        "Route comparison will be integrated using clearly labelled "
        "demonstration scenarios until real route data is connected."
    )

with tab4:
    st.header("Green AI Dashboard")
    st.write("Model and computational efficiency measurements")
    st.metric("Road Detection Model", "YOLO11n")
    st.metric("Parameters", "2.6 million")
    st.metric("Computational Complexity", "6.4 GFLOPs")
    st.caption(
        "These are the model architecture measurements. "
        "Runtime energy and carbon measurements will be added separately."
    )

st.divider()
st.caption("EcoRoad-EV | Green AI Capstone Project")
