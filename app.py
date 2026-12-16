
import os
import time
import urllib.request

import joblib
import pandas as pd
import streamlit as st
from PIL import Image


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="EcoRoad-EV",
    page_icon="🌱",
    layout="wide"
)


# ==================================================
# 2. PROFESSIONAL HOMEPAGE
# ==================================================

st.markdown("""
<style>
.hero {
    background: linear-gradient(120deg, #103c2c, #16734b);
    padding: 35px 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 22px;
}
.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 8px;
}
.hero p {
    color: #e1f5e9;
    font-size: 17px;
}
.hero-tag {
    display: inline-block;
    background: #d8f3dc;
    color: #14532d;
    padding: 6px 13px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: bold;
    margin-bottom: 12px;
}
</style>

<div class="hero">
    <div class="hero-tag">🌱 GREEN AI CAPSTONE PROJECT</div>
    <h1>EcoRoad-EV</h1>
    <p><b>Smarter Roads. Greener Journeys.</b></p>
    <p>
    An intelligent framework combining Computer Vision,
    Deep Learning, Machine Learning and Generative AI
    to assess road damage and estimate electric vehicle
    energy consumption.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("### Explore the EcoRoad-EV platform")

st.write(
    "A unified platform designed to support road condition "
    "assessment and energy-aware electric mobility."
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Detection Classes", "4")
    st.caption("Road damage identification")

with c2:
    st.metric("Road Model", "YOLO11n")
    st.caption("Lightweight object detection")

with c3:
    st.metric("EV Prediction", "Random Forest")
    st.caption("Energy consumption estimation")

with c4:
    st.metric("AI Assistant", "Gemini")
    st.caption("Generative AI explanations")

st.divider()

st.markdown("### Application Modules")

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown("**🛣️ Road Damage Detection**")
    st.caption("Identify potholes and different types of road cracks.")

with m2:
    st.markdown("**⚡ EV Energy Prediction**")
    st.caption("Estimate energy consumption using vehicle and driving details.")

with m3:
    st.markdown("**🌍 Scenario Comparison**")
    st.caption("Compare estimated energy use across driving scenarios.")

m4, m5 = st.columns(2)

with m4:
    st.markdown("**📊 Green AI Dashboard**")
    st.caption("Explore model performance and computational efficiency.")

with m5:
    st.markdown("**🤖 GenAI Assistant**")
    st.caption("Ask questions about predictions and project results.")

st.divider()


# ==================================================
# 3. MODEL PATHS
# ==================================================

ROAD_MODEL_PATH = "models/best.pt"

EV_MODEL_URL = (
    "https://huggingface.co/priya-0008/ecoroad-ev-models/"
    "resolve/main/ev_energy_model.pkl"
)

EV_MODEL_PATH = "/tmp/ev_energy_model.pkl"


# ==================================================
# 4. LOAD TRAINED MODELS
# ==================================================

@st.cache_resource
def load_road_model():
    from ultralytics import YOLO
    return YOLO(ROAD_MODEL_PATH)


@st.cache_resource
def load_ev_model():

    if not os.path.exists(EV_MODEL_PATH):
        urllib.request.urlretrieve(
            EV_MODEL_URL,
            EV_MODEL_PATH
        )

    return joblib.load(EV_MODEL_PATH)


# ==================================================
# 5. EV INPUT OPTIONS
# ==================================================

CITY_ROAD_TYPES = [
    "Bangalore", "Chennai", "Delhi", "Expressway",
    "Ghat_Road", "Highway_NH", "Hill_Station",
    "Hyderabad", "Kolkata", "Mumbai", "Pune",
    "Rural_Road"
]

TERRAIN_OPTIONS = {
    "Flat": 0,
    "Mild Hills": 1,
    "Hilly": 2
}

TRAFFIC_OPTIONS = {
    "Free": 0,
    "Moderate": 1,
    "Heavy": 2
}

DRIVING_OPTIONS = {
    "Eco": 0,
    "Normal": 1,
    "Sport": 2
}


# ==================================================
# 6. EV INPUT FUNCTION
# ==================================================

def get_ev_inputs(key_prefix="ev"):

    st.markdown("### Enter vehicle details")

    c1, c2, c3 = st.columns(3)

    with c1:

        battery = st.number_input(
            "Battery capacity (kWh)",
            14.7, 108.0, 40.0,
            key=f"{key_prefix}_battery"
        )

        motor = st.number_input(
            "Motor power (kW)",
            10.0, 300.0, 100.0,
            key=f"{key_prefix}_motor"
        )

        weight = st.number_input(
            "Vehicle weight (kg)",
            500.0, 3000.0, 1500.0,
            key=f"{key_prefix}_weight"
        )

        drag = st.number_input(
            "Drag coefficient (Cd)",
            0.20, 0.60, 0.30,
            key=f"{key_prefix}_drag"
        )

        frontal = st.number_input(
            "Frontal area (m²)",
            1.0, 4.0, 2.3,
            key=f"{key_prefix}_frontal"
        )

        rolling = st.number_input(
            "Rolling resistance (Cr)",
            0.005, 0.03, 0.012,
            key=f"{key_prefix}_rolling"
        )

    with c2:

        efficiency = st.number_input(
            "Motor efficiency (%)",
            70.0, 99.0, 90.0,
            key=f"{key_prefix}_efficiency"
        )

        speed = st.number_input(
            "Average driving speed (km/h)",
            5.0, 120.0, 40.0,
            key=f"{key_prefix}_speed"
        )

        temperature = st.number_input(
            "Ambient temperature (°C)",
            -5.0, 50.0, 25.0,
            key=f"{key_prefix}_temperature"
        )

        ac = st.selectbox(
            "AC usage",
            ["Off", "On"],
            key=f"{key_prefix}_ac"
        )

        terrain = st.selectbox(
            "Terrain",
            list(TERRAIN_OPTIONS.keys()),
            key=f"{key_prefix}_terrain"
        )

        traffic = st.selectbox(
            "Traffic condition",
            list(TRAFFIC_OPTIONS.keys()),
            key=f"{key_prefix}_traffic"
        )

    with c3:

        driving = st.selectbox(
            "Driving style",
            list(DRIVING_OPTIONS.keys()),
            key=f"{key_prefix}_driving"
        )

        passengers = st.number_input(
            "Number of passengers",
            1, 8, 2,
            key=f"{key_prefix}_passengers"
        )

        battery_age = st.number_input(
            "Battery age (years)",
            0.0, 20.0, 2.0,
            key=f"{key_prefix}_battery_age"
        )

        tyre_pressure = st.number_input(
            "Tyre pressure deviation (psi)",
            0.0, 15.0, 2.0,
            key=f"{key_prefix}_tyre_pressure"
        )

        city_road = st.selectbox(
            "City / road type",
            CITY_ROAD_TYPES,
            key=f"{key_prefix}_city_road"
        )

    distance = st.number_input(
        "Trip distance (km)",
        min_value=1.0,
        max_value=1000.0,
        value=20.0,
        key=f"{key_prefix}_distance"
    )

    features = {
        "battery_capacity_kWh": battery,
        "motor_power_kW": motor,
        "vehicle_weight_kg": weight,
        "drag_coefficient_Cd": drag,
        "frontal_area_m2": frontal,
        "rolling_resistance_Cr": rolling,
        "motor_efficiency_pct": efficiency,
        "avg_driving_speed_kmh": speed,
        "ambient_temperature_C": temperature,
        "ac_usage": 0 if ac == "Off" else 1,
        "terrain_type": TERRAIN_OPTIONS[terrain],
        "traffic_condition": TRAFFIC_OPTIONS[traffic],
        "driving_style": DRIVING_OPTIONS[driving],
        "passengers": passengers,
        "battery_age_years": battery_age,
        "tyre_pressure_deviation_psi": tyre_pressure,
        "city_road_type": city_road
    }

    return features, distance


# ==================================================
# 7. ENERGY PREDICTION
# ==================================================

def predict_energy(ev_model, features):

    input_df = pd.DataFrame([features])

    prediction = float(
        ev_model.predict(input_df)[0]
    )

    return max(0.0, prediction)


# ==================================================
# 8. ROAD CONDITION ASSESSMENT
# ==================================================

def assess_road_condition(result, road_model):

    severity_weights = {
        "pothole": 40,
        "alligator_crack": 30,
        "longitudinal_crack": 20,
        "transverse_crack": 15
    }

    damage_penalty = 0
    damage_counts = {}

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = road_model.names[class_id]

        damage_counts[class_name] = (
            damage_counts.get(class_name, 0) + 1
        )

        weight = severity_weights.get(class_name, 15)

        damage_penalty += weight * confidence

    road_score = max(
        0,
        min(100, 100 - damage_penalty)
    )

    if road_score >= 80:
        condition = "Good"
    elif road_score >= 60:
        condition = "Fair"
    elif road_score >= 40:
        condition = "Poor"
    else:
        condition = "Severe"

    return road_score, condition, damage_counts


# ==================================================
# 9. GEMINI CLIENT AND RETRY FUNCTION
# ==================================================

@st.cache_resource
def get_gemini_client(api_key):

    from google import genai

    return genai.Client(api_key=api_key)


def generate_gemini_response(client, prompt):

    models_to_try = [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite"
    ]

    last_error = None

    for model_name in models_to_try:

        for attempt in range(2):

            try:

                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )

                if response.text:
                    return response.text, model_name

                last_error = "The model returned an empty response."

            except Exception as error:

                last_error = error
                error_text = str(error).upper()

                temporary_error = any(
                    code in error_text
                    for code in [
                        "503",
                        "UNAVAILABLE",
                        "429",
                        "RESOURCE_EXHAUSTED",
                        "500",
                        "INTERNAL",
                        "504",
                        "DEADLINE_EXCEEDED"
                    ]
                )

                if not temporary_error:
                    raise

                if attempt == 0:
                    time.sleep(2)

    raise RuntimeError(
        f"Both Gemini models were unavailable. Last error: {last_error}"
    )


# ==================================================
# 10. APPLICATION TABS
# ==================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([

    "🛣️ Road Detection",
    "⚡ EV Energy",
    "🌍 Route Comparison",
    "📊 Green AI",
    "🤖 GenAI Assistant"

])


# ==================================================
# TAB 1: ROAD DAMAGE DETECTION
# ==================================================

with tab1:

    st.header("Road Damage Detection")

    st.write(
        "Upload a road image to identify cracks and potholes."
    )

    uploaded_file = st.file_uploader(
        "Choose a road image",
        type=["jpg", "jpeg", "png"],
        key="road_upload"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded road image",
            use_container_width=True
        )

        if st.button(
            "Detect Road Damage",
            type="primary"
        ):

            if not os.path.exists(ROAD_MODEL_PATH):

                st.error(
                    "Road model not found. Check models/best.pt."
                )

            else:

                try:

                    with st.spinner("Analysing road image..."):

                        road_model = load_road_model()

                        start_time = time.perf_counter()

                        result = road_model.predict(
                            image,
                            conf=0.10,
                            verbose=False
                        )[0]

                        elapsed = (
                            time.perf_counter() - start_time
                        )

                    st.subheader("Detection Results")

                    st.image(
                        result.plot(),
                        channels="BGR",
                        caption="Detected road damage",
                        use_container_width=True
                    )

                    st.metric(
                        "Inference time",
                        f"{elapsed * 1000:.2f} ms"
                    )

                    if (
                        result.boxes is not None
                        and len(result.boxes) > 0
                    ):

                        road_score, condition, counts = (
                            assess_road_condition(
                                result,
                                road_model
                            )
                        )

                        st.session_state["road_ai_context"] = {
                            "damage_regions": len(result.boxes),
                            "damage_counts": counts,
                            "road_score": round(road_score, 1),
                            "condition": condition
                        }

                        st.success(
                            f"Detected {len(result.boxes)} damage region(s)."
                        )

                        st.subheader("Detected Damage Details")

                        for damage, count in counts.items():

                            st.write(
                                f"**{damage.replace('_', ' ').title()}**: {count}"
                            )

                        st.divider()

                        st.subheader("🌱 Road Condition Assessment")

                        col1, col2 = st.columns(2)

                        with col1:

                            st.metric(
                                "Road Condition Score",
                                f"{road_score:.1f}/100"
                            )

                            st.progress(road_score / 100)

                        with col2:

                            st.metric(
                                "Estimated Condition",
                                condition
                            )

                        if condition == "Good":

                            st.success(
                                "The detected damage has a relatively "
                                "low heuristic severity score."
                            )

                        elif condition == "Fair":

                            st.info(
                                "Some road damage was detected. "
                                "Inspection may be useful."
                            )

                        elif condition == "Poor":

                            st.warning(
                                "The detected damage has a higher "
                                "heuristic severity score."
                            )

                        else:

                            st.error(
                                "The detected damage has a very high "
                                "heuristic severity score."
                            )

                        st.caption(
                            "Assessment uses class-based weights and "
                            "detection confidence as a prototype heuristic. "
                            "It is not a certified engineering road rating "
                            "or a direct measurement of road safety."
                        )

                    else:

                        st.session_state["road_ai_context"] = {
                            "damage_regions": 0,
                            "damage_counts": {},
                            "road_score": None,
                            "condition": (
                                "No damage detected at the selected "
                                "confidence threshold"
                            )
                        }

                        st.info(
                            "No road damage was detected at the selected "
                            "confidence threshold. This does not guarantee "
                            "that the road is damage-free."
                        )

                        st.subheader("Road Condition Assessment")

                        st.write(
                            "Score unavailable: the model did not detect "
                            "any damage in this image."
                        )

                except Exception as error:

                    st.error(f"Detection error: {error}")


# ==================================================
# TAB 2: EV ENERGY PREDICTION
# ==================================================

with tab2:

    st.header("EV Energy Consumption Prediction")

    st.write(
        "Estimate EV energy consumption using vehicle "
        "specifications and driving conditions."
    )

    try:

        ev_model = load_ev_model()

        features, distance = get_ev_inputs("ev")

        if st.button(
            "Predict EV Energy",
            type="primary"
        ):

            consumption = predict_energy(ev_model, features)

            total_energy = consumption * distance

            st.session_state["ev_ai_context"] = {
                "consumption_kwh_per_km": round(consumption, 3),
                "distance_km": distance,
                "total_energy_kwh": round(total_energy, 2),
                "battery_capacity_kwh": features["battery_capacity_kWh"],
                "battery_usage_percent": round(
                    (total_energy / features["battery_capacity_kWh"]) * 100,
                    2
                ),
                "vehicle_details": features
            }

            st.subheader("Prediction Results")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Estimated energy consumption",
                f"{consumption:.3f} kWh/km"
            )

            c2.metric(
                "Trip distance",
                f"{distance:.1f} km"
            )

            c3.metric(
                "Estimated trip energy",
                f"{total_energy:.2f} kWh"
            )

            st.metric(
                "Estimated battery usage",
                f"{(total_energy / features['battery_capacity_kWh']) * 100:.1f}%"
            )

            st.info(
                "This is a model-based estimate from the Indian EV "
                "dataset, not a live vehicle measurement."
            )

    except Exception as error:

        st.error(
            f"Could not load EV prediction model: {error}"
        )


# ==================================================
# TAB 3: ROUTE SCENARIO COMPARISON
# ==================================================

with tab3:

    st.header("Energy-Aware Route Scenario Comparison")

    st.warning(
        "These are illustrative driving scenarios, not live GPS "
        "routes or actual road navigation recommendations."
    )

    try:

        ev_model = load_ev_model()

        base_features, distance = get_ev_inputs("route")

        scenarios = {

            "Eco driving scenario": {
                "avg_driving_speed_kmh": 30,
                "traffic_condition": 0,
                "driving_style": 0,
                "terrain_type": 0
            },

            "Normal driving scenario": {
                "avg_driving_speed_kmh": 40,
                "traffic_condition": 1,
                "driving_style": 1,
                "terrain_type": 1
            },

            "Heavy traffic / hilly scenario": {
                "avg_driving_speed_kmh": 25,
                "traffic_condition": 2,
                "driving_style": 2,
                "terrain_type": 2
            }
        }

        if st.button(
            "Compare Driving Scenarios",
            type="primary"
        ):

            comparison = []

            for name, changes in scenarios.items():

                scenario_features = base_features.copy()

                scenario_features.update(changes)

                energy_per_km = predict_energy(
                    ev_model,
                    scenario_features
                )

                comparison.append({

                    "Scenario": name,

                    "Predicted kWh/km": round(
                        energy_per_km,
                        3
                    ),

                    "Trip energy (kWh)": round(
                        energy_per_km * distance,
                        2
                    )
                })

            comparison_df = pd.DataFrame(comparison)

            st.session_state["route_ai_context"] = (
                comparison_df.to_dict(orient="records")
            )

            st.subheader("Scenario Comparison Results")

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            st.bar_chart(
                comparison_df.set_index("Scenario")[
                    "Trip energy (kWh)"
                ]
            )

            best = comparison_df.loc[
                comparison_df["Trip energy (kWh)"].idxmin()
            ]

            st.success(
                f"Lowest estimated energy: {best['Scenario']} "
                f"({best['Trip energy (kWh)']:.2f} kWh)."
            )

    except Exception as error:

        st.error(f"Scenario comparison error: {error}")


# ==================================================
# TAB 4: GREEN AI PERFORMANCE DASHBOARD
# ==================================================

with tab4:

    st.header("Green AI Performance Dashboard")

    st.write(
        "The road damage detection system uses YOLO11n, "
        "a lightweight object detection architecture."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Road model", "YOLO11n")
    c2.metric("Parameters", "2.60 million")
    c3.metric("Computational complexity", "6.4 GFLOPs")

    st.subheader("Road Model Test Performance")

    metrics = pd.DataFrame({

        "Metric": [
            "Precision",
            "Recall",
            "mAP50",
            "mAP50-95"
        ],

        "Score (%)": [
            55.38,
            45.99,
            47.18,
            23.66
        ]

    })

    st.dataframe(
        metrics,
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(metrics.set_index("Metric"))

    st.subheader("Measured Inference Speed")

    st.write(
        "Evaluation performed on Google Colab Tesla T4 GPU."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Preprocessing", "1.2 ms")
    c2.metric("Inference", "3.5 ms")
    c3.metric("Postprocessing", "1.1 ms")

    st.caption(
        "These are measurements from the Colab T4 evaluation. "
        "They are not measurements of the deployed application's hardware."
    )

    st.subheader("Model Information")

    st.markdown("""
    **Road Damage Detection**

    - Dataset: RDD2022 cleaned four-class subset.
    - Architecture: YOLO11n.
    - Classes: Longitudinal crack, transverse crack,
      alligator crack and pothole.

    **EV Energy Prediction**

    - Dataset: Indian EV range and energy dataset.
    - Algorithm: Random Forest Regressor.
    - Target: Energy consumption in kWh/km.
    """)

    st.subheader("Green AI Considerations")

    st.markdown("""
    - Lightweight YOLO11n architecture.
    - Approximately 2.60 million parameters.
    - 6.4 GFLOPs computational complexity.
    - Model-based EV energy consumption prediction.
    - Focus on computational efficiency and sustainable mobility.
    """)

    st.warning(
        "The EV dataset contains model-generated estimates, "
        "not independently measured real-world trip data. "
        "Predictions should be interpreted as estimates."
    )


# ==================================================
# TAB 5: GENAI ASSISTANT
# ==================================================

with tab5:

    st.header("🤖 EcoRoad-EV GenAI Assistant")

    st.write(
        "Ask questions about road damage, road condition, "
        "EV energy predictions and driving scenarios."
    )

    st.info(
        "The assistant uses your application's latest available "
        "results to provide explanations."
    )

    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = None

    if not api_key:

        st.error(
            "Gemini API key not found. "
            "Please configure GEMINI_API_KEY in Streamlit Secrets."
        )

    else:

        try:

            client = get_gemini_client(api_key)

            if "gemini_messages" not in st.session_state:
                st.session_state["gemini_messages"] = []

            for message in st.session_state["gemini_messages"]:

                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            user_question = st.chat_input(
                "Ask EcoRoad-EV Assistant..."
            )

            if user_question:

                st.session_state["gemini_messages"].append({
                    "role": "user",
                    "content": user_question
                })

                with st.chat_message("user"):
                    st.markdown(user_question)

                app_context = {

                    "road_detection": st.session_state.get(
                        "road_ai_context",
                        "No road detection has been performed yet."
                    ),

                    "ev_energy_prediction": st.session_state.get(
                        "ev_ai_context",
                        "No EV energy prediction has been performed yet."
                    ),

                    "route_comparison": st.session_state.get(
                        "route_ai_context",
                        "No route comparison has been performed yet."
                    )
                }

                system_prompt = f"""
You are EcoRoad-EV Assistant, an AI assistant for a
Green AI capstone project.

Your responsibilities:

1. Explain road damage detection results.
2. Explain road condition assessment scores.
3. Explain EV energy consumption predictions.
4. Compare driving scenarios.
5. Explain Green AI and energy-efficient mobility.

IMPORTANT DATA MAPPINGS:

The application uses these exact numeric mappings.
You MUST follow them whenever interpreting EV parameters.

1. driving_style:
   0 = Eco
   1 = Normal
   2 = Sport

2. traffic_condition:
   0 = Free
   1 = Moderate
   2 = Heavy

3. terrain_type:
   0 = Flat
   1 = Mild Hills
   2 = Hilly

4. ac_usage:
   0 = Off
   1 = On

CRITICAL MAPPING RULE:

- driving_style = 0 ALWAYS means Eco.
- driving_style = 1 ALWAYS means Normal.
- driving_style = 2 ALWAYS means Sport.
- NEVER describe driving_style = 0 as Normal or Gentle.
- NEVER interchange these numeric mappings.
- When explaining numeric values, translate them using
  the mappings above.
- If a value is missing, say it is unavailable.
- Do not guess a categorical value.

IMPORTANT RULES:

- Use the application results provided below.
- Never invent detection results, scores or predictions.
- If a result is unavailable, clearly say so.
- Explain technical concepts in simple language.
- Distinguish estimates from actual measurements.
- The road condition score is a prototype heuristic,
  not a certified engineering road rating.
- EV energy predictions are model-based estimates,
  not live vehicle measurements.
- Route comparisons are illustrative scenarios,
  not live GPS navigation.
- Do not claim actual vehicle battery measurements.
- Do not claim that road damage directly changed the
  predicted EV consumption unless a validated comparison
  has actually been performed.

LATEST APPLICATION RESULTS:

{app_context}

Answer accurately using the available information.
"""

                recent_messages = st.session_state[
                    "gemini_messages"
                ][-10:]

                conversation = "\n".join([

                    f"{'User' if m['role'] == 'user' else 'Assistant'}: "
                    f"{m['content']}"

                    for m in recent_messages

                ])

                full_prompt = (
                    system_prompt
                    + "\n\nCONVERSATION:\n"
                    + conversation
                    + "\n\nAnswer the user's latest question."
                )

                with st.chat_message("assistant"):

                    with st.spinner(
                        "EcoRoad-EV Assistant is thinking..."
                    ):

                        try:

                            answer, selected_model = (
                                generate_gemini_response(
                                    client,
                                    full_prompt
                                )
                            )

                            st.markdown(answer)

                            st.caption(
                                f"Powered by {selected_model}"
                            )

                            st.session_state[
                                "gemini_messages"
                            ].append({

                                "role": "assistant",
                                "content": answer

                            })

                        except Exception as error:

                            st.error(
                                f"Gemini Assistant error: {error}"
                            )

                            st.info(
                                "If the service is temporarily busy, "
                                "please wait a little and try again."
                            )

            if st.button(
                "Clear Chat History",
                key="clear_gemini_chat"
            ):

                st.session_state["gemini_messages"] = []
                st.rerun()

        except Exception as error:

            st.error(
                f"Could not initialize Gemini Assistant: {error}"
            )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:12px;">
        <h4>🌱 EcoRoad-EV</h4>
        <p>Smarter Roads. Greener Journeys.</p>
        <p>
        Green AI Capstone Project |
        Computer Vision |
        Deep Learning |
        EV Energy Prediction |
        Generative AI
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
