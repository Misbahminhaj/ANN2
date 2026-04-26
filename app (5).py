"""
app.py
======
Task 9 — Streamlit User Interface for Student Performance Evaluator.

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import joblib
import os
import io


# ── Page Config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Evaluator",
    page_icon="🎓",
    layout="centered",
)

# ── Load Model ───────────────────────────────────────────────
@st.cache_resource
def load_model():
    ann    = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")
    return ann, scaler

ann, scaler = load_model()


# ── Helper ───────────────────────────────────────────────────
def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    features = np.array([[attendance, assignment, quiz, mid, study_hours]])
    features_scaled = scaler.transform(features)
    predicted_class = int(ann.predict(features_scaled)[0])
    probabilities   = ann.predict_proba(features_scaled)[0]
    confidence      = float(probabilities[predicted_class])
    return predicted_class, confidence, probabilities


def performance_label(score):
    """Convert probability to performance band."""
    if score >= 0.80:
        return "🟢 High", "green"
    elif score >= 0.55:
        return "🟡 Medium", "orange"
    else:
        return "🔴 Low", "red"


# ── UI Header ────────────────────────────────────────────────
st.markdown("""
<h1 style='text-align:center; color:#4A90D9;'>🎓 Student Performance Evaluator</h1>
<p style='text-align:center; color:#888;'>Powered by an Artificial Neural Network (ANN)</p>
<hr/>
""", unsafe_allow_html=True)

# ── Sidebar Info ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ℹ️ About")
    st.info(
        "This app uses a trained ANN (MLPClassifier) to predict "
        "whether a student will **Pass** or **Fail** based on their "
        "academic features."
    )
    st.markdown("### 🧠 Model Info")
    st.markdown(f"- **Architecture**: 5 → 64 → 32 → 1")
    st.markdown(f"- **Activation**: ReLU")
    st.markdown(f"- **Solver**: Adam")
    st.markdown("### 📋 Feature Ranges")
    st.markdown("""
    | Feature | Range |
    |---------|-------|
    | Attendance | 0–100% |
    | Assignment | 0–100 |
    | Quiz | 0–100 |
    | Mid-term | 0–100 |
    | Study Hours | 1–15/week |
    """)

# ── Main Tabs ────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📋 Batch Prediction", "📊 Model Info"])

# ──────────────────────────────
# TAB 1 — Single Student
# ──────────────────────────────
with tab1:
    st.subheader("Enter Student Details")

    col1, col2 = st.columns(2)

    with col1:
        attendance  = st.slider("📅 Attendance (%)",    min_value=0,  max_value=100, value=70, step=1)
        assignment  = st.slider("📝 Assignment Score",  min_value=0,  max_value=100, value=70, step=1)
        quiz        = st.slider("❓ Quiz Score",         min_value=0,  max_value=100, value=60, step=1)

    with col2:
        mid         = st.slider("📖 Mid-term Score",    min_value=0,  max_value=100, value=55, step=1)
        study_hours = st.slider("⏰ Study Hours/Week",  min_value=1,  max_value=15,  value=7,  step=1)

    st.markdown("---")
    predict_btn = st.button("🚀 Predict Performance", type="primary", use_container_width=True)

    if predict_btn:
        pred_class, confidence, probs = evaluate_student(
            attendance, assignment, quiz, mid, study_hours
        )

        label = "Pass ✅" if pred_class == 1 else "Fail ❌"
        color = "#28a745" if pred_class == 1 else "#dc3545"

        st.markdown(f"""
        <div style='background:{color}22; border-left:5px solid {color};
                    padding:20px; border-radius:8px; margin-top:10px;'>
            <h2 style='color:{color}; margin:0;'>Prediction: {label}</h2>
            <p style='font-size:18px; margin:5px 0 0;'>
                Confidence: <b>{confidence*100:.1f}%</b>
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Probability bar chart
        fig, ax = plt.subplots(figsize=(5, 2.5))
        bars = ax.barh(['Fail', 'Pass'], probs * 100,
                       color=['#dc3545', '#28a745'])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Probability (%)")
        ax.set_title("Class Probabilities")
        for bar, val in zip(bars, probs * 100):
            ax.text(val + 1, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}%", va='center', fontsize=10)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig, use_container_width=False)

        # Weak area detection
        st.markdown("#### 💡 Analysis")
        weak_areas = []
        if attendance  < 60: weak_areas.append(f"Attendance ({attendance}%) is below 60%")
        if assignment  < 50: weak_areas.append(f"Assignment score ({assignment}) is below 50")
        if quiz        < 50: weak_areas.append(f"Quiz score ({quiz}) is below 50")
        if mid         < 50: weak_areas.append(f"Mid-term score ({mid}) is below 50")
        if study_hours <  5: weak_areas.append(f"Study hours ({study_hours}/week) is below 5")

        if weak_areas:
            st.warning("**Areas needing improvement:**\n" + "\n".join(f"- {w}" for w in weak_areas))
        else:
            st.success("All indicators look good! Keep it up.")

# ──────────────────────────────
# TAB 2 — Batch Prediction
# ──────────────────────────────
with tab2:
    st.subheader("📋 Batch Prediction via CSV Upload")
    st.markdown(
        "Upload a CSV with columns: `attendance, assignment, quiz, mid, study_hours`"
    )

    # Demo template
    template_df = pd.DataFrame({
        'attendance':  [85, 45, 70],
        'assignment':  [80, 30, 60],
        'quiz':        [75, 25, 55],
        'mid':         [70, 35, 50],
        'study_hours': [10,  2,  6],
    })
    csv_template = template_df.to_csv(index=False)
    st.download_button("⬇️ Download Template CSV", csv_template,
                       file_name="template.csv", mime="text/csv")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        required = ['attendance', 'assignment', 'quiz', 'mid', 'study_hours']
        if not all(c in batch_df.columns for c in required):
            st.error(f"CSV must have columns: {required}")
        else:
            features_batch  = batch_df[required].values
            features_scaled = scaler.transform(features_batch)
            preds  = ann.predict(features_scaled)
            probas = ann.predict_proba(features_scaled)

            batch_df['Prediction']  = ['Pass' if p == 1 else 'Fail' for p in preds]
            batch_df['Confidence']  = [f"{max(p)*100:.1f}%" for p in probas]

            st.success(f"✅ Predicted {len(batch_df)} students")
            st.dataframe(batch_df, use_container_width=True)

            result_csv = batch_df.to_csv(index=False)
            st.download_button("⬇️ Download Results", result_csv,
                               file_name="predictions.csv", mime="text/csv")

# ──────────────────────────────
# TAB 3 — Model Info
# ──────────────────────────────
with tab3:
    st.subheader("📊 Model Architecture & Concepts")

    st.markdown("""
    ### What is an ANN?
    An **Artificial Neural Network (ANN)** is a computational model loosely inspired by
    biological neurons. It learns to map inputs (student features) to outputs (pass/fail)
    by adjusting internal weights during training.

    ---
    ### Our ANN Architecture

    ```
    INPUT LAYER          HIDDEN LAYER 1     HIDDEN LAYER 2     OUTPUT
    ─────────────        ──────────────     ──────────────     ──────
    attendance  ─┐       64 neurons          32 neurons        Pass/Fail
    assignment  ─┤──►   (ReLU activation)  (ReLU activation) ──► (Softmax)
    quiz        ─┤
    mid         ─┤
    study_hours ─┘
    ```

    ---
    ### Key Concepts

    | Concept | Explanation |
    |---------|-------------|
    | **Neuron** | Basic unit — computes weighted sum of inputs + bias, then applies activation |
    | **Activation (ReLU)** | Introduces non-linearity: output = max(0, input) |
    | **Hidden Layers** | Learn increasingly abstract patterns from data |
    | **Adam Optimizer** | Adaptive gradient descent — converges faster |
    | **StandardScaler** | Normalises features to mean=0, std=1 for stable training |

    ---
    ### What Function Did the Model Learn?

    The ANN approximates the function:

    **f(attendance, assignment, quiz, mid, study_hours) → P(Pass)**

    It learned this by seeing 480 training examples and iteratively
    adjusting ~6,000 internal weights to minimise prediction error.
    """)

    if os.path.exists("training_results.png"):
        st.image("training_results.png", caption="Training Results", use_container_width=True)

    st.markdown("""
    ---
    ### Limitations
    - Model trained on **600 synthetic samples** — may not generalise to all real-world cases.
    - Only **5 features** used — other factors (motivation, resources) are ignored.
    - Binary output (Pass/Fail) ignores performance nuance.
    - No guarantee of fairness across different student demographics.
    """)

st.markdown("""
<hr/>
<p style='text-align:center; color:#aaa; font-size:12px;'>
    ANN Student Evaluator | Built with scikit-learn + Streamlit
</p>
""", unsafe_allow_html=True)
