import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from skimage.color import rgb2hsv, rgb2lab, rgb2gray
from skimage.feature import local_binary_pattern, hog
from sklearn.preprocessing import normalize
st.set_page_config(
    page_title="ML Project Hub",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # ml_project

FLOWER_BUNDLE_PATH = os.path.join(BASE_DIR, "part_b_image", "flower_classifier_bundle.joblib")
MEDICAL_MODEL_PATH = os.path.join(BASE_DIR, "part_a_numerical", "medical_cost_model.joblib")
TEXT_MODEL_PATH    = os.path.join(BASE_DIR, "part_c_text", "text_classification_models.joblib")

PAGES = [
    "🏠 Home",
    "🌸 Flower Classification",
    "🏥 Medical Cost",
    "✉️ Text Classification",
]

if "page" not in st.session_state:
    st.session_state["page"] = PAGES[0]


def go_to(page_name: str) -> None:
    st.session_state["page"] = page_name

def get_color_hist(hsv_full, lab_full, hsv_c, lab_c):
    parts = []
    for hsv, lab in [(hsv_full, lab_full), (hsv_c, lab_c)]:
        hsv_s = hsv.copy()
        hsv_s[:, :, 0] = (hsv_s[:, :, 0] + 1.0 / 12.0) % 1.0
        h_hsv, _ = np.histogramdd(
            hsv_s.reshape(-1, 3), bins=(10, 4, 4), range=[(0, 1)] * 3
        )
        parts.append(np.sqrt(h_hsv.ravel() / (h_hsv.sum() + 1e-8)))

        h_lab, _ = np.histogramdd(
            lab.reshape(-1, 3),
            bins=(4, 6, 6),
            range=[(0, 100), (-128, 127), (-128, 127)],
        )
        parts.append(np.sqrt(h_lab.ravel() / (h_lab.sum() + 1e-8)))
    return np.concatenate(parts).astype(np.float32)


def get_color_moments(hsv_full, lab_full, lab_c):
    parts = []
    h, w, _ = hsv_full.shape
    gh, gw = h // 3, w // 3
    for r in range(3):
        for c in range(3):
            hs = hsv_full[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            lb = lab_full[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            ang = 2.0 * np.pi * hs[:, :, 0]
            parts.extend([
                np.cos(ang).mean(), np.sin(ang).mean(),
                hs[:, :, 1].mean(), hs[:, :, 1].std(),
                hs[:, :, 2].mean(), hs[:, :, 2].std(),
                lb[:, :, 0].mean() / 100.0, lb[:, :, 0].std() / 100.0,
                lb[:, :, 1].mean() / 128.0, lb[:, :, 1].std() / 128.0,
                lb[:, :, 2].mean() / 128.0, lb[:, :, 2].std() / 128.0,
            ])
    parts.extend([
        lab_c[:, :, 0].mean() / 100.0, lab_c[:, :, 0].std() / 100.0,
        lab_c[:, :, 1].mean() / 128.0, lab_c[:, :, 1].std() / 128.0,
        lab_c[:, :, 2].mean() / 128.0, lab_c[:, :, 2].std() / 128.0,
    ])
    return np.array(parts, dtype=np.float32)


def get_texture_lbp(arr, center):
    parts = []
    for region in (arr, center):
        gray = (rgb2gray(region) * 255).astype(np.uint8)
        for P, R in ((8, 1), (16, 2), (24, 3)):
            lbp = local_binary_pattern(gray, P=P, R=R, method="uniform")
            h_lbp, _ = np.histogram(lbp.ravel(), bins=P + 2, range=(0, P + 2))
            parts.append(np.sqrt(h_lbp / (h_lbp.sum() + 1e-8)))
    return np.concatenate(parts).astype(np.float32)


def get_shape_hog(arr):
    return hog(
        arr,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        channel_axis=-1,
    ).astype(np.float32)


def extract_flower_features(img_pil: Image.Image, hog_pca, img_size=(160, 160)):
    im = ImageOps.fit(img_pil.convert("RGB"), img_size, method=Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    h = arr.shape[0]
    c0, c1 = int(h * 0.18), int(h * 0.82)
    center = arr[c0:c1, c0:c1]

    hsv_full = rgb2hsv(arr)
    lab_full = rgb2lab(arr)
    hsv_c = hsv_full[c0:c1, c0:c1]
    lab_c = lab_full[c0:c1, c0:c1]

    h_feat = get_color_hist(hsv_full, lab_full, hsv_c, lab_c).reshape(1, -1)
    m_feat = get_color_moments(hsv_full, lab_full, lab_c).reshape(1, -1)
    t_feat = get_texture_lbp(arr, center).reshape(1, -1)
    g_feat = hog_pca.transform(get_shape_hog(arr).reshape(1, -1))

    return np.hstack([
        1.3 * normalize(h_feat, norm="l2"),
        1.0 * normalize(m_feat, norm="l2"),
        1.1 * normalize(t_feat, norm="l2"),
        0.9 * normalize(g_feat, norm="l2"),
    ])
@st.cache_resource
def load_joblib_if_exists(path: str):
    if os.path.exists(path):
        return joblib.load(path)
    return None
with st.sidebar:
    st.title("ML Project Hub")
    st.caption("Classical ML Suite")
    st.divider()

    selected_page = st.radio(
        "Navigate",
        PAGES,
        index=PAGES.index(st.session_state["page"]),
        label_visibility="collapsed",
    )
    if selected_page != st.session_state["page"]:
        st.session_state["page"] = selected_page
        st.rerun()

    st.divider()
    st.caption("Pure Native Streamlit")
def render_home():
    st.title("Classical Machine Learning Hub")
    st.caption("Select a model from the left sidebar to test live predictions.")
    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.subheader("Flower Classification")
            st.write("5 flower classes using color, LBP, HOG & Stacking Ensemble.")
            st.metric("Test Accuracy", "78.5%")
            st.button(
                "Open Flower Model",
                type="primary",
                use_container_width=True,
                on_click=go_to,
                args=("🌸 Flower Classification",),
            )

    with col2:
        with st.container(border=True):
            st.subheader("Medical Cost")
            st.write("Predicts annual medical insurance charges from patient data.")
            st.metric("Model Type", "Regression")
            st.button(
                "Open Medical Model",
                type="primary",
                use_container_width=True,
                on_click=go_to,
                args=("🏥 Medical Cost",),
            )

    with col3:
        with st.container(border=True):
            st.subheader("Text Classification")
            st.write("Detects spam messages using NLP preprocessing & TF-IDF.")
            st.metric("Model Type", "Classification")
            st.button(
                "Open Text Model",
                type="primary",
                use_container_width=True,
                on_click=go_to,
                args=("✉️ Text Classification",),
            )

    st.write("")
    st.info(
        "Tip: Use the sidebar on the left to switch between Flower Classification, "
        "Medical Cost Prediction, and Text Classification."
    )
def render_flower_page():
    st.title("Flower Classification")
    st.caption("Upload a flower image to classify it into Daisy, Dandelion, Rose, Sunflower, or Tulip.")
    st.divider()

    bundle = load_joblib_if_exists(FLOWER_BUNDLE_PATH)
    if bundle is None:
        st.warning(
            f"Model file `{FLOWER_BUNDLE_PATH}` not found in the app folder. "
            "Save it from your notebook using `joblib.dump(...)` and reload."
        )

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Upload Image")
            uploaded = st.file_uploader(
                "Choose a flower image (JPG, JPEG, PNG)",
                type=["jpg", "jpeg", "png"],
            )
            if uploaded is not None:
                img = Image.open(uploaded)
                st.image(img, caption=uploaded.name, use_container_width=True)
            predict_clicked = st.button(
                "Predict Flower",
                type="primary",
                use_container_width=True,
                disabled=(uploaded is None or bundle is None),
            )
    with right:
        with st.container(border=True):
            st.subheader("Prediction Results")
            if predict_clicked and uploaded is not None and bundle is not None:
                with st.spinner("Extracting features and predicting..."):
                    img = Image.open(uploaded)
                    X_feat = extract_flower_features(
                        img,
                        hog_pca=bundle["hog_pca"],
                        img_size=bundle.get("img_size", (160, 160)),
                    )
                    model = bundle["model"]
                    le = bundle["label_encoder"]

                    probs = model.predict_proba(X_feat)[0]
                    pred_idx = int(np.argmax(probs))
                    pred_label = str(le.classes_[pred_idx]).title()
                    confidence = float(probs[pred_idx]) * 100.0

                st.success(f"Predicted Flower: {pred_label}")
                st.metric("Confidence", f"{confidence:.1f}%")

                st.subheader("Class Probabilities")
                prob_df = pd.DataFrame(
                    {"Probability (%)": (probs * 100).round(2)},
                    index=[str(c).title() for c in le.classes_],
                ).sort_values("Probability (%)", ascending=False)
                st.bar_chart(prob_df, horizontal=True)
            else:
                st.info("Upload a flower image on the left and click **Predict Flower**.")


# ------------------------------------------------------------------
# Page 3: Medical Cost Prediction
# ------------------------------------------------------------------
def render_medical_page():
    st.title("Medical Cost Prediction")
    st.caption("Enter patient details to estimate annual medical insurance charges.")
    st.divider()

    med_model = load_joblib_if_exists(MEDICAL_MODEL_PATH)
    if med_model is None:
        st.warning(
            f"Model file `{MEDICAL_MODEL_PATH}` not found in the app folder. "
            "Save your trained regression pipeline with `joblib.dump(model, 'medical_cost_model.joblib')`."
        )

    left, right = st.columns(2, gap="large")

    with left:
        with st.container(border=True):
            st.subheader("Patient Details")
            age = st.slider("Age", min_value=18, max_value=80, value=34)
            sex = st.selectbox("Sex", ["female", "male"])
            bmi = st.slider("BMI", min_value=15.0, max_value=50.0, value=26.4, step=0.1)
            children = st.slider("Number of Children", min_value=0, max_value=5, value=1)
            smoker = st.selectbox("Smoker", ["no", "yes"])
            region = st.selectbox(
                "Region", ["northeast", "northwest", "southeast", "southwest"]
            )
            estimate_clicked = st.button(
                "Estimate Cost",
                type="primary",
                use_container_width=True,
                disabled=(med_model is None),
            )

    with right:
        with st.container(border=True):
            st.subheader("Estimated Insurance Cost")
            if estimate_clicked and med_model is not None:
                input_df = pd.DataFrame([{
                    "age": age,
                    "sex": sex,
                    "bmi": bmi,
                    "children": children,
                    "smoker": smoker,
                    "region": region,
                }])
                try:
                    pred_cost = float(med_model.predict(input_df)[0])
                    st.success("Estimation complete")
                    st.metric("Estimated Annual Cost", f"${pred_cost:,.2f}")
                    st.subheader("Input Summary")
                    st.dataframe(input_df, use_container_width=True, hide_index=True)
                except Exception as e:
                    st.error(
                        f"Could not run prediction with the saved medical model: {e}. "
                        "Make sure your saved pipeline expects columns: age, sex, bmi, children, smoker, region."
                    )
            else:
                st.info("Adjust the patient details on the left and click **Estimate Cost**.")


# ------------------------------------------------------------------
# Page 4: Text Classification
# ------------------------------------------------------------------
def render_text_page():
    st.title("Text Classification")
    st.caption("Paste a message or email to classify it using your trained NLP model.")
    st.divider()

    text_bundle = load_joblib_if_exists(TEXT_MODEL_PATH)
    if text_bundle is None:
        st.warning(
            f"Model file `{TEXT_MODEL_PATH}` not found in the app folder. "
            "Save your pipeline or `{'model': model, 'vectorizer': tfidf}` with `joblib.dump(...)`."
        )

    left, right = st.columns(2, gap="large")

    with left:
        with st.container(border=True):
            st.subheader("Input Text")
            user_text = st.text_area(
                "Enter message to classify",
                height=180,
                placeholder="Type or paste a message here...",
            )
            analyze_clicked = st.button(
                "Analyze Text",
                type="primary",
                use_container_width=True,
                disabled=(not user_text.strip() or text_bundle is None),
            )

    with right:
        with st.container(border=True):
            st.subheader("Classification Result")
            if analyze_clicked and user_text.strip() and text_bundle is not None:
                try:
                    if isinstance(text_bundle, dict):
                        vec = text_bundle["vectorizer"]
                        clf = text_bundle["model"]
                        X_txt = vec.transform([user_text])
                        pred = clf.predict(X_txt)[0]
                        probs = clf.predict_proba(X_txt)[0] if hasattr(clf, "predict_proba") else None
                        classes = list(clf.classes_)
                    else:
                        pred = text_bundle.predict([user_text])[0]
                        probs = (
                            text_bundle.predict_proba([user_text])[0]
                            if hasattr(text_bundle, "predict_proba")
                            else None
                        )
                        classes = list(text_bundle.classes_)

                    label_str = str(pred)
                    if label_str.lower() in ("1", "spam"):
                        st.error(f"Prediction: Spam ({label_str})")
                    else:
                        st.success(f"Prediction: Ham / Not Spam ({label_str})")

                    if probs is not None:
                        conf = float(np.max(probs)) * 100.0
                        st.metric("Confidence", f"{conf:.1f}%")
                        prob_df = pd.DataFrame(
                            {"Probability (%)": (probs * 100).round(2)},
                            index=[str(c) for c in classes],
                        )
                        st.bar_chart(prob_df, horizontal=True)
                except Exception as e:
                    st.error(f"Prediction error: {e}")
            else:
                st.info("Enter a message on the left and click **Analyze Text**.")


# ------------------------------------------------------------------
# Router
# ------------------------------------------------------------------
current_page = st.session_state["page"]
if current_page == PAGES[0]:
    render_home()
elif current_page == PAGES[1]:
    render_flower_page()
elif current_page == PAGES[2]:
    render_medical_page()
elif current_page == PAGES[3]:
    render_text_page()
