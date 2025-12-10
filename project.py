# styled_course_recommender_with_prediction.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import tempfile
import warnings
warnings.filterwarnings('ignore')

# -----------------------
# Page / Theme Setup
# -----------------------
st.set_page_config(page_title="Course Recommender — Styled", page_icon="🎓", layout="wide")
st.title("🎓 Course Recommendation — Styled View")
st.markdown("---")

# Sidebar navigation (styled to match your original app)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page:",
    ["🏠 Home", "📄 Data Preview", "🧹 Preprocessing", "📈 EDA", "🤖 Train & Evaluate", "🎯 Predict Course", "💾 Download Model"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Upload / Use Example CSV")
uploaded_file = st.sidebar.file_uploader("Choose CSV file", type=["csv"])
use_example = st.sidebar.checkbox("Use example dataset (small)", value=False)

# Load data function (mirrors friend's load)
@st.cache_data
def load_csv(path_or_buffer):
    return pd.read_csv(path_or_buffer, na_values=["null", "NULL"])

# If uploaded / example
if uploaded_file is not None:
    df_orig = load_csv(uploaded_file)
    st.sidebar.success("✅ File uploaded")
elif use_example:
    # create a very small synthetic example (so app still works)
    df_orig = pd.DataFrame({
        "student_id": range(1, 21),
        "stream": ["science"]*10 + ["commerce"]*10,
        "interests": ["ai","ml","web","ds","ai","ml","web","ds","ai","ml"]*2,
        "maths_10th":[80,75,90,60,85,88,70,95,78,82, 60,62,70,55,66,74,88,90,45,80],
        "science_10th":[78,74,88,58,82,84,67,92,75,80, 59,60,69,50,64,70,85,88,40,78],
        "english_10th":[72,68,75,70,80,79,65,86,71,74, 60,63,72,68,69,73,80,82,58,70],
        "physics_12th":[85,82,88,60,90,86,70,92,80,84, 55,60,68,40,62,70,85,88,35,80],
        "chemistry_12th":[82,80,86,58,88,85,69,90,78,81, 53,59,66,38,60,69,83,86,33,78],
        "maths_12th":[90,88,94,65,91,92,72,95,86,89, 50,55,63,42,58,67,88,90,40,85],
        "biology_12th":[np.nan]*20,
        "computer_science_12th":[85,84,86,60,88,90,70,92,80,83, 60,64,70,58,63,72,85,88,50,80],
        "accountancy_12th":[np.nan]*20,
        "business_studies_12th":[np.nan]*20,
        "economics_12th":[np.nan]*20,
        "history_12th":[np.nan]*20,
        "political_science_12th":[np.nan]*20,
        "english_12th":[75,72,78,70,80,77,68,82,71,76]*2,
        "recommended_course":["AI","ML","AI","Web","DS","AI","Web","DS","AI","ML"]*2
    })
    st.sidebar.info("Using built-in example dataset")
else:
    df_orig = None

# Keep a working copy in session_state
if 'df' not in st.session_state:
    st.session_state.df = None
if df_orig is not None:
    st.session_state.df = df_orig.copy()

# Ensure storage for processed and artifacts
if 'df_processed' not in st.session_state:
    st.session_state.df_processed = None
if 'recommender_artifacts' not in st.session_state:
    st.session_state.recommender_artifacts = None

# -----------------------
# HOME PAGE
# -----------------------
if page == "🏠 Home":
    st.header("Welcome")
    st.write("This UI wraps your friend's script into a Streamlit app with your style (sidebar, icons, pages).")
    st.markdown("*Steps:* Upload dataset → Preprocessing → EDA → Train → Predict → Download model.")
    if st.session_state.df is None:
        st.info("Upload a CSV from the sidebar or enable the example dataset.")
    else:
        df = st.session_state.df
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", len(df))
        col2.metric("Columns", len(df.columns))
        # show sample target distribution if present
        if 'recommended_course' in df.columns:
            ccount = df['recommended_course'].nunique()
            col3.metric("Unique Recommended Courses", ccount)
        st.subheader("Preview")
        st.dataframe(df.head(10), use_container_width=True)

# -----------------------
# DATA PREVIEW PAGE
# -----------------------
elif page == "📄 Data Preview":
    if st.session_state.df is None:
        st.warning("Upload dataset first.")
        st.stop()
    df = st.session_state.df
    st.header("Data Preview & Info")
    tab1, tab2, tab3 = st.tabs(["Preview", "Types & Stats", "Missing Values"])
    with tab1:
        st.dataframe(df.head(50), use_container_width=True)
    with tab2:
        st.write("*Dtypes*")
        st.dataframe(pd.DataFrame(df.dtypes, columns=["dtype"]))
        st.write("*Describe (numeric)*")
        st.dataframe(df.describe())
    with tab3:
        miss = df.isna().sum()
        miss_df = pd.DataFrame({"Column": miss.index, "Missing": miss.values, "Pct": (miss.values/len(df)*100).round(2)})
        st.dataframe(miss_df.sort_values("Missing", ascending=False))

# -----------------------
# PREPROCESSING PAGE
# -----------------------
elif page == "🧹 Preprocessing":
    st.header("Preprocessing (same logic as friend's script)")
    if st.session_state.df is None:
        st.warning("Upload dataset first.")
        st.stop()
    df = st.session_state.df.copy()

    st.markdown("*Operations to be performed (mirrors the original script):*")
    st.markdown("""
    - Fill NaNs for many subject columns with median()
    - LabelEncode: stream, interests, recommended_course, student_id
    """)
    if st.button("▶ Run Preprocessing (apply operations)"):
        # apply exact operations from your friend's script (kept identical)
        fill_cols = [
            'maths_10th','science_10th','english_10th',
            'physics_12th','chemistry_12th','maths_12th','biology_12th',
            'computer_science_12th','accountancy_12th','business_studies_12th',
            'economics_12th','history_12th','political_science_12th','english_12th'
        ]
        for col in fill_cols:
            if col in df.columns:
                try:
                    df[col].fillna(df[col].median(), inplace=True)
                except Exception:
                    # if column non-numeric, skip quietly
                    pass

        # Fit separate encoders per categorical column and store them
        encoders = {}
        for c in ['stream','interests','recommended_course','student_id']:
            if c in df.columns:
                try:
                    le = LabelEncoder()
                    df[c] = le.fit_transform(df[c].astype(str))
                    encoders[c] = le
                except Exception:
                    pass

        # Save processed df and encoders
        st.session_state.df_processed = df.copy()
        # store encoders as well so prediction can use them
        st.session_state.recommender_artifacts = {
            "encoders": encoders,
            "model": None,
            "scaler": None,
            "feature_columns": None,
            "target_encoder": encoders.get('recommended_course', None)
        }

        st.success("✅ Preprocessing done. Preview below.")
        st.dataframe(df.head(10), use_container_width=True)

    if st.session_state.df_processed is not None:
        st.info("Preprocessed data available — you can go to EDA or Train & Evaluate pages.")

# -----------------------
# EDA PAGE
# -----------------------
elif page == "📈 EDA":
    st.header("Exploratory Data Analysis")
    if st.session_state.df_processed is None:
        st.warning("Run preprocessing first (on Preprocessing page).")
        st.stop()
    df = st.session_state.df_processed.copy()

    st.subheader("Correlation heatmap")
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, ax=ax, annot=False, cmap="coolwarm")
    st.pyplot(fig)

    st.subheader("Some sample columns and histograms")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        chosen = st.multiselect("Choose numeric columns to view histograms", numeric_cols, default=numeric_cols[:4])
        if chosen:
            fig2, axes = plt.subplots(len(chosen), 1, figsize=(8, 3*len(chosen)))
            if len(chosen) == 1:
                axes = [axes]
            for ax, col in zip(axes, chosen):
                sns.histplot(df[col].dropna(), ax=ax, kde=True)
                ax.set_title(col)
            plt.tight_layout()
            st.pyplot(fig2)

# -----------------------
# TRAIN & EVALUATE PAGE
# -----------------------
elif page == "🤖 Train & Evaluate":
    st.header("Train & Evaluate (keeps friend's model settings)")
    if st.session_state.df_processed is None:
        st.warning("Run preprocessing first.")
        st.stop()
    df = st.session_state.df_processed.copy()

    # Recreate the same feature selection
    if 'recommended_course' not in df.columns:
        st.error("Target column 'recommended_course' missing.")
        st.stop()

    X = df.drop(['student_id','recommended_course'], axis=1, errors='ignore')
    y = df['recommended_course']

    st.write(f"Features used: {list(X.columns)}")
    # split
    test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.3)
    random_state = st.sidebar.number_input("Random state", 0, 9999, 42)
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=int(random_state))

    st.write("Scaling with StandardScaler (fitted on x_test in friend's script).")
    scaler = StandardScaler()
    # friend's script used scaler.fit(x_test) then transform both -> replicate that exact order
    try:
        scaler.fit(x_test)
        x_train_scaled = scaler.transform(x_train)
        x_test_scaled = scaler.transform(x_test)
    except Exception:
        # If non-numeric columns remain, coerce numeric-only subset (to avoid crash)
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            st.error("No numeric features to scale/train. Please ensure numeric columns exist.")
            st.stop()
        X_num = X[num_cols]
        x_train, x_test, y_train, y_test = train_test_split(X_num, y, test_size=test_size, random_state=int(random_state))
        scaler.fit(x_test)
        x_train_scaled = scaler.transform(x_train)
        x_test_scaled = scaler.transform(x_test)

    st.write("Training RandomForestClassifier with same hyperparameters (n_estimators=200, max_depth=10, min_samples_split=10, min_samples_leaf=5)")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    model.fit(x_train_scaled, y_train)
    y_pred = model.predict(x_test_scaled)

    score = accuracy_score(y_test, y_pred)
    train_accuracy = model.score(x_train_scaled, y_train)
    test_accuracy = model.score(x_test_scaled, y_test)

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy (test)", f"{score:.4f}")
    col2.metric("Train Accuracy", f"{train_accuracy:.4f}")
    col3.metric("Test Accuracy", f"{test_accuracy:.4f}")

    st.subheader("Confusion matrix")
    try:
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        st.pyplot(fig_cm)
    except Exception:
        st.info("Couldn't compute confusion matrix (maybe multi-class with many labels).")

    # Save trained artifacts in session (including encoders that were stored during preprocessing)
    artifacts = st.session_state.recommender_artifacts or {}
    artifacts.update({
        "model": model,
        "scaler": scaler,
        "feature_columns": list(X.columns),
        # ensure target encoder exists
        "target_encoder": artifacts.get("encoders", {}).get("recommended_course", None),
        "encoders": artifacts.get("encoders", {})
    })
    st.session_state.recommender_artifacts = artifacts
    st.success("✅ Model trained and artifacts stored in session.")

# -----------------------
# PREDICTION PAGE
# -----------------------
elif page == "🎯 Predict Course":
    st.header("Predict Recommended Course")
    artifacts = st.session_state.recommender_artifacts
    if artifacts is None or artifacts.get("model") is None:
        st.warning("Train the model first on 'Train & Evaluate' page so prediction can use trained model and encoders.")
        st.stop()

    model = artifacts["model"]
    scaler = artifacts["scaler"]
    feature_columns = artifacts["feature_columns"]
    encoders = artifacts.get("encoders", {})
    target_encoder = artifacts.get("target_encoder", None)

    st.write("Enter feature values. Categorical features (if any) show original classes - pick one.")

    # prepare a dictionary of min,max,mean from processed df for sensible defaults
    df_proc = st.session_state.df_processed
    column_stats = {}
    for col in feature_columns:
        if col in df_proc.columns and pd.api.types.is_numeric_dtype(df_proc[col]):
            column_stats[col] = {
                "min": float(df_proc[col].min()),
                "max": float(df_proc[col].max()),
                "mean": float(df_proc[col].mean())
            }

    # Build input widgets dynamically
    input_data = {}
    left, right = st.columns(2)
    half = (len(feature_columns) + 1) // 2
    for i, feature in enumerate(feature_columns):
        container = left if i < half else right
        with container:
            if feature in encoders and encoders[feature] is not None:
                # show a selectbox with original class labels (encoder.classes_ are strings as fitted on .astype(str))
                classes = list(encoders[feature].classes_)
                # if classes are numeric strings that represent numbers, they are still strings; show them as-is
                sel = st.selectbox(f"{feature}", options=classes, index=0, key=f"pred_{feature}")
                # transform sel using encoder
                try:
                    enc_val = encoders[feature].transform([sel])[0]
                except Exception:
                    # fallback: try numeric coercion
                    try:
                        enc_val = int(sel)
                    except Exception:
                        enc_val = 0
                input_data[feature] = float(enc_val)
            else:
                # numeric feature: use slider if we have stats, else number_input
                stats = column_stats.get(feature)
                if stats:
                    mn, mx, mv = stats["min"], stats["max"], stats["mean"]
                    # choose step and range sensibly
                    step = (mx - mn) / 100 if (mx - mn) != 0 else 1
                    # ensure integers if small range and values look integer
                    if float(mn).is_integer() and float(mx).is_integer():
                        val = st.slider(f"{feature}", int(mn), int(mx) if int(mx) > int(mn) else int(mn)+1, int(mv), step=max(1, int(step)))
                        input_data[feature] = float(val)
                    else:
                        val = st.slider(f"{feature}", float(mn), float(mx) if mx > mn else mn+1.0, float(mv), step=step)
                        input_data[feature] = float(val)
                else:
                    # unknown numeric: number_input default 0.0
                    input_data[feature] = float(st.number_input(f"{feature}", value=0.0, key=f"pred_n_{feature}"))

    if st.button("🔮 Predict Recommended Course"):
        # Ensure order matches feature_columns
        input_array = np.array([[input_data.get(f, 0.0) for f in feature_columns]])
        # scale
        try:
            input_scaled = scaler.transform(input_array)
        except Exception:
            st.error("Scaler failed to transform input (check feature types and order).")
            st.stop()

        # predict
        pred_label = model.predict(input_scaled)[0]
        # try probabilities if available
        try:
            probs = model.predict_proba(input_scaled)[0]
        except Exception:
            probs = None

        # inverse transform predicted label if target_encoder exists
        if target_encoder is not None:
            try:
                pred_course = target_encoder.inverse_transform([int(pred_label)])[0]
            except Exception:
                # if something goes wrong, show raw label
                pred_course = str(pred_label)
        else:
            pred_course = str(pred_label)

        st.subheader("Prediction")
        st.success(f"🎯 Recommended Course: *{pred_course}*")

        if probs is not None:
            # find class ordering: target_encoder.classes_ corresponds to encoded labels -> but sklearn gives probabilities in order of classes seen during training
            # predict_proba columns align with model.classes_
            class_indices = list(model.classes_)
            prob_df = pd.DataFrame({
                "Class (encoded)": class_indices,
                "Probability": [f"{p:.2%}" for p in probs]
            })
            # attempt to map encoded class to original course names via target_encoder
            if target_encoder is not None:
                try:
                    prob_df["Course"] = [target_encoder.inverse_transform([int(c)])[0] for c in class_indices]
                    prob_df = prob_df[["Course", "Probability"]]
                except Exception:
                    pass
            st.subheader("Prediction Probabilities")
            st.dataframe(prob_df, use_container_width=True)

# -----------------------
# DOWNLOAD MODEL PAGE
# -----------------------
elif page == "💾 Download Model":
    st.header("Download trained model")
    artifacts = st.session_state.recommender_artifacts
    if artifacts is None or artifacts.get("model") is None:
        st.warning("Train the model first on 'Train & Evaluate' page.")
        st.stop()

    model = artifacts['model']
    scaler = artifacts['scaler']
    feature_columns = artifacts['feature_columns']
    encoders = artifacts.get('encoders', {})

    st.write("Model ready. Download bundle (joblib).")
    bundle = {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "encoders": encoders
    }

    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmpf:
        joblib.dump(bundle, tmpf.name)
        tmpf.flush()
        tmpf.seek(0)
        data = tmpf.read()

    st.download_button(
        label="📥 Download Model (joblib)",
        data=data,
        file_name="course_recommender_model.joblib",
        mime="application/octet-stream"
    )

    st.markdown("*Model info:*")
    st.write(f"- Features: {', '.join(feature_columns[:10])}{'...' if len(feature_columns)>10 else ''}")
    st.write("- Model: RandomForestClassifier (same hyperparameters as original)")