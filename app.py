# ---------------------------------------------------
# IMPORT LIBRARIES
# ---------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

/* Background */

.main {
    background-color: #f5f7fb;
}

/* Title */

.title {
    text-align: center;
    font-size: 50px;
    font-weight: 700;
    color: #1d3557;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #6c757d;
    margin-bottom: 30px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #eef2f7;
}

/* Headers */

h1, h2, h3 {
    color: #1d3557;
}

/* Labels */

.stNumberInput label {
    font-size: 18px !important;
    font-weight: 700 !important;
    color: #0b2545 !important;
}

/* Input Box */

.stNumberInput div[data-baseweb="input"] {
    border-radius: 10px !important;
    border: 2px solid #dce3ea !important;
    background-color: white !important;
}

/* Input Text */

.stNumberInput input {
    font-size: 18px !important;
    font-weight: 500 !important;
    color: black !important;
}

/* Button */

.stButton > button {
    width: 100%;
    height: 50px;
    border-radius: 10px;
    background-color: #1d3557;
    color: white;
    font-size: 18px;
    font-weight: bold;
    border: none;
}

/* Metric Cards */

[data-testid="metric-container"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.08);
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.markdown(
    '<p class="title">Diabetes Prediction System</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Machine Learning Prediction using Support Vector Classification</p>',
    unsafe_allow_html=True
)

st.markdown("---")

# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

@st.cache_data
def load_data():

    from sklearn.datasets import load_breast_cancer

    diabetes = load_breast_cancer()

    X = pd.DataFrame(
        diabetes.data,
        columns=diabetes.feature_names
    )

    y = pd.Series(diabetes.target)

    return X, y, diabetes

X, y, diabetes = load_data()

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# FEATURE SCALING
# ---------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

@st.cache_resource
def train_model():

    model = SVC(
        kernel='rbf',
        C=1.0,
        gamma='scale',
        probability=True,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    return model

model = train_model()

# ---------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go To",
    [
        "Prediction",
        "Visualizations",
        "Model Performance",
        "Dataset"
    ]
)

# ===================================================
# PREDICTION PAGE
# ===================================================

if page == "Prediction":

    st.header("Diabetes Prediction")

    st.write("Enter patient details below:")

    feature_names = {
        "mean radius": "Glucose Level",
        "mean texture": "Blood Pressure",
        "mean perimeter": "Insulin",
        "mean area": "BMI",
        "mean smoothness": "Skin Thickness",
        "mean compactness": "Age",
        "mean concavity": "Pregnancies",
        "mean concave points": "Diabetes Pedigree Function"
    }

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        input_data = {}

        selected_features = list(X.columns[:8])

        for i, column in enumerate(selected_features):

            label = feature_names.get(column, column)

            mean_value = int(X[column].mean())

            if i % 2 == 0:

                with col1:

                    value = st.number_input(
                        label,
                        value=mean_value,
                        step=1
                    )

            else:

                with col2:

                    value = st.number_input(
                        label,
                        value=mean_value,
                        step=1
                    )

            input_data[column] = value

        # Remaining columns

        for column in X.columns[8:]:

            input_data[column] = float(X[column].mean())

        submit = st.form_submit_button(
            "Predict Diabetes"
        )

    if submit:

        input_df = pd.DataFrame([input_data])

        input_scaled = scaler.transform(input_df)

        prediction = model.predict(input_scaled)

        probability = model.predict_proba(input_scaled)

        st.markdown("---")

        st.subheader("Prediction Result")

        if prediction[0] == 1:

            st.error("High Diabetes Risk Detected")

        else:

            st.success("Low Diabetes Risk Detected")

        # Probability Table

        st.write("### Prediction Probability")

        prob_df = pd.DataFrame({
            "Class": ["Low Risk", "High Risk"],
            "Probability": probability[0]
        })

        st.dataframe(prob_df)

# ===================================================
# VISUALIZATION PAGE
# ===================================================

elif page == "Visualizations":

    st.header("Data Visualizations")

    tab1, tab2, tab3 = st.tabs([
        "Distribution",
        "Correlation",
        "Feature Importance"
    ])

    # DISTRIBUTION

    with tab1:

        feature = st.selectbox(
            "Select Feature",
            X.columns
        )

        fig1, ax1 = plt.subplots(figsize=(10, 5))

        sns.histplot(
            X[feature],
            kde=True,
            ax=ax1,
            color="skyblue"
        )

        plt.title(feature)

        st.pyplot(fig1)

    # CORRELATION

    with tab2:

        fig2, ax2 = plt.subplots(figsize=(10, 6))

        correlation = X.corr()

        sns.heatmap(
            correlation,
            cmap="Blues",
            ax=ax2
        )

        st.pyplot(fig2)

    # FEATURE IMPORTANCE

    with tab3:

        importance = np.abs(model.coef_[0])

        feat_df = pd.DataFrame({
            "Feature": X.columns,
            "Importance": importance
        }).sort_values(
            by="Importance",
            ascending=False
        ).head(10)

        fig3, ax3 = plt.subplots(figsize=(10, 5))

        sns.barplot(
            x="Importance",
            y="Feature",
            data=feat_df,
            ax=ax3
        )

        st.pyplot(fig3)

# ===================================================
# MODEL PERFORMANCE
# ===================================================

elif page == "Model Performance":

    st.header("Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Accuracy", f"{accuracy:.2f}")

    with col2:
        st.metric("Training Samples", len(X_train))

    with col3:
        st.metric("Testing Samples", len(X_test))

    # CONFUSION MATRIX

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig4, ax4 = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax4
    )

    st.pyplot(fig4)

    # CLASSIFICATION REPORT

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df)

# ===================================================
# DATASET PAGE
# ===================================================

elif page == "Dataset":

    st.header("Dataset Overview")

    st.subheader("Dataset Preview")

    st.dataframe(X.head())

    st.subheader("Dataset Shape")

    st.write(f"Rows: {X.shape[0]}")
    st.write(f"Columns: {X.shape[1]}")

    st.subheader("Statistical Summary")

    st.dataframe(X.describe())

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <center>
        <h4>
            Developed using Streamlit & SVC Machine Learning
        </h4>
    </center>
    """,
    unsafe_allow_html=True
)