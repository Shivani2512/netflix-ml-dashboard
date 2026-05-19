# =========================================
# IMPORT REQUIRED LIBRARIES
# =========================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Netflix ML Prediction Dashboard",
    page_icon="🎬",
    layout="wide"
)

# =========================================
# CUSTOM NETFLIX STYLE
# =========================================

st.markdown(
    """
    <style>

    .stApp {
        background-image: url("https://upload.wikimedia.org/wikipedia/commons/0/08/Netflix_2015_logo.svg");
        background-repeat: no-repeat;
        background-position: center;
        background-attachment: fixed;
        background-size: 350px;
    }

    .stApp::before {
        content: "";
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background-color: rgba(0,0,0,0.93);
        z-index: -1;
    }

    h1, h2, h3, h4 {
        color: white;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #E50914, #B20710);
        padding: 20px;
        border-radius: 15px;
        text-align: center;
        color: white;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.5);
    }

    </style>
    """,
    unsafe_allow_html=True
)

# =========================================
# TITLE
# =========================================

st.title("🎬 Netflix Rating Prediction Using Machine Learning")

st.markdown("""
### 🤖 AI Powered Predictive Analytics Dashboard

This project predicts Netflix content ratings using:

- Random Forest Machine Learning Algorithm
- Feature Engineering
- Data Preprocessing
- Confusion Matrix Evaluation
- Feature Importance Analysis
- Interactive AI Predictions
""")

# =========================================
# LOAD DATASET
# =========================================

df = pd.read_csv("../dataset/netflix.csv")

# =========================================
# SELECT IMPORTANT COLUMNS
# =========================================

df = df[
    [
        'type',
        'release_year',
        'country',
        'duration',
        'listed_in',
        'rating'
    ]
]

# =========================================
# HANDLE MISSING VALUES
# =========================================

df.fillna("Unknown", inplace=True)

# =========================================
# CLEAN DURATION COLUMN
# =========================================

df['duration'] = df['duration'].str.extract(r'(\d+)')

df['duration'] = pd.to_numeric(
    df['duration'],
    errors='coerce'
)

# =========================================
# REMOVE NULL VALUES
# =========================================

df.dropna(inplace=True)

# =========================================
# SAVE ORIGINAL DATAFRAME
# =========================================

original_df = df.copy()

# =========================================
# LABEL ENCODING
# =========================================

le_type = LabelEncoder()
le_country = LabelEncoder()
le_genre = LabelEncoder()
le_rating = LabelEncoder()

df['type'] = le_type.fit_transform(df['type'])

df['country'] = le_country.fit_transform(df['country'])

df['listed_in'] = le_genre.fit_transform(df['listed_in'])

df['rating'] = le_rating.fit_transform(df['rating'])

# =========================================
# FEATURES & TARGET
# =========================================

X = df.drop('rating', axis=1)

y = df['rating']

# =========================================
# TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================
# TRAIN MODEL
# =========================================

model = RandomForestClassifier()

model.fit(X_train, y_train)

# =========================================
# MAKE PREDICTIONS
# =========================================

y_pred = model.predict(X_test)

# =========================================
# MODEL ACCURACY
# =========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

# =========================================
# KPI CARDS
# =========================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "🤖 Model Accuracy",
    f"{accuracy*100:.2f}%"
)

col2.metric(
    "📊 Dataset Records",
    original_df.shape[0]
)

col3.metric(
    "🎯 Algorithm",
    "Random Forest"
)

st.markdown("---")

# =========================================
# SIDEBAR FILTERS
# =========================================

st.sidebar.title("🎛 Prediction Filters")

selected_type = st.sidebar.selectbox(
    "🎬 Select Content Type",
    le_type.classes_
)

selected_country = st.sidebar.selectbox(
    "🌍 Select Country",
    le_country.classes_
)

selected_genre = st.sidebar.selectbox(
    "🎭 Select Genre",
    le_genre.classes_
)

selected_year = st.sidebar.slider(
    "📅 Select Release Year",
    min_value=1950,
    max_value=2025,
    value=2020,
    help="Drag slider to choose release year"
)

selected_duration = st.sidebar.slider(
    "⏱ Select Duration (Minutes)",
    min_value=1,
    max_value=300,
    value=90,
    help="Adjust duration using slider"
)

# =========================================
# CREATE TABS
# =========================================

tab1, tab2, tab3 = st.tabs([
    "🤖 AI Insights",
    "📊 Model Performance",
    "🎯 Prediction System"
])

# =========================================
# TAB 1 - AI INSIGHTS
# =========================================

with tab1:

    st.subheader("🔥 Advanced Netflix AI Insights")

    col4, col5 = st.columns(2)

    # =====================================
    # TOP GENRES
    # =====================================

    with col4:

        st.subheader("🎭 Most Popular Netflix Genres")

        genre_counts = original_df[
            'listed_in'
        ].value_counts().head(10)

        fig = px.bar(
            x=genre_counts.values,
            y=genre_counts.index,
            orientation='h',
            color=genre_counts.values,
            title="Top 10 Genres"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.info(
            "Insight: Drama and International genres dominate Netflix."
        )

    # =====================================
    # DURATION DISTRIBUTION
    # =====================================

    with col5:

        st.subheader("⏱ Duration Distribution")

        fig = px.histogram(
            original_df,
            x='duration',
            nbins=30,
            title="Content Duration Analysis"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.info(
            "Insight: Most Netflix content ranges between 80–120 minutes."
        )

    st.markdown("---")

    col6, col7 = st.columns(2)

    # =====================================
    # COUNTRY ANALYSIS
    # =====================================

    with col6:

        st.subheader("🌍 Top Content Producing Countries")

        country_counts = original_df[
            'country'
        ].value_counts().head(10)

        fig = px.treemap(
            names=country_counts.index,
            parents=[""] * len(country_counts),
            values=country_counts.values,
            title="Top 10 Countries"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # =====================================
    # RELEASE YEAR TREND
    # =====================================

    with col7:

        st.subheader("📈 Netflix Growth Trend")

        year_data = original_df[
            'release_year'
        ].value_counts().sort_index()

        fig = px.area(
            x=year_data.index,
            y=year_data.values,
            title="Netflix Content Growth"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.info(
            "Insight: Netflix content rapidly increased after 2015."
        )

# =========================================
# TAB 2 - MODEL PERFORMANCE
# =========================================

with tab2:

    st.subheader("📊 Machine Learning Model Evaluation")

    st.success(
        f"Random Forest Accuracy: {accuracy*100:.2f}%"
    )

    st.markdown("---")

    col8, col9 = st.columns(2)

    # =====================================
    # CONFUSION MATRIX
    # =====================================

    with col8:

        st.subheader("🔥 Confusion Matrix")

        cm = confusion_matrix(
            y_test,
            y_pred
        )

        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Reds',
            ax=ax
        )

        st.pyplot(fig)

    # =====================================
    # FEATURE IMPORTANCE
    # =====================================

    with col9:

        st.subheader("📌 Feature Importance")

        importance = model.feature_importances_

        feature_df = pd.DataFrame({
            'Feature': X.columns,
            'Importance': importance
        })

        feature_df = feature_df.sort_values(
            by='Importance',
            ascending=False
        )

        fig = px.bar(
            feature_df,
            x='Importance',
            y='Feature',
            orientation='h',
            color='Importance',
            title='Important Features'
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("📋 Classification Report")

    report = classification_report(
        y_test,
        y_pred
    )

    st.text(report)

# =========================================
# TAB 3 - PREDICTION SYSTEM
# =========================================

with tab3:

    st.subheader("🎯 Netflix Rating Prediction System")

    st.info(
        "Fill the content details using the sidebar filters and click predict."
    )

    # =====================================
    # ENCODE USER INPUTS
    # =====================================

    type_encoded = le_type.transform(
        [selected_type]
    )[0]

    country_encoded = le_country.transform(
        [selected_country]
    )[0]

    genre_encoded = le_genre.transform(
        [selected_genre]
    )[0]

    # =====================================
    # PREDICTION BUTTON
    # =====================================

    if st.button("🚀 Predict Netflix Rating"):

        input_data = pd.DataFrame(
            [[
                type_encoded,
                selected_year,
                country_encoded,
                selected_duration,
                genre_encoded
            ]],
            columns=X.columns
        )

        prediction = model.predict(
            input_data
        )

        predicted_rating = le_rating.inverse_transform(
            prediction
        )[0]

        st.success(
            f"🎯 Predicted Netflix Rating: {predicted_rating}"
        )

        st.balloons()

# =========================================
# FOOTER
# =========================================

st.markdown("---")

st.markdown(
    """
    <center>
    <h3>
    Developed by S.SHIVANI 🚀 | AIML Student
    </h3>
    </center>
    """,
    unsafe_allow_html=True
)