import streamlit as st
import pandas as pd
import joblib

# =========================
# LOAD DATA + MODELS
# =========================

df_final = joblib.load("final_df.pkl")

visitmode_hgb_pipeline = joblib.load("visitmode_hgb_pipeline.pkl")
rating_pipeline = joblib.load("rating_pipeline.pkl")
recommendation_regression_pipeline = joblib.load("recommendation_regression_pipeline.pkl")
nn_model = joblib.load("nn_model.pkl")

st.set_page_config(page_title="Tourism Experience Analytics", layout="wide")
st.title("Tourism Experience Analytics System")

# ============================================================
# SECTION 1 — VISIT MODE CLASSIFICATION
# ============================================================

st.header("Visit Mode Prediction")

with st.form("classification_form"):

    VisitYear = st.number_input("Visit Year", 2010, 2035, 2024)
    VisitMonth = st.number_input("Visit Month", 1, 12, 6)
    Rating = st.slider("User Given Rating", 1.0, 5.0, 4.0)

    Continent = st.selectbox("Continent", sorted(df_final["Continent"].dropna().unique()))
    Region = st.selectbox("Region", sorted(df_final["Region"].dropna().unique()))
    Country = st.selectbox("Country", sorted(df_final["Country"].dropna().unique()))
    Attraction = st.selectbox("Attraction", sorted(df_final["Attraction"].dropna().unique()))

    UserAvgRating = st.number_input("User Average Rating", 1.0, 5.0, 4.0)
    UserTotalVisits = st.number_input("User Total Visits", 0, 100, 5)
    AttractionPopularity = st.number_input("Attraction Popularity", 0.0, 1.0, 0.5)
    AttractionAvgRating = st.number_input("Attraction Avg Rating", 1.0, 5.0, 4.2)
    RatingDeviation = st.number_input("Rating Deviation", 0.0, 2.0, 0.3)

    VisitSeason = st.selectbox("Visit Season", sorted(df_final["VisitSeason"].dropna().unique()))
    UserLoyalty = st.selectbox("User Loyalty", sorted(df_final["UserLoyalty"].dropna().unique()))

    submitted_class = st.form_submit_button("Predict Visit Mode")

if submitted_class:

    X_class = pd.DataFrame([{
        'VisitYear': VisitYear,
        'VisitMonth': VisitMonth,
        'Rating': Rating,
        'Continent': Continent,
        'Region': Region,
        'Country': Country,
        'Attraction': Attraction,
        'UserAvgRating': UserAvgRating,
        'UserTotalVisits': UserTotalVisits,
        'AttractionPopularity': AttractionPopularity,
        'AttractionAvgRating': AttractionAvgRating,
        'RatingDeviation': RatingDeviation,
        'VisitSeason': VisitSeason,
        'UserLoyalty': UserLoyalty
    }])

    visit_mode = visitmode_hgb_pipeline.predict(X_class)[0]
    st.success(f"Predicted Visit Mode: {visit_mode}")

# ============================================================
# SECTION 2 — RATING REGRESSION
# ============================================================

st.header("Rating Prediction")

with st.form("regression_form"):

    VisitMode = st.selectbox("Visit Mode", sorted(df_final["VisitMode"].dropna().unique()))
    UserAvgRating_r = st.number_input("User Average Rating", 1.0, 5.0, 4.0, key="reg1")
    UserTotalVisits_r = st.number_input("User Total Visits", 0, 100, 5, key="reg2")
    AttractionPopularity_r = st.number_input("Attraction Popularity", 0.0, 1.0, 0.5, key="reg3")
    VisitSeason_r = st.selectbox("Visit Season", sorted(df_final["VisitSeason"].dropna().unique()), key="reg4")
    UserLoyalty_r = st.selectbox("User Loyalty", sorted(df_final["UserLoyalty"].dropna().unique()), key="reg5")

    submitted_reg = st.form_submit_button("Predict Rating")

if submitted_reg:

    X_reg = pd.DataFrame([{
        "VisitMode": VisitMode,
        "UserAvgRating": UserAvgRating_r,
        "UserTotalVisits": UserTotalVisits_r,
        "AttractionPopularity": AttractionPopularity_r,
        "VisitSeason": VisitSeason_r,
        "UserLoyalty": UserLoyalty_r
    }])

    rating_pred = rating_pipeline.predict(X_reg)[0]
    st.success(f"Predicted Rating: {round(rating_pred, 2)} ⭐")

# ============================================================
# SECTION 3 — ATTRACTION RECOMMENDATION
# ============================================================

st.header("Attraction Recommendation")

with st.form("recommendation_form"):

    VisitYear_rec = st.number_input("Visit Year", 2010, 2035, 2024, key="rec1")
    VisitMonth_rec = st.number_input("Visit Month", 1, 12, 6, key="rec2")

    VisitMode_rec = st.selectbox("Visit Mode", sorted(df_final["VisitMode"].dropna().unique()), key="rec3")

    Continent_rec = st.selectbox("Continent", sorted(df_final["Continent"].dropna().unique()), key="rec4")
    Region_rec = st.selectbox("Region", sorted(df_final["Region"].dropna().unique()), key="rec5")
    Country_rec = st.selectbox("Country", sorted(df_final["Country"].dropna().unique()), key="rec6")

    UserAvgRating_rec = st.number_input("User Average Rating", 1.0, 5.0, 4.0, key="rec7")
    UserTotalVisits_rec = st.number_input("User Total Visits", 0, 100, 5, key="rec8")
    AttractionPopularity_rec = st.number_input("Attraction Popularity", 0.0, 1.0, 0.5, key="rec9")

    VisitSeason_rec = st.selectbox("Visit Season", sorted(df_final["VisitSeason"].dropna().unique()), key="rec10")
    UserLoyalty_rec = st.selectbox("User Loyalty", sorted(df_final["UserLoyalty"].dropna().unique()), key="rec11")

    submitted_rec = st.form_submit_button("Recommend Attractions")

if submitted_rec:

    rec_input = pd.DataFrame([{
        "VisitYear": VisitYear_rec,
        "VisitMonth": VisitMonth_rec,
        "VisitMode": VisitMode_rec,
        "Continent": Continent_rec,
        "Region": Region_rec,
        "Country": Country_rec,
        "UserAvgRating": UserAvgRating_rec,
        "UserTotalVisits": UserTotalVisits_rec,
        "AttractionPopularity": AttractionPopularity_rec,
        "VisitSeason": VisitSeason_rec,
        "UserLoyalty": UserLoyalty_rec
    }])

    rec_features = [
        'VisitYear', 'VisitMonth', 'VisitMode',
        'Continent', 'Region', 'Country',
        'UserAvgRating', 'UserTotalVisits',
        'AttractionPopularity',
        'VisitSeason', 'UserLoyalty'
    ]

    rec_vector = recommendation_regression_pipeline.named_steps["preprocessor"].transform(
        rec_input[rec_features]
    )

    distances, indices = nn_model.kneighbors(rec_vector)
    recommended = df_final.iloc[indices[0]]["Attraction"].unique()[:5]

    st.subheader("Recommended Attractions")
    for r in recommended:
        st.write("•", r)