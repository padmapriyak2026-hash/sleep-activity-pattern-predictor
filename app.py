import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Sleep Quality Predictor", page_icon="😴")

@st.cache_data
def load_data():
    df = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv", keep_default_na=False)
    df["BMI Category"] = df["BMI Category"].replace("Normal Weight", "Normal")
    df[["Systolic", "Diastolic"]] = df["Blood Pressure"].str.split("/", expand=True).astype(int)
    df = df.drop(columns=["Person ID", "Blood Pressure"]).drop_duplicates()
    df["Sleep_Class"] = df["Quality of Sleep"].apply(
        lambda q: "Low" if q <= 6 else ("Medium" if q == 7 else "High")
    )
    return df

@st.cache_resource
def train_model(df):
    X = df.drop(columns=["Quality of Sleep", "Sleep_Class", "Occupation"])
    y = df["Sleep_Class"]
    X = pd.get_dummies(X, columns=["Gender", "BMI Category", "Sleep Disorder"],
                       drop_first=True, dtype=int)
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X, y)
    return model, list(X.columns)

df = load_data()
model, feature_cols = train_model(df)

st.title("😴 Sleep Quality Predictor")
st.caption("Predicts Low / Medium / High sleep quality from lifestyle and health inputs. "
           "Trained on a small synthetic dataset, so this is a learning project, not medical advice.")

tab1, tab2, tab3 = st.tabs(["Predict", "Data explorer", "Model results"])

with tab1:
    st.subheader("Enter your details")
    c1, c2 = st.columns(2)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.slider("Age", 18, 70, 35)
        sleep_dur = st.slider("Sleep duration (hours)", 4.0, 10.0, 7.0, 0.1)
        activity = st.slider("Physical activity (minutes/day)", 0, 120, 50)
        stress = st.slider("Stress level (1 to 10)", 1, 10, 5)
        daily_steps = st.slider("Daily steps", 1000, 15000, 6000, 100)
    with c2:
        bmi = st.selectbox("BMI category", ["Normal", "Overweight", "Obese"])
        heart_rate = st.slider("Resting heart rate (bpm)", 50, 100, 72)
        systolic = st.slider("Systolic blood pressure", 100, 160, 125)
        diastolic = st.slider("Diastolic blood pressure", 60, 110, 80)
        disorder = st.selectbox("Sleep disorder", ["None", "Insomnia", "Sleep Apnea"])

    if st.button("Predict sleep quality", type="primary"):
        row = pd.DataFrame([{
            "Gender": gender, "Age": age, "Sleep Duration": sleep_dur,
            "Physical Activity Level": activity, "Stress Level": stress,
            "BMI Category": bmi, "Heart Rate": heart_rate, "Daily Steps": daily_steps,
            "Sleep Disorder": disorder, "Systolic": systolic, "Diastolic": diastolic,
        }])
        row = pd.get_dummies(row, columns=["Gender", "BMI Category", "Sleep Disorder"], dtype=int)
        row = row.reindex(columns=feature_cols, fill_value=0)

        pred = model.predict(row)[0]
        probs = pd.Series(model.predict_proba(row)[0], index=model.classes_)

        st.success(f"Predicted sleep quality: **{pred}**")
        st.write("Model confidence for each class:")
        st.bar_chart(probs)

with tab2:
    st.subheader("Cleaned dataset")
    st.write(f"{df.shape[0]} unique rows after removing duplicates.")
    st.dataframe(df.head(20))

    st.subheader("Sleep quality distribution")
    st.bar_chart(df["Quality of Sleep"].value_counts().sort_index())

    st.subheader("Correlation heatmap")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.subheader("Feature importance (Random Forest)")
    imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
    st.bar_chart(imp)

with tab3:
    st.subheader("Model comparison (accuracy)")
    results = pd.DataFrame({
        "Model": ["Logistic Regression", "Decision Tree", "Random Forest"],
        "Single split": [0.963, 1.000, 1.000],
        "5-fold CV": [0.940, 0.939, 0.947],
        "Grouped CV": [0.925, 0.887, 0.932],
    })
    st.table(results)
    st.write("The majority-class baseline is about 43%. Grouped CV keeps near-identical "
             "rows out of both train and test, so it is the most realistic estimate.")
    st.info("Limitations: synthetic data, only 132 unique rows (77 distinct profiles), "
            "so real-world accuracy would likely be lower.")
