import streamlit as st
import joblib
import os
import pandas as pd
import plotly.express as px

# File paths
model_path = "models/sentiment_model.pkl"
vectorizer_path = "models/vectorizer.pkl"
data_path = "data/tweets_cleaned.csv"

st.set_page_config(page_title="Sentiment Dashboard", layout="wide")

st.title("📊 Social Media Sentiment Analysis Dashboard")

if os.path.exists(model_path) and os.path.exists(vectorizer_path):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    
    # --- Sidebar for Analysis ---
    st.sidebar.header("User Input")
    user_text = st.sidebar.text_area("Enter text to analyze sentiment:")
    
    if st.sidebar.button("Analyze"):
        if user_text:
            vec = vectorizer.transform([user_text])
            prediction = model.predict(vec)[0]
            
            # Display Result with color coding
            if prediction == "positive":
                st.success(f"Result: {prediction.upper()} ")
            elif prediction == "negative":
                st.error(f"Result: {prediction.upper()} ")
            else:
                st.info(f"Result: {prediction.upper()} ")
        else:
            st.sidebar.warning("Please enter some text.")

    # --- Main Dashboard Visuals ---
    st.subheader("Project Statistics & Insights")
    
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        
        # Row with two columns
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("### Sentiment Distribution")
            # Create Pie Chart
            fig = px.pie(df, names='Sentiment', title='Dataset Sentiment Split',
                         color_discrete_sequence=px.colors.qualitative.Pastel)
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.write("### Raw Data Preview")
            st.dataframe(df.head(10), height=300)
    else:
        st.info("Dataset not found in data/ folder to show charts.")
        
else:
    st.error("Model files not found! Please run train_model.py first.")