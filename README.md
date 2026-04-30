# Social Media Sentiment Analysis Dashboard 📊

## Project Overview
This project is an industry-oriented Machine Learning tool that analyzes social media sentiments (Positive, Negative, Neutral) in real-time. It helps brands monitor customer feedback and reputation using NLP.

## Tech Stack
- **Language:** Python
- **Machine Learning:** Scikit-learn (Logistic Regression)
- **NLP:** TF-IDF Vectorization
- **Dashboard:** Streamlit
- **Visualization:** Plotly

## Folder Structure
- `app/`: Contains the Streamlit dashboard code.
- `data/`: Contains the synthetic dataset.
- `models/`: Contains trained model and vectorizer (.pkl files).
- `notebooks/`: Jupyter Notebook for experiments.
- `src/`: Core Python scripts for training.

## How to Run
1. Install requirements: `pip install -r requirements.txt`
2. Train the model: `python src/train_model.py`
3. Run Dashboard: `streamlit run app/main.py`

## Mentor
Special thanks to my mentor **Umesh Yadhav** for the guidance.