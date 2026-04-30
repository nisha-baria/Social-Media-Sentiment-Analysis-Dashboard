import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

os.makedirs('models', exist_ok=True)

data = {
    'Cleaned_Text': [
        # Positive
        'I love this product, it is amazing', 'Great service, happy customer', 
        'Excellent quality and fast delivery', 'Best experience ever',
        'The food was delicious and the service was very fast', 
        'Great experience, will definitely come back again',
        
        # Negative
        'Worst service ever, very bad', 'The app is crashing and frustrating',
        'I hate this product, waste of money', 'Very disappointed with the quality',
        'The delivery was very slow and the staff was rude',
        'This is the worst laptop I have ever used',
        
        # Neutral 
        'I am currently using this laptop for my office work',
        'The package was delivered yesterday',
        'I am at home right now',
        'The movie was okay, nothing special',
        'This is a normal working day',
        'I have a meeting at 5 PM'
    ],
    'Sentiment': [
        'positive', 'positive', 'positive', 'positive', 'positive', 'positive',
        'negative', 'negative', 'negative', 'negative', 'negative', 'negative',
        'neutral', 'neutral', 'neutral', 'neutral', 'neutral', 'neutral'
    ]
}

df = pd.DataFrame(data)

# TF-IDF with N-grams 
vectorizer = TfidfVectorizer(ngram_range=(1, 2)) 
X = vectorizer.fit_transform(df['Cleaned_Text'])
model = LogisticRegression()
model.fit(X, df['Sentiment'])

joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("Success: Model is now balanced and updated!")