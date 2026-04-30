import pandas as pd
data = {
    'Cleaned_Text': [
        'I love this product, it is amazing', 
        'This is the worst service ever', 
        'The movie was okay, nothing special',
        'Feeling very happy today',
        'I am so angry with the delivery delay',
        'Normal day at work'
    ],
    'Sentiment': ['positive', 'negative', 'neutral', 'positive', 'negative', 'neutral']
}

df = pd.DataFrame(data)
df.to_csv("tweets_cleaned.csv", index=False)
print("Dataset 'tweets_cleaned.csv' created successfully!")