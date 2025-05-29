import os
import pandas as pd
import re
import nltk
import joblib

# Download required NLTK data
nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

# Define paths
folder = 'models'
output_folder = 'results'
test_set = './data/Hazards_UNLABELLED_TEST.csv'

# Load trained models and vectorizer
model = joblib.load(f'{folder}/hazard_classification_model.pkl')
tfidf = joblib.load(f'{folder}/tfidf_vectorizer.pkl')
label_map = joblib.load(f'{folder}/label_map.pkl')

def preprocess(text):
    """Clean and preprocess text data"""
    text = text.lower()
    text = re.sub(r'\d+', '', text)  # Remove digits
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = re.sub(r'<[^>]+>', '', text)  # Remove HTML tags
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]  # Remove stopwords
    return ' '.join(tokens)

# Load and clean test data
df = pd.read_csv(test_set)
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
df = df[['ID', 'text']]
df.rename(columns={'text': 'description'}, inplace=True)
df.dropna(inplace=True)
df = df[df['description'].str.strip().astype(bool)]

# Preprocess text data
df['cleaned_text'] = df['description'].apply(preprocess)

# Transform text using trained TF-IDF vectorizer
X = tfidf.transform(df['cleaned_text']).toarray()

# Make predictions using trained model
y_pred = model.predict(X)

# Create reverse label mapping and decode predictions
inv_label_map = {v: k for k, v in label_map.items()}
df['hazard'] = [inv_label_map[int(label)] for label in y_pred]

# Save results to CSV
result_df = df[['ID', 'hazard']]
os.makedirs(output_folder, exist_ok=True)
result_df.to_csv(f'{output_folder}/result_main.csv', index=False)
print("Process completed successfully!")
