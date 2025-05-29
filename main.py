import os
import pandas as pd
import re
import nltk
import joblib

print("Starting hazard classification process...")

nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))

folder = 'modelw'
output_folder = 'results'
test_set = './data/Hazards_UNLABELLED_TEST.csv'

print("Loading trained models...")
model = joblib.load(f'{folder}/hazard_classification_model.pkl')
tfidf = joblib.load(f'{folder}/tfidf_vectorizer.pkl')
label_map = joblib.load(f'{folder}/label_map.pkl')
print("Models loaded successfully")

def preprocess(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

print("Loading test data...")
df = pd.read_csv(test_set)
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
df = df[['ID', 'text']]
df.rename(columns={'text': 'description'}, inplace=True)
df.dropna(inplace=True)
df = df[df['description'].str.strip().astype(bool)]
print(f"Loaded {len(df)} records for prediction")

# Preprocess text
print("Preprocessing text data...")
df['cleaned_text'] = df['description'].apply(preprocess)

# Transform using trained TF-IDF
print("Transforming text using TF-IDF vectorizer...")
X = tfidf.transform(df['cleaned_text']).toarray()

# Predict using trained model
print("Making predictions...")
y_pred = model.predict(X)

# Decode labels back to hazard names
# Reverse the label map
inv_label_map = {v: k for k, v in label_map.items()}

# Decode predicted labels
print("Decoding predicted labels...")
df['hazard'] = [inv_label_map[int(label)] for label in y_pred]

# Save final result
print("Saving results...")
result_df = df[['ID', 'hazard']]
os.makedirs(output_folder, exist_ok=True)
result_df.to_csv(f'{output_folder}/result_main.csv', index=False)
print("Saved result to result_main.csv")
print("Process completed successfully!")