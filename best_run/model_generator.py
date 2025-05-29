import os
import pandas as pd
import nltk
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import joblib
nltk.download('stopwords')
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))
print('Stop words loaded:', len(stop_words))

df = pd.read_excel("./data/hazards.xlsx")

df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
df = df[['text', 'hazard-type']]
df.rename(columns={'text': 'description'}, inplace=True)
df.dropna(inplace=True)
df = df[df['description'].str.strip().astype(bool)]

def preprocess(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    # text = re.sub(r'<[^>]+>', '', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

df['cleaned_text'] = df['description'].apply(preprocess)

le = LabelEncoder()

tfidf = TfidfVectorizer(max_features=5000)


hazard_counts = df['hazard-type'].value_counts()
valid_hazards = hazard_counts[hazard_counts >= 2].index
df = df[df['hazard-type'].isin(valid_hazards)]

df['label'] = le.fit_transform(df['hazard-type'])
label_map = dict(zip(le.classes_, le.transform(le.classes_)))
print("Updated Label Mapping:", label_map)

X = tfidf.fit_transform(df['cleaned_text']).toarray()
y = df['label']

print('Training model...')
model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
model.fit(X, y)

print('Model training completed.')

os.makedirs('modelgen', exist_ok=True)
joblib.dump(model, 'modelgen/hazard_classification_model.pkl')
joblib.dump(tfidf, 'modelgen/tfidf_vectorizer.pkl')
joblib.dump(label_map, 'modelgen/label_map.pkl')
print("Model and vectorizer saved successfully.")

