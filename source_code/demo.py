import pandas as pd
import re
import nltk
import pickle
from nltk.corpus import stopwords
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
df = pd.read_csv(
    r"C:\Users\HP\Desktop\projects_doing_vs_code\data\spam.csv",
    encoding="latin-1",
    usecols=['v1', 'v2']
)

# 2. Rename columns
df = df.rename(columns={'v1': 'label', 'v2': 'message'})

# 3. Encode labels
encoder = LabelEncoder()
df['label'] = encoder.fit_transform(df['label'])  # ham=0, spam=1

# 4. Clean text
#nltk.download("stopwords")
#nltk.download("punkt")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)  # keep only letters
    words = nltk.word_tokenize(text)
    words = [w for w in words if w not in stopwords.words("english")]
    return " ".join(words)

df['message'] = df['message'].apply(clean_text)

# 5. Feature extraction
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['message']).toarray()
y = df['label']

# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# 8. Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 9. Save model & vectorizer
pickle.dump(model, open(r"C:\Users\HP\Desktop\projects_doing_vs_code\source_code\spam_model.pkl", "wb"))
pickle.dump(tfidf, open(r"C:\Users\HP\Desktop\projects_doing_vs_code\source_code\vectorizer.pkl", "wb"))


print("✅ Model and vectorizer saved successfully!")
