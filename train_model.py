import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

data = pd.read_csv('spam.csv',encoding='latin-1'   )
data = data[['v1', 'v2']]
data.columns = ['label', 'message']     

data['label'] = data['label'].map({'ham': 0, 'spam': 1})

model=Pipeline([
    ('vectorizer', CountVectorizer()),
    ('classifier', MultinomialNB())
])


model.fit(data['message'], data['label'])  

joblib.dump(model, 'spam_classifier.pkl')

print("Model trained and saved as 'spam_classifier.pkl'")
print("Training complete. You can now use the model to predict spam messages.")