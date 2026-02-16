import json
import mlflow
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
import nltk
from nltk.corpus import stopwords
import re

#---------------------------------------------------------------------------------------------------------
# Загрузка русских стоп-слов
nltk.download('stopwords', quiet=True)
russian_stopwords = set(stopwords.words('russian'))

#---------------------------------------------------------------------------------------------------------
def load_jsonl(file_path):
    """Загрузка данных"""
    
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    
    return pd.DataFrame(data)

#---------------------------------------------------------------------------------------------------------
def preprocess_text(text):
    """Обработка текста"""
    
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    
    words = text.split()
    words = [word for word in words if word not in russian_stopwords]
    
    return ' '.join(words)

#---------------------------------------------------------------------------------------------------------
# MLflow начальная настройка
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Kinopoisk Sentiment")

# Загрузка и предобработка данных
df = load_jsonl('kinopoisk.jsonl')
df['processed_content'] = df['content'].apply(preprocess_text)

# Деление данных на train и test
X_train, X_test, y_train, y_test = train_test_split(
    df['processed_content'], df['grade3'], test_size=0.2, random_state=42
)

# Модель TfidfVectorizer
vectorizer  = TfidfVectorizer(max_features=10000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

#---------------------------------------------------------------------------------------------------------
# Запуск MLflow

print("\nTracking URI:      ", mlflow.get_tracking_uri())
print("Active experiment: ", mlflow.get_experiment_by_name("Kinopoisk Sentiment"))

with mlflow.start_run(run_name="LogReg_TFIDF"):

    # Модель LogisticRegression
    model = LogisticRegression(max_iter=1000, random_state=42)
    
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    #---------------------------------------------------------------------------------------------------------
    # Метрики    
    accuracy  = accuracy_score(  y_test, y_pred)
    precision = precision_score( y_test, y_pred, average='weighted')
    recall    = recall_score(    y_test, y_pred, average='weighted')
    f1_score  = f1_score(        y_test, y_pred, average='weighted')

    print('\n--- Метрики ---')
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1_score:  {f1_score:.4f}")

    print('\n--- classification_report ---')
    print(classification_report(y_test, y_pred))

    #---------------------------------------------------------------------------------------------------------
    # Блок MLflow

    # Log params
    mlflow.log_param("vectorizer", "TfidfVectorizer")
    mlflow.log_param("classifier", "LogisticRegression")
    mlflow.log_param("max_features", 10000)
    
    # Log metrics
    mlflow.log_metric("accuracy",  accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall",    recall)
    mlflow.log_metric("f1_score",  f1_score)

    # Log model
    # mlflow.sklearn.log_model(model, "model")
    mlflow.sklearn.log_model(model, name="model")

    # Get the run ID
    run_id = mlflow.active_run().info.run_id
    print(f"MLflow Run ID: {run_id}")
    