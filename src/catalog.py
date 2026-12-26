MODEL_LABELS = {
    "baseline": "TF-IDF + Logistic Regression",
    "linear_svm": "TF-IDF + Linear SVM",
    "naive_bayes": "TF-IDF + Complement NB",
    "knn": "TF-IDF + KNN",
    "random_forest": "TF-IDF/SVD + Random Forest",
    "gradient_boosting": "TF-IDF/SVD + Histogram Gradient Boosting",
    "mlp": "TF-IDF/SVD + MLP",
    "cnn": "CNN",
    "bilstm": "BiLSTM",
    "phobert": "PhoBERT-base-v2",
}

EXTRA_MODEL_KEYS = ("naive_bayes", "knn", "random_forest", "gradient_boosting", "mlp")
