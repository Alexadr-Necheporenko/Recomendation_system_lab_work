import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("movies.csv")

print("\n================ DATASET INFO ================\n")

print("Перші 5 рядків:\n")
print(df.head())

print("\nКількість фільмів:", len(df))

print("\nНазви колонок:")
print(df.columns)

print("\n================================================")

df["genres"] = df["genres"].fillna("")
df["genres"] = df["genres"].str.replace("|", " ", regex=False)
print("\n=========== PROCESSED GENRES ===========\n")
print(df["genres"].head())

# TF-IDF ВЕКТОРИЗАЦІЯ

vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df["genres"])
print("\n=========== TF-IDF MATRIX ===========\n")
print("Розмір матриці:")
print(tfidf_matrix.shape)

# ОБЧИСЛЕННЯ COSINE SIMILARITY

cosine_sim = cosine_similarity(tfidf_matrix)
print("\n=========== SIMILARITY MATRIX ===========\n")
print("Розмір матриці схожості:")
print(cosine_sim.shape)

# Візуалізація перших 15 фільмів
plt.figure(figsize=(10, 8))
sns.heatmap(
    cosine_sim[:15, :15],
    cmap="Blues"
)

plt.title("Cosine Similarity Heatmap")
plt.xlabel("Movies")
plt.ylabel("Movies")
plt.show()

# СТВОРЕННЯ ІНДЕКСІВ
indices = pd.Series(df.index, index=df["title"]).drop_duplicates()

# ФУНКЦІЯ РЕКОМЕНДАЦІЙ
def get_recommendations(title, top_n=5):
    if title not in indices:
        print("Фільм не знайдено!")
        return
    idx = indices[title]
    similarity_scores = list(enumerate(cosine_sim[idx]))
    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )
    similarity_scores = similarity_scores[1:top_n + 1]

    print("\n========================================")
    print(f"Рекомендації для: {title}")
    print("========================================\n")

    for i, score in similarity_scores:

        print(f"Фільм: {df['title'].iloc[i]}")
        print(f"Жанри: {df['genres'].iloc[i]}")
        print(f"Similarity Score: {score:.4f}")

        print("----------------------------------------")
# ТЕСТУВАННЯ СИСТЕМИ

movie_name = "Cure, The (1995)"
get_recommendations(movie_name)

# TF-IDF FEATURES
print("\n=========== TF-IDF FEATURES ===========\n")
features = vectorizer.get_feature_names_out()
print(features)
print("\nКількість ознак:", len(features))