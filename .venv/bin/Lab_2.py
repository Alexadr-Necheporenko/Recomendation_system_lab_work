import pandas as pd
import numpy as np
import os
from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split
from surprise import accuracy

if not os.path.exists("ratings.csv"):
    print("Файл не знайдено — генеруємо тестові дані...")

    np.random.seed(42)
    users = np.arange(1, 21)
    movies = np.arange(1, 16)

    data = []
    for user in users:
        for movie in movies:
            if np.random.rand() > 0.4:
                rating = np.random.randint(1, 6)
                data.append([user, movie, rating])

    ratings_df = pd.DataFrame(data, columns=["userId", "movieId", "rating"])
    ratings_df["timestamp"] = 111111111

    ratings_df.to_csv("ratings.csv", index=False)

ratings_df = pd.read_csv("ratings.csv")

print("Перші рядки датасету:")
print(ratings_df.head())

print("\nСтатистика:")
print(ratings_df.describe())

reader = Reader(rating_scale=(ratings_df['rating'].min(), ratings_df['rating'].max()))
data = Dataset.load_from_df(ratings_df[['userId', 'movieId', 'rating']], reader)

# train
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

# 5. SVD
algo = SVD(
    n_factors=50,   # латентні фактори
    n_epochs=20,    # кількість ітерацій
    lr_all=0.005,   # швидкість навчання
    reg_all=0.02    # регуляризація
)

algo.fit(trainset)

# 6. Оцінка
predictions = algo.test(testset)

rmse = accuracy.rmse(predictions)
mae = accuracy.mae(predictions)

print("\nRMSE:", rmse)
print("MAE:", mae)

# 7. Рекомендації
def get_top_n_recommendations(user_id, n=10):
    all_movies = ratings_df['movieId'].unique()
    user_rated = ratings_df[ratings_df['userId'] == user_id]['movieId']

    movies_to_predict = [m for m in all_movies if m not in user_rated.values]

    predictions = [
        (movie, algo.predict(user_id, movie).est)
        for movie in movies_to_predict
    ]

    predictions.sort(key=lambda x: x[1], reverse=True)

    return predictions[:n]

# приклад
user_id = 1
recs = get_top_n_recommendations(user_id)

print(f"\nТоп рекомендацій для користувача {user_id}:")
for movie, rating in recs:
    print(f"Фільм {movie} → прогноз: {rating:.2f}")

# 8. Експерименти
print("\n=== ЕКСПЕРИМЕНТИ ===")

for factors in [10, 30, 50, 100]:
    model = SVD(n_factors=factors)
    model.fit(trainset)
    preds = model.test(testset)
    rmse_val = accuracy.rmse(preds, verbose=False)
    print(f"n_factors={factors} → RMSE={rmse_val:.4f}")