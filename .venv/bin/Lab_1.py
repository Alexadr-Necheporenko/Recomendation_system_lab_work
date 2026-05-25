import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error

if not os.path.exists("ratings.csv"):

    np.random.seed(42)

    users = np.arange(1, 21)
    movies = np.arange(1, 16)

    data = []

    for user in users:
        for movie in movies:

            if np.random.rand() > 0.4:

                rating = np.random.randint(1, 6)

                data.append([user, movie, rating])

    ratings_df = pd.DataFrame(
        data,
        columns=["userId", "movieId", "rating"]
    )

    movies_df = pd.DataFrame({
        "movieId": movies,
        "title": [f"Movie {i}" for i in movies]
    })

    ratings_df.to_csv("ratings.csv", index=False)
    movies_df.to_csv("movies.csv", index=False)

ratings = pd.read_csv("ratings.csv")
movies = pd.read_csv("movies.csv")

print("\n=== Ratings ===\n")
print(ratings.head())

# TRAIN / TEST
train, test = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

# USER-MOVIE MATRIX
matrix = train.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
).fillna(0)

# SIMILARITY
user_sim = cosine_similarity(matrix)
item_sim = cosine_similarity(matrix.T)

# USER-BASED PREDICTION
def predict_user(user_id, movie_id):

    if movie_id not in matrix.columns:
        return 0

    user_idx = matrix.index.get_loc(user_id)

    movie_ratings = matrix[movie_id]

    sim_scores = user_sim[user_idx]

    mask = movie_ratings > 0

    denominator = np.sum(sim_scores[mask])

    if denominator == 0:
        return 0

    prediction = np.dot(
        sim_scores[mask],
        movie_ratings[mask]
    ) / denominator

    return prediction

# ITEM-BASED PREDICTION
def predict_item(user_id, movie_id):

    if movie_id not in matrix.columns:
        return 0

    user_ratings = matrix.loc[user_id]

    sim_scores = item_sim[
        matrix.columns.get_loc(movie_id)
    ]

    mask = user_ratings > 0

    denominator = np.sum(sim_scores[mask])

    if denominator == 0:
        return 0

    prediction = np.dot(
        sim_scores[mask],
        user_ratings[mask]
    ) / denominator

    return prediction

# RMSE
def evaluate(model):

    predictions = []
    actuals = []

    for _, row in test.iterrows():

        user_id = row["userId"]
        movie_id = row["movieId"]
        actual = row["rating"]

        if user_id in matrix.index:

            pred = model(user_id, movie_id)

            if not np.isnan(pred):

                predictions.append(pred)
                actuals.append(actual)

    return np.sqrt(
        mean_squared_error(actuals, predictions)
    )

# RECOMMENDATIONS
def recommend_movies(user_id, n=5):

    unseen_movies = []

    for movie_id in matrix.columns:

        if matrix.loc[user_id, movie_id] == 0:

            score = predict_item(user_id, movie_id)

            unseen_movies.append((movie_id, score))

    unseen_movies.sort(key=lambda x: x[1], reverse=True)

    print(f"\n=== Recommendations for User {user_id} ===\n")

    for movie_id, score in unseen_movies[:n]:

        title = movies.loc[
            movies["movieId"] == movie_id,
            "title"
        ].values[0]

        print(f"{title} | Predicted rating: {score:.2f}")

# RESULTS
rmse_user = evaluate(predict_user)
rmse_item = evaluate(predict_item)

print("\n=== RMSE ===")
print(f"User-based: {rmse_user:.4f}")
print(f"Item-based: {rmse_item:.4f}")

# TEST
recommend_movies(user_id=1)