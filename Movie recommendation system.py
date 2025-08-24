import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# sample movie dataset
data = {
    'title': [
        'The Dark Knight', 'Inception', 'Interstellar',
        'The Prestige', 'Titanic', 'Avatar',
        'The Avengers', 'Iron Man', 'Doctor Strange'
    ],
    'genre': [
        'Action Crime Drama', 'Action Sci-Fi Thriller', 'Adventure Drama Sci-Fi',
        'Drama Mystery Sci-Fi', 'Drama Romance', 'Action Adventure Fantasy',
        'Action Sci-Fi', 'Action Adventure Sci-Fi', 'Action Fantasy Sci-Fi'
    ]
}

df = pd.DataFrame(data)

# feature extraction
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['genre'])

# similarity calculation
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# function to get recommendations
def recommend_movie(title, df=df, cosine_sim=cosine_sim):
    if title not in df['title'].values:
        return "Movie not found in database!"
    
    idx = df[df['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:4]  # top 3 recommendations
    
    movie_indices = [i[0] for i in sim_scores]
    return df['title'].iloc[movie_indices]

# test
print("If you liked 'Inception', you may also like:")
print(recommend_movie("Inception"))
