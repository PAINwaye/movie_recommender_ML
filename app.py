import streamlit as st
import pickle
import requests
import os

from dotenv import load_dotenv

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables
load_dotenv()

# TMDB API Key
api_key = os.getenv("TMDB_API_KEY")

# Load movie data
movies = pickle.load(open('movies.pkl', 'rb'))

# Recompute similarity matrix
cv = CountVectorizer(max_features=5000, stop_words='english')

vectors = cv.fit_transform(movies['tags']).toarray()

similarity = cosine_similarity(vectors)

# Fetch movie poster
def fetch_poster(movie_id):

    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}"

    response = requests.get(url)

    data = response.json()

    # Handle missing posters
    if 'poster_path' in data and data['poster_path']:

        poster_path = data['poster_path']

        full_path = "https://image.tmdb.org/t/p/w500/" + poster_path

        return full_path

    else:
        return "https://via.placeholder.com/500x750?text=No+Image"

# Recommendation function
def recommend(movie):

    movie_index = movies[movies['title'] == movie].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    recommended_posters = []

    for i in movies_list:

        movie_id = movies.iloc[i[0]].movie_id

        recommended_movies.append(
            movies.iloc[i[0]].title
        )

        recommended_posters.append(
            fetch_poster(movie_id)
        )

    return recommended_movies, recommended_posters

# Streamlit page config
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1 {
    text-align: center;
    color: white;
    padding-bottom: 20px;
}

.stSelectbox label {
    color: white !important;
    font-size: 18px;
}

div.stButton > button {
    width: 100%;
    background-color: #E50914;
    color: white;
    border-radius: 10px;
    height: 3em;
    font-size: 18px;
    border: none;
}

div.stButton > button:hover {
    background-color: #ff1f1f;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# Title
st.title("🎬 Movie Recommendation System")

st.markdown(
    "<h4 style='text-align: center; color: gray;'>Find movies similar to your favorites</h4>",
    unsafe_allow_html=True
)

# Movie selection
selected_movie = st.selectbox(
    "Select a Movie",
    movies['title'].values
)

# Recommendation button
if st.button("Recommend Movies"):

    names, posters = recommend(selected_movie)

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.image(posters[0])
        st.caption(names[0])

    with col2:
        st.image(posters[1])
        st.caption(names[1])

    with col3:
        st.image(posters[2])
        st.caption(names[2])

    with col4:
        st.image(posters[3])
        st.caption(names[3])

    with col5:
        st.image(posters[4])
        st.caption(names[4])