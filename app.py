import streamlit as st
import pandas as pd
import numpy as np
import requests
import zipfile
import urllib.request
import os
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# --- CẤU HÌNH TRANG ---
st.set_page_config(page_title="Movie Recommender Pro", layout="wide")

# --- HÀM TẢI VÀ XỬ LÝ DỮ LIỆU ---
@st.cache_resource
def load_and_prepare_data():
    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    if not os.path.exists("ml"):
        urllib.request.urlretrieve(url, "ml.zip")
        with zipfile.ZipFile("ml.zip", 'r') as zip_ref:
            zip_ref.extractall("ml")

    movies = pd.read_csv("ml/ml-latest-small/movies.csv")
    ratings = pd.read_csv("ml/ml-latest-small/ratings.csv")
    
    # Tiền xử lý thể loại (như trong file Colab)
    movies['genres_list'] = movies['genres'].str.split('|')
    all_genres_str = " ".join(movies['genres'].str.replace('|', ' '))
    
    # Tạo ma trận User-Movie (Collaborative Filtering)
    user_movie_matrix = ratings.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)
    
    # Huấn luyện SVD (Dựa trên cấu hình trong Colab của bạn)
    svd = TruncatedSVD(n_components=50, random_state=42)
    latent_matrix = svd.fit_transform(user_movie_matrix)
    
    # Danh sách thể loại duy nhất để người dùng chọn
    genre_list = sorted(list(set([g for sublist in movies['genres_list'] for g in sublist])))

    return user_movie_matrix, latent_matrix, movies, genre_list, all_genres_str

user_movie_matrix, latent_matrix, movies_df, genre_list, all_genres_text = load_and_prepare_data()

# --- HÀM LẤY ẢNH POSTER ---
def get_poster(movie_title):
    api_key = "8265bd1679663a7ea12ac168da84d2e8"
    clean_title = movie_title.split(' (')[0]
    url = f"https://api.themoviedb.org/3/search/movie?api_key={api_key}&query={clean_title}"
    try:
        response = requests.get(url, timeout=5)
        data = response.json()
        if data['results']:
            path = data['results'][0]['poster_path']
            return f"https://image.tmdb.org/t/p/w500/{path}"
    except:
        pass
    return "https://via.placeholder.com/500x750?text=No+Poster"

# --- GIAO DIỆN THANH BÊN ---
st.sidebar.header("🔍 Cấu hình gợi ý")

# Hiển thị Word Cloud thể loại (từ file Colab)
if st.sidebar.checkbox("Hiển thị xu hướng thể loại"):
    wc = WordCloud(width=400, height=200, background_color='black').generate(all_genres_text)
    fig, ax = plt.subplots()
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    st.sidebar.pyplot(fig)

user_id = st.sidebar.number_input("Nhập User ID (1-610):", min_value=1, max_value=610, value=1)
selected_genre = st.sidebar.selectbox("Lọc theo thể loại:", ["Tất cả"] + genre_list)
num_recs = st.sidebar.slider("Số lượng đề xuất:", 4, 20, 8)

predict_button = st.sidebar.button("🚀 Gợi ý ngay")

# --- XỬ LÝ GỢI Ý ---
st.title("🎬 Hệ thống Đề xuất Phim Thông minh")

if predict_button:
    with st.spinner('Đang phân tích sở thích của bạn...'):
        # Thuật toán: Tìm người dùng tương đồng (Collaborative)
        user_idx = user_id - 1
        user_sim = cosine_similarity([latent_matrix[user_idx]], latent_matrix)[0]
        
        # Lấy top 10 người dùng tương đồng nhất
        similar_users = np.argsort(user_sim)[::-1][1:11]
        
        # Tính điểm trung bình cho các phim từ người dùng tương đồng
        ref_ratings = user_movie_matrix.iloc[similar_users].mean(axis=0)
        
        # Loại bỏ các phim người dùng đã xem
        watched_movies = user_movie_matrix.iloc[user_idx]
        recommendations = ref_ratings[watched_movies == 0].sort_values(ascending=False)
        
        # Kết hợp thông tin phim và lọc thể loại
        rec_list = []
        for m_id, score in recommendations.items():
            movie_row = movies_df[movies_df['movieId'] == m_id].iloc[0]
            if selected_genre == "Tất cả" or selected_genre in movie_row['genres_list']:
                rec_list.append({
                    'title': movie_row['title'],
                    'genres': movie_row['genres'].replace('|', ', '),
                    'score': score
                })
            if len(rec_list) >= num_recs:
                break

    # Hiển thị kết quả
    if not rec_list:
        st.warning(f"Không tìm thấy phim '{selected_genre}' nào phù hợp. Hãy thử chọn thể loại khác!")
    else:
        st.subheader(f"Danh sách đề xuất cho Người dùng {user_id}")
        cols = st.columns(4)
        for i, movie in enumerate(rec_list):
            with cols[i % 4]:
                st.image(get_poster(movie['title']), use_container_width=True)
                st.markdown(f"**{movie['title']}**")
                st.caption(f"🎭 {movie['genres']}")
                st.progress(min(float(movie['score'] / 5.0), 1.0), text=f"Độ phù hợp: {movie['score']:.1f}")

else:
    st.info("Hãy chọn User ID và Thể loại ở bên trái, sau đó nhấn nút để xem kết quả.")
    # Hiển thị một số phim phổ biến làm mặc định
    st.subheader("Phim đang phổ biến")
    popular_movies = movies_df.head(4)
    cols = st.columns(4)
    for i, row in popular_movies.iterrows():
        with cols[i]:
            st.image(get_poster(row['title']), use_container_width=True)
            st.write(row['title'])
