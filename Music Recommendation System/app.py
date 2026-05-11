from flask import Flask, render_template, request
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
import webbrowser
import threading
app = Flask(__name__)
df = pd.read_csv('high_popularity_spotify_data.csv')
df.columns = df.columns.str.strip()
required_columns = ['track_name', 'track_artist', 'danceability', 'energy', 'valence', 'tempo']
df = df[required_columns].dropna()
df['track_name_lower'] = df['track_name'].str.lower()
features = ['danceability', 'energy', 'valence', 'tempo']
scaler = MinMaxScaler()
df[features] = scaler.fit_transform(df[features])
similarity = cosine_similarity(df[features])
def recommend(song_name, similarity=similarity):
    song_name_lower = song_name.lower()
    if song_name_lower not in df['track_name_lower'].values:
        return ["Song not found in dataset. Please check spelling or case."]
    
    idx = df[df['track_name_lower'] == song_name_lower].index[0]
    sim_scores = list(enumerate(similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
    recommendations = [(df.loc[i, 'track_name'], df.loc[i, 'track_artist']) for i, _ in sim_scores]
    return recommendations
@app.route('/', methods=['GET', 'POST'])
def home():
    recommendations = []
    song_name = ""
    if request.method == 'POST':
        song_name = request.form['song']
        recommendations = recommend(song_name)
    return render_template('index.html', recommendations=recommendations, song_name=song_name)
def open_browser():
    webbrowser.open_new('http://127.0.0.1:5000/')
if __name__ == '__main__':
    threading.Timer(1.25, open_browser).start()
    app.run(debug=True)
