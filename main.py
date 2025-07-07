import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Load dataset
df = pd.read_csv('c:/Users/nikit/Downloads/netflix_titles.csv')


print(df.shape)
# Drop duplicates
df.drop_duplicates(inplace=True)

# Convert 'date_added' to datetime
df['date_added'] = pd.to_datetime(df['date_added'].str.strip(), errors='coerce')


# Fill missing values
df['country'] = df['country'].fillna("Unknown")
df['cast'] = df['cast'].fillna("No cast info")
df['director'] = df['director'].fillna('unknown')
df['rating'] = df['rating'].fillna("Unknown")
df['date_added'] = df['date_added'].fillna("mode()[0]")
df['duration'] = df['duration'].fillna("Unknown")


# Simplify 'duration' into integer values
df['duration_int'] = df['duration'].str.extract('(\d+)').astype('float')
df['duration_type'] = df['duration'].str.extract('([a-zA-Z]+)')

#data info
print(df.info())
print(df.describe())
print(df.value_counts())
print(df.shape)

# Cleaned dataset
df.to_csv("cleaned_netflix_data.csv", index=False)

# Plot movie vs TV Show distribution
sns.countplot(data=df, x='type')
plt.title('Distribution of Content Type')
plt.show()

# Top 10 countries
top_countries = df['country'].value_counts().head(10)
top_countries.plot(kind='barh', title='Top 10 Content Producing Countries')
plt.gca().invert_yaxis()
plt.show()

# Release years trend
df['release_year'] = df['release_year'].astype(int)
df['release_year'].value_counts().sort_index().plot(kind='line', title='Content Released per Year')
plt.show()


# Combine relevant features
df['combined'] = df['title'] + ' ' + df['director'] + ' ' + df['cast'] + ' ' + df['listed_in']

# TF-IDF vectorization
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['combined'])

# Similarity matrix
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# Function to get recommendations
def get_recommendations(title, cosine_sim=cosine_sim):
    idx = df[df['title'].str.lower() == title.lower()].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:11]
    movie_indices = [i[0] for i in sim_scores]
    return df['title'].iloc[movie_indices]

# Test
print(get_recommendations('Stranger Things'))


