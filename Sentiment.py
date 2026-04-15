import pandas as pd
from textblob import TextBlob
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# read dataset
df = pd.read_csv("movie_review.csv")

# drop null
df = df.dropna()

# sentiment
df['sentiment'] = df['text'].apply(lambda x: TextBlob(x).sentiment.polarity)

print(df.head())

# wordcloud
text = " ".join(df['text'])

wc = WordCloud().generate(text)

plt.imshow(wc)
plt.axis("off")
plt.show()