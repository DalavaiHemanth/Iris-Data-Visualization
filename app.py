import streamlit as st
import pandas as pd

# Load public Iris dataset
data_url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df = pd.read_csv(data_url)

st.title("Iris Dataset Visualization")
st.write("This app visualizes the classic Iris dataset.")

st.subheader("Raw Data")
st.dataframe(df)

st.subheader("Species Count")
st.bar_chart(df['species'].value_counts())

st.subheader("Sepal Length vs Sepal Width")
st.scatter_chart(df, x='sepal_length', y='sepal_width', color='species')

# Additional Visualizations
import matplotlib.pyplot as plt
import seaborn as sns

st.subheader("Histogram: Petal Length by Species")
fig1, ax1 = plt.subplots()
for species in df['species'].unique():
	sns.histplot(df[df['species'] == species]['petal_length'], label=species, kde=True, ax=ax1, bins=15)
ax1.legend()
ax1.set_xlabel('Petal Length')
ax1.set_ylabel('Frequency')
st.pyplot(fig1)

st.subheader("Pairplot (Scatter Matrix)")
st.write("Pairwise relationships in the dataset (sampled for speed):")
import random
sample_df = df.sample(n=min(60, len(df)), random_state=42)
fig2 = sns.pairplot(sample_df, hue="species")
st.pyplot(fig2)

st.subheader("Violin Plot: Sepal Width by Species")
fig3, ax3 = plt.subplots()
sns.violinplot(x="species", y="sepal_width", data=df, ax=ax3)
st.pyplot(fig3)

st.subheader("Summary Statistics")
st.write(df.describe())
