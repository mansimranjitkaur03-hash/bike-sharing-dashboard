import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
st.set_page_config(page_title="Bike Sharing Dashboard", layout="wide")

df = pd.read_csv("train.csv")
df["datetime"] = pd.to_datetime(df["datetime"])
df["hour"] = df["datetime"].dt.hour
df["month"] = df["datetime"].dt.month
df["year"] = df["datetime"].dt.year
df["weekday"] = df["datetime"].dt.dayofweek
st.title("🚲 Bike Sharing Demand Analysis")

st.markdown("""
This dashboard summarizes key insights from the bike sharing dataset,
including temporal patterns, weather impact, and working-day behavior.
""")
# Widget 1
year_selected = st.selectbox(
    "Select Year",
    options=sorted(df["year"].unique())
)

df_filtered = df[df["year"] == year_selected]
# Widget 2
working_selected = st.radio(
    "Working Day?",
    options=["All", "Working Day", "Non-Working Day"]
)

if working_selected == "Working Day":
    df_filtered = df_filtered[df_filtered["workingday"] == 1]
elif working_selected == "Non-Working Day":
    df_filtered = df_filtered[df_filtered["workingday"] == 0]
# Widget 3
month_selected = st.slider(
    "Select Month",
    min_value=1,
    max_value=12,
    value=(1,12)
)

df_filtered = df_filtered[
    (df_filtered["month"] >= month_selected[0]) &
    (df_filtered["month"] <= month_selected[1])
]
# Plot 1
st.subheader("Mean Rentals by Hour")

hourly_mean = df_filtered.groupby("hour")["count"].mean()

fig, ax = plt.subplots()
hourly_mean.plot(ax=ax)
ax.set_xlabel("Hour")
ax.set_ylabel("Mean Rentals")
st.pyplot(fig)
# Plot 2
st.subheader("Mean Rentals by Month")

monthly_mean = df_filtered.groupby("month")["count"].mean()

fig, ax = plt.subplots()
monthly_mean.plot(marker="o", ax=ax)
ax.set_xlabel("Month")
ax.set_ylabel("Mean Rentals")
st.pyplot(fig)
# Plot 3
st.subheader("Rentals by Weather Category")

weather_mean = df_filtered.groupby("weather")["count"].mean()

fig, ax = plt.subplots()
weather_mean.plot(kind="bar", ax=ax)
ax.set_xlabel("Weather")
ax.set_ylabel("Mean Rentals")
st.pyplot(fig)
# Plot 4
st.subheader("Hourly Rentals by Weekday")

pivot = df_filtered.pivot_table(
    values="count",
    index="weekday",
    columns="hour",
    aggfunc="mean"
)

fig, ax = plt.subplots(figsize=(10,4))
sns.heatmap(pivot, ax=ax, cmap="coolwarm")
st.pyplot(fig)
# Plot 5
st.subheader("Correlation Heatmap")

num_cols = df_filtered.select_dtypes(include=np.number)
corr = num_cols.corr()

fig, ax = plt.subplots(figsize=(8,6))
sns.heatmap(corr, cmap="coolwarm")
st.pyplot(fig)


