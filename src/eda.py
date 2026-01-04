import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set(style="whitegrid")


def plot_global_yearly_average(df: pd.DataFrame) -> None:
    """
    Compute and visualize the average youth unemployment rate globally for each year.
    """
    yearly_avg = df.groupby("Year")["YouthUnemployment"].mean()

    plt.figure(figsize=(12, 6))
    plt.plot(yearly_avg.index, yearly_avg.values, marker='o')
    plt.title("Global Average Youth Unemployment (15-24)")
    plt.xlabel("Year")
    plt.ylabel("Unemployment Rate (%)")
    plt.grid(True)
    plt.show()


def plot_highest_vs_lowest(df: pd.DataFrame) -> None:
    """
    Identify and plot countries with the highest and lowest youth unemployment rates.
    """
    highest = df.loc[df['YouthUnemployment'].idxmax()]
    lowest = df.loc[df['YouthUnemployment'].idxmin()]

    countries = [highest['Country'], lowest['Country']]
    values = [highest['YouthUnemployment'], lowest['YouthUnemployment']]
    colors = ['red', 'green']

    plt.figure(figsize=(8, 5))
    plt.bar(countries, values, color=colors)
    plt.title("Highest vs Lowest Youth Unemployment")
    plt.ylabel("Youth Unemployment Rate (%)")

    for i, v in enumerate(values):
        plt.text(i, v + 0.5, f"{v:.1f}%", ha='center', fontweight='bold')

    plt.show()


def plot_top10_high_low_2022(df: pd.DataFrame, year: int = 2022) -> None:
    """
    Plot the top 10 highest and lowest countries by youth unemployment for a given year.
    """
    latest_year = df[df["Year"] == year]

    top10_high = latest_year.sort_values("YouthUnemployment",
                                         ascending=False).head(10)
    top10_low = latest_year.sort_values("YouthUnemployment",
                                        ascending=True).head(10)

    combined = pd.concat([top10_high, top10_low])

    plt.figure(figsize=(12, 8))
    colors = ['red'] * len(top10_high) + ['green'] * len(top10_low)
    plt.barh(combined["Country"], combined["YouthUnemployment"], color=colors)
    plt.xlabel("Youth Unemployment Rate (%)")
    plt.title(
        f"Top 10 Highest and Lowest Countries by Youth Unemployment in {year}"
    )
    plt.gca().invert_yaxis()

    for i, v in enumerate(combined["YouthUnemployment"]):
        plt.text(v + 0.5, i, f"{v:.1f}%", va='center')

    plt.show()


def plot_sample_countries_heatmap(df: pd.DataFrame, n_countries: int = 10) -> None:
    """
    Create a heatmap showing youth unemployment trends for a sample of countries across years.
    """
    sample_countries = df['Country'].unique()[:n_countries]
    sample_df = df[df['Country'].isin(sample_countries)] \
        .pivot(index='Country', columns='Year',
               values='YouthUnemployment')

    plt.figure(figsize=(15, 6))
    sns.heatmap(sample_df, annot=True, fmt=".1f", cmap="YlOrRd")
    plt.title("Youth Unemployment Rates for Sample Countries")
    plt.show()