# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os  # For file paths

# Set style for better-looking charts
plt.style.use('default')
sns.set_palette("husl")

# Step 1: Load the dataset
# Adjust the file path if your CSV is named differently or in another location
csv_path = 'imdb_top_1000.csv'  # Make sure this file is in the same folder
if not os.path.exists(csv_path):
    print(
        f"Error: {csv_path} not found! Download it from Kaggle and place in the project folder.")
else:
    df = pd.read_csv(csv_path)

    # Quick overview (printed to console)
    print("Dataset loaded successfully!")
    print(df.head())  # First 5 rows
    print("\nDataset info:")
    print(df.info())  # Data types and missing values
    print("\nBasic stats:")
    print(df.describe())  # Stats like mean rating

    # Step 2: Clean the data
    print("\nCleaning data...")

    # Check for missing values
    print("Missing values per column:")
    print(df.isnull().sum())

    # Drop rows with missing ratings
    df = df.dropna(subset=['IMDB_Rating'])

    # Fix Released_Year: Convert to numeric, drop invalid (e.g., 'PG' entries)
    df['Released_Year'] = pd.to_numeric(df['Released_Year'], errors='coerce')
    df = df.dropna(subset=['Released_Year'])

    # Extract primary genre (first one from comma-separated list)
    df['Primary_Genre'] = df['Genre'].str.split(', ').str[0]

    # e.g., ~900 rows after cleaning
    print(f"Cleaned dataset shape: {df.shape} rows")

    # Step 3: Analyze and Visualize Insights

    # Insight 1: Average Rating by Primary Genre (Bar Chart)
    genre_ratings = df.groupby('Primary_Genre')[
        'IMDB_Rating'].mean().sort_values(ascending=False)
    print("\nTop 10 Genres by Average Rating:")
    print(genre_ratings.head(10))

    plt.figure(figsize=(10, 6))
    genre_ratings.head(10).plot(kind='bar')  # Top 10 for readability
    plt.title('Average IMDB Rating by Primary Genre (Top 10)')
    plt.xlabel('Genre')
    plt.ylabel('Average Rating')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('genre_ratings.png')  # Save as image for README
    plt.show()  # Pops up the chart

    # Insight 2: Distribution of Release Years (Histogram)
    plt.figure(figsize=(10, 6))
    plt.hist(df['Released_Year'], bins=20, edgecolor='black', alpha=0.7)
    plt.title('Distribution of Movie Release Years')
    plt.xlabel('Release Year')
    plt.ylabel('Number of Movies')
    plt.savefig('release_years_histogram.png')  # Save as image
    plt.show()

    # Insight 3: Top 10 Highest-Rated Movies (Printed Table)
    top_movies = df.nlargest(10, 'IMDB_Rating')[
        ['Series_Title', 'IMDB_Rating', 'Released_Year', 'Primary_Genre']]
    print("\nTop 10 Highest-Rated Movies:")
    print(top_movies)

    # Bonus: Scatter Plot - Rating vs. Release Year
    plt.figure(figsize=(10, 6))
    plt.scatter(df['Released_Year'], df['IMDB_Rating'], alpha=0.5)
    plt.title('IMDB Rating vs. Release Year')
    plt.xlabel('Release Year')
    plt.ylabel('IMDB Rating')
    plt.savefig('rating_vs_year.png')  # Save as image
    plt.show()

    print("\nAnalysis complete! Check the saved PNG files for charts.")
