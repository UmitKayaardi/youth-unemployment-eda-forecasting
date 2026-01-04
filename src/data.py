import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    """
    Load the youth unemployment dataset from a CSV file.
    """
    df = pd.read_csv(path)
    return df

def inspect_data(df: pd.DataFrame) -> None:
    """
    Print basic info about the dataset: shape, head, missing values.
    """
    print("Shape:", df.shape)
    print(df.head())
    print(df.isnull().sum())

def filter_countries_from_year(df: pd.DataFrame,
                               countries=None,
                               start_year: int = 1990) -> pd.DataFrame:
    """
    Filter the dataset for selected countries and years >= start_year.
    Sorts by Country and Year.
    """
    if countries is None:
        countries = ["United States", "Germany", "United Kingdom"]

    df_countries = df[
        (df["Country"].isin(countries)) & (df["Year"] >= start_year)
    ].sort_values(["Country", "Year"])

    return df_countries