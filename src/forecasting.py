import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt


def prepare_prophet_dfs(df_countries: pd.DataFrame,
                        countries=None) -> dict:
    """
    Prepare Prophet-ready dataframes for each country.
    Columns: ds (datetime year), y (unemployment rate).
    """
    if countries is None:
        countries = ["United States", "Germany", "United Kingdom"]

    prophet_dfs = {}
    for country in countries:
        temp = df_countries[df_countries["Country"] == country][
            ["Year", "YouthUnemployment"]
        ].rename(columns={"Year": "ds", "YouthUnemployment": "y"})
        temp["ds"] = pd.to_datetime(temp["ds"], format="%Y")
        prophet_dfs[country] = temp

    return prophet_dfs


def fit_prophet_and_forecast(prophet_dfs: dict,
                             periods: int = 5,
                             freq: str = "YE") -> dict:
    """
    Fit a Prophet model for each country and forecast for given periods.
    Returns a dict {country: (model, forecast_df)}.
    """
    forecast_dfs = {}

    for country, data in prophet_dfs.items():
        m = Prophet(yearly_seasonality=False)
        m.fit(data)
        future = m.make_future_dataframe(periods=periods, freq=freq)
        forecast = m.predict(future)
        forecast_dfs[country] = (m, forecast)

    return forecast_dfs


def plot_forecasts(forecast_dfs: dict, countries=None) -> None:
    """
    Plot historical + forecasted youth unemployment for each country.
    """
    if countries is None:
        countries = list(forecast_dfs.keys())

    plt.figure(figsize=(14, 7))

    for country in countries:
        m, forecast = forecast_dfs[country]
        plt.plot(forecast['ds'], forecast['yhat'], label=f"{country} forecast")
        plt.fill_between(
            forecast['ds'],
            forecast['yhat_lower'],
            forecast['yhat_upper'],
            alpha=0.2
        )

    plt.xlabel("Year")
    plt.ylabel("Youth Unemployment Rate (%)")
    plt.title("Youth Unemployment Forecast (1990–future)")
    plt.legend()
    plt.grid(True)
    plt.show()