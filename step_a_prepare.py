#===clean the yeid data and download weather data for jharkhand rice yield prediction========================
import pandas as pd, numpy as np, requests, time
from pathlib import Path

# Approximate district HQ coordinates (lat, lon). Good enough for 0.5-degree weather data.
COORDS = {
    "BOKARO": (23.67, 86.15), "CHATRA": (24.21, 84.87), "DEOGHAR": (24.48, 86.70),
    "DHANBAD": (23.80, 86.43), "DUMKA": (24.27, 87.25), "EAST SINGHBUM": (22.80, 86.20),
    "GARHWA": (24.16, 83.80), "GIRIDIH": (24.19, 86.30), "GODDA": (24.83, 87.21),
    "GUMLA": (23.04, 84.54), "HAZARIBAGH": (23.99, 85.36), "JAMTARA": (23.96, 86.80),
    "KHUNTI": (23.07, 85.28), "KODERMA": (24.47, 85.59), "LATEHAR": (23.74, 84.50),
    "LOHARDAGA": (23.43, 84.68), "PAKUR": (24.64, 87.84), "PALAMU": (24.04, 84.07),
    "RAMGARH": (23.63, 85.52), "RANCHI": (23.34, 85.31), "SAHEBGANJ": (25.25, 87.65),
    "SARAIKELA KHARSAWAN": (22.70, 85.93), "SIMDEGA": (22.62, 84.50),
    "WEST SINGHBHUM": (22.55, 85.81),
}

# 1. Yield table (rice only, to start)
df = pd.read_csv("crop_production.csv")
df.columns = df.columns.str.strip()
for c in ["State_Name", "District_Name", "Season", "Crop"]:
    df[c] = df[c].str.strip()
df["District_Name"] = df["District_Name"].str.upper()

jh = df[df["State_Name"] == "Jharkhand"].dropna(subset=["Production"])
jh = jh[jh["Area"] > 0].copy()
jh["Yield"] = jh["Production"] / jh["Area"]
rice = jh[(jh["Crop"] == "Rice") & (jh["Yield"] < 3)].copy()
print("Rice rows after cleaning:", len(rice))

# 2. Weather from NASA POWER (June-October summary per district-year)
def get_weather(name, lat, lon):
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point"
           "?parameters=T2M,PRECTOTCORR,RH2M&community=AG"
           f"&longitude={lon}&latitude={lat}&start=20020101&end=20101231&format=JSON")
    r = requests.get(url, timeout=180)
    r.raise_for_status()
    w = pd.DataFrame(r.json()["properties"]["parameter"]).replace(-999, np.nan)
    w.index = pd.to_datetime(w.index, format="%Y%m%d")
    s = w[w.index.month.isin([6, 7, 8, 9, 10])]
    out = (s.groupby(s.index.year)
             .agg(rain_total=("PRECTOTCORR", "sum"),
                  temp_mean=("T2M", "mean"),
                  rh_mean=("RH2M", "mean"))
             .rename_axis("Crop_Year").reset_index())
    out["District_Name"] = name
    return out

cache = Path("weather_jharkhand.csv")
if cache.exists():
    weather = pd.read_csv(cache)
else:
    parts = []
    for name, (lat, lon) in COORDS.items():
        print("Downloading", name)
        parts.append(get_weather(name, lat, lon))
        time.sleep(2)
    weather = pd.concat(parts)
    weather.to_csv(cache, index=False)

# 3. Merge and save
data = rice.merge(weather, on=["District_Name", "Crop_Year"], how="left")
print("Rows with missing weather:", data["rain_total"].isna().sum())
data.to_csv("rice_jharkhand_model_data.csv", index=False)
print(data.head())