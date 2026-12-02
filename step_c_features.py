import pandas as pd, numpy as np, requests, time
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---- paste the COORDS dictionary from step_a_prepare.py here ----
COORDS = {"BOKARO": (23.67, 86.15), "CHATRA": (24.21, 84.87), "DEOGHAR": (24.48, 86.70),
    "DHANBAD": (23.80, 86.43), "DUMKA": (24.27, 87.25), "EAST SINGHBUM": (22.80, 86.20),
    "GARHWA": (24.16, 83.80), "GIRIDIH": (24.19, 86.30), "GODDA": (24.83, 87.21),
    "GUMLA": (23.04, 84.54), "HAZARIBAGH": (23.99, 85.36), "JAMTARA": (23.96, 86.80),
    "KHUNTI": (23.07, 85.28), "KODERMA": (24.47, 85.59), "LATEHAR": (23.74, 84.50),
    "LOHARDAGA": (23.43, 84.68), "PAKUR": (24.64, 87.84), "PALAMU": (24.04, 84.07),
    "RAMGARH": (23.63, 85.52), "RANCHI": (23.34, 85.31), "SAHEBGANJ": (25.25, 87.65),
    "SARAIKELA KHARSAWAN": (22.70, 85.93), "SIMDEGA": (22.62, 84.50),
    "WEST SINGHBHUM": (22.55, 85.81),}

def longest_dry_spell(rain):
    best = cur = 0
    for dry in (rain < 1.0):
        cur = cur + 1 if dry else 0
        best = max(best, cur)
    return best

def get_weather2(name, lat, lon):
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point"
           "?parameters=T2M,T2M_MAX,PRECTOTCORR,RH2M,ALLSKY_SFC_SW_DWN&community=AG"
           f"&longitude={lon}&latitude={lat}&start=20020101&end=20101231&format=JSON")
    r = requests.get(url, timeout=180)
    r.raise_for_status()
    w = pd.DataFrame(r.json()["properties"]["parameter"]).replace(-999, np.nan)
    w.index = pd.to_datetime(w.index, format="%Y%m%d")
    rows = []
    for yr, g in w.groupby(w.index.year):
        ks = g[g.index.month.isin([6, 7, 8, 9, 10])]
        jas = g[g.index.month.isin([6, 7, 8, 9])]
        d = {"Crop_Year": yr, "District_Name": name,
             "tmax_mean": ks["T2M_MAX"].mean(),
             "solar_mean": ks["ALLSKY_SFC_SW_DWN"].mean(),
             "rainy_days": (jas["PRECTOTCORR"] > 2.5).sum(),
             "max_dry_spell": longest_dry_spell(jas["PRECTOTCORR"].values)}
        for m, label in [(6, "jun"), (7, "jul"), (8, "aug"), (9, "sep")]:
            d["rain_" + label] = g[g.index.month == m]["PRECTOTCORR"].sum()
        rows.append(d)
    return pd.DataFrame(rows)

cache = Path("weather_extra.csv")
if cache.exists():
    extra = pd.read_csv(cache)
else:
    parts = []
    for name, (lat, lon) in COORDS.items():
        print("Downloading", name)
        parts.append(get_weather2(name, lat, lon))
        time.sleep(2)
    extra = pd.concat(parts)
    extra.to_csv(cache, index=False)

base = pd.read_csv("rice_jharkhand_model_data.csv")
data = base.merge(extra, on=["District_Name", "Crop_Year"], how="left").dropna(subset=["rain_jun"])
print("Rows:", len(data))

y = data["Yield"].values
years = data["Crop_Year"].values
cat = pd.get_dummies(data[["Season", "District_Name"]]).astype(float)

feature_sets = {
    "Basic (3 weather)": ["rain_total", "temp_mean", "rh_mean"],
    "Extended": ["rain_total", "temp_mean", "rh_mean", "rain_jun", "rain_jul", "rain_aug",
                 "rain_sep", "rainy_days", "max_dry_spell", "tmax_mean", "solar_mean"],
}

def loyo(make_model, X):
    p = np.zeros(len(y))
    for yr in np.unique(years):
        te = years == yr
        m = make_model()
        m.fit(X[~te], y[~te])
        p[te] = m.predict(X[te])
    return p

models = {f"Ridge a={a}": (lambda a=a: make_pipeline(StandardScaler(), Ridge(alpha=a)))
          for a in [1, 3, 10, 30]}
models["RandomForest"] = lambda: RandomForestRegressor(
    n_estimators=300, min_samples_leaf=5, max_features=0.5, random_state=42)

results, best = [], None
for fs_name, cols in feature_sets.items():
    X = pd.concat([data[cols], cat], axis=1).values
    for m_name, mk in models.items():
        p = loyo(mk, X)
        r2 = r2_score(y, p)
        results.append({"Features": fs_name, "Model": m_name,
                        "RMSE": mean_squared_error(y, p) ** 0.5,
                        "MAE": mean_absolute_error(y, p), "R2": r2})
        if best is None or r2 > best[0]:
            best = (r2, fs_name, m_name, p)

print(pd.DataFrame(results).round(3).sort_values("R2", ascending=False).to_string(index=False))

# Best model: error by year, and Palamu actual vs predicted
_, fs_name, m_name, p = best
print("\nBest:", fs_name, "|", m_name)
data["Predicted"] = p
print(data.groupby("Crop_Year").apply(
    lambda g: mean_squared_error(g["Yield"], g["Predicted"]) ** 0.5).round(3).rename("RMSE by year"))
print(data[data["District_Name"] == "PALAMU"][["Crop_Year", "Season", "Yield", "Predicted"]].round(3))