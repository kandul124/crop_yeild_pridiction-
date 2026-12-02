#===== train and compare models=====================================
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

data = pd.read_csv("rice_jharkhand_model_data.csv").dropna(subset=["rain_total"])
X = pd.get_dummies(data[["rain_total", "temp_mean", "rh_mean", "Season", "District_Name"]]).astype(float)
y = data["Yield"].values

models = {
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42),
}
preds = {"Baseline (district+season mean)": np.zeros(len(data)), **{m: np.zeros(len(data)) for m in models}}

# Leave-one-year-out validation: each year is predicted by a model that never saw it
for yr in sorted(data["Crop_Year"].unique()):
    te = (data["Crop_Year"] == yr).values
    tr = ~te
    grp = data[tr].groupby(["District_Name", "Season"])["Yield"].mean()
    key = list(zip(data.loc[te, "District_Name"], data.loc[te, "Season"]))
    preds["Baseline (district+season mean)"][te] = [grp.get(k, y[tr].mean()) for k in key]
    for name, m in models.items():
        m.fit(X[tr], y[tr])
        preds[name][te] = m.predict(X[te])

rows = []
for name, p in preds.items():
    rows.append({"Model": name,
                 "RMSE": mean_squared_error(y, p) ** 0.5,
                 "MAE": mean_absolute_error(y, p),
                 "R2": r2_score(y, p)})
print(pd.DataFrame(rows).round(3).to_string(index=False))

# Which features matter (Random Forest)
rf = models["RandomForest"].fit(X, y)
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(imp.head(8).round(3))