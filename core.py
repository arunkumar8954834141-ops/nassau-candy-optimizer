"""Data preparation, lead time models, factory simulation, recommendations, KPIs."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FACTORIES = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.11914, -96.18115),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.1175, -89.971107),
}

PRODUCT_FACTORY = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    # VERIFY: ye rows screenshot mein cut ho gayi thi. Apni PDF se match karo.
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Kazookles": "The Other Factory",
}

# Approximate centre of each sales region (assumption)
REGION_COORDS = {"Atlantic": (39.0, -76.0), "Gulf": (31.0, -92.0),
                 "Interior": (41.5, -93.5), "Pacific": (39.0, -120.0)}

CAT = ["Product Name", "Factory", "Region", "Ship Mode"]
NUM = ["Distance_km", "Units"]


def haversine(a, b):
    lat1, lon1, lat2, lon2 = map(np.radians, (*a, *b))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def _dates(s):
    iso = str(s.dropna().iloc[0])[:4].isdigit()
    return pd.to_datetime(s, format="mixed", dayfirst=not iso, errors="coerce")


def load_data(source):
    df = pd.read_csv(source)
    df.columns = df.columns.str.strip()
    need = ["Order Date", "Ship Date", "Ship Mode", "Region", "Product Name",
            "Sales", "Units", "Gross Profit"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"CSV mein ye columns nahi mile: {missing}")

    df["Lead_Time"] = (_dates(df["Ship Date"]) - _dates(df["Order Date"])).dt.days
    # DATA FIX (assumption): dates mein saal ka offset hai (904-1642 days).
    # Poore saal aur 904 din ka fixed offset hatane par 0-11 din bachte hain.
    df["Raw_Lead_Days"] = df["Lead_Time"]
    if df["Lead_Time"].median() > 365:
        df["Lead_Time"] = df["Lead_Time"] - 365 * ((df["Lead_Time"] - 900) // 365) - 904
    df["Factory"] = df["Product Name"].map(PRODUCT_FACTORY)
    before = len(df)
    unmapped = sorted(df.loc[df["Factory"].isna(), "Product Name"].dropna().unique())
    df = df.dropna(subset=need + ["Factory", "Lead_Time"]).drop_duplicates()
    df = df[df["Region"].isin(REGION_COORDS) & (df["Lead_Time"] >= 0)]

    # Extreme outliers (3 x IQR)
    q1, q3 = df["Lead_Time"].quantile([0.25, 0.75])
    df = df[df["Lead_Time"].between(q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1))].copy()

    df["Distance_km"] = [haversine(FACTORIES[f], REGION_COORDS[r])
                         for f, r in zip(df["Factory"], df["Region"])]
    report = {"rows_raw": before, "rows_used": len(df), "unmapped_products": unmapped,
              "median_lead_days": float(df["Lead_Time"].median())}
    return df.reset_index(drop=True), report


def train_models(df):
    X, y = df[CAT + NUM], df["Lead_Time"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=5,
                                               random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    fitted, rows = {}, []
    for name, model in models.items():
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
            ("num", StandardScaler(), NUM)])
        pipe = Pipeline([("prep", prep), ("model", model)]).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        rows.append({"Model": name, "MAE": mean_absolute_error(yte, pred),
                     "RMSE": mean_squared_error(yte, pred) ** 0.5, "R2": r2_score(yte, pred)})
        fitted[name] = pipe
    metrics = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    return fitted, metrics


def simulate(df, models, metrics, ship_cost=0.05, region=None, ship_mode=None):
    """Har product ko har factory par simulate karta hai.
    ship_cost = assumed $ per unit per 1000 km (dataset mein shipping cost nahi hai)."""
    data = df
    if region:
        data = data[data["Region"] == region]
    if ship_mode:
        data = data[data["Ship Mode"] == ship_mode]
    if data.empty:
        return pd.DataFrame()

    best = metrics.iloc[0]
    model = models[best["Model"]]
    forest = models["Random Forest"]
    skill = max(0.0, float(best["R2"]))
    rows = []
    for product, grp in data.groupby("Product Name"):
        current = PRODUCT_FACTORY[product]
        res = {}
        for factory, coords in FACTORIES.items():
            s = grp.copy()
            s["Factory"] = factory
            s["Distance_km"] = [haversine(coords, REGION_COORDS[r]) for r in s["Region"]]
            Z = forest[:-1].transform(s[CAT + NUM])
            trees = np.array([t.predict(Z).mean() for t in forest[-1].estimators_])
            res[factory] = (model.predict(s[CAT + NUM]).mean(), np.percentile(trees, 90),
                            s["Distance_km"].mean())
        lead0, risk0, dist0 = res[current]
        profit0 = grp["Gross Profit"].sum()
        units = grp["Units"].sum()
        support = min(1.0, len(grp) / 200)
        for factory, (lead, risk, dist) in res.items():
            delta = -(dist - dist0) / 1000 * ship_cost * units
            rows.append({
                "Product": product, "Current": current, "Factory": factory,
                "Current_Lead": lead0, "New_Lead": lead,
                "Lead_Reduction_%": 100 * (lead0 - lead) / max(lead0, 1e-9),
                "Risk_Reduction": risk0 - risk,
                "Distance_Change_km": dist - dist0,
                "Profit_Change": delta,
                "Profit_Change_%": 100 * delta / max(abs(profit0), 1e-9),
                "Confidence": 100 * (0.5 * skill + 0.5 * support),
                "Gain_Above_Error": (lead0 - lead) > best["MAE"],
            })
    return pd.DataFrame(rows)


def recommend(sim, speed_weight=0.5, top_n=10):
    if sim.empty:
        return sim
    r = sim[(sim["Factory"] != sim["Current"]) & (sim["Lead_Reduction_%"] > 0)].copy()
    if r.empty:
        return r

    def scale(s):
        return s / max(s.abs().max(), 1e-9)

    r["Score"] = (speed_weight * (0.7 * scale(r["Lead_Reduction_%"]) + 0.3 * scale(r["Risk_Reduction"]))
                  + (1 - speed_weight) * scale(r["Profit_Change_%"]))

    def alert(x):
        flags = []
        if x["Profit_Change_%"] < -5:
            flags.append("Profit drop")
        if x["Confidence"] < 50:
            flags.append("Low confidence")
        if not x["Gain_Above_Error"]:
            flags.append("Gain model error se chhota")
        return ", ".join(flags) or "OK"

    r["Alert"] = r.apply(alert, axis=1)
    # Ek product ke liye sirf best option
    r = r.sort_values("Score", ascending=False).drop_duplicates("Product")
    return r[r["Score"] > 0].head(top_n).reset_index(drop=True)


def kpis(sim, recs):
    if sim.empty or recs.empty:
        return {"Lead Time Reduction (%)": 0.0, "Profit Impact Stability (%)": 0.0,
                "Scenario Confidence Score": 0.0, "Recommendation Coverage (%)": 0.0}
    return {
        "Lead Time Reduction (%)": recs["Lead_Reduction_%"].mean(),
        "Profit Impact Stability (%)": 100 * (recs["Profit_Change_%"].abs() <= 5).mean(),
        "Scenario Confidence Score": recs["Confidence"].mean(),
        "Recommendation Coverage (%)": 100 * len(recs) / sim["Product"].nunique(),
    }
