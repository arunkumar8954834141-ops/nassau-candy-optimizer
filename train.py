"""Run: python train.py data.csv  ->  reports/ mein EDA, metrics, paper, summary."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core import kpis, load_data, recommend, simulate, train_models

out = Path("reports")
out.mkdir(exist_ok=True)

df, info = load_data(sys.argv[1] if len(sys.argv) > 1 else "data.csv")
print(info)

# ---------- EDA ----------
def save(name, title):
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out / f"{name}.png", dpi=150)
    plt.close()

df["Lead_Time"].hist(bins=30); save("lead_distribution", "Lead time distribution (days)")
for col in ["Region", "Ship Mode", "Factory"]:
    df.groupby(col)["Lead_Time"].mean().sort_values().plot.barh()
    save(f"lead_by_{col.replace(' ', '_')}", f"Average lead time by {col}")
df.groupby("Product Name")["Gross Profit"].sum().sort_values().plot.barh(figsize=(9, 6))
save("profit_by_product", "Gross profit by product")
df.plot.scatter("Distance_km", "Lead_Time", alpha=0.2); save("distance_vs_lead", "Distance vs lead time")

eda = df.groupby(["Region", "Ship Mode"]).agg(
    Orders=("Lead_Time", "size"), Avg_Lead=("Lead_Time", "mean"), Profit=("Gross Profit", "sum")).round(2)
eda.to_csv(out / "eda_region_shipmode.csv")

# ---------- Models + optimisation ----------
models, metrics = train_models(df)
sim = simulate(df, models, metrics)
recs = recommend(sim)
k = kpis(sim, recs)
metrics.to_csv(out / "model_metrics.csv", index=False)
sim.to_csv(out / "all_scenarios.csv", index=False)
recs.to_csv(out / "recommendations.csv", index=False)

best = metrics.iloc[0]
kpi_text = "\n".join(f"- {n}: {v:.2f}" for n, v in k.items())
rec_text = "\n".join(
    f"- Move {r['Product']} from {r['Current']} to {r['Factory']}: predicted lead time "
    f"{r['Lead_Reduction_%']:.1f}% lower, estimated profit change {r['Profit_Change_%']:.1f}% ({r['Alert']})"
    for _, r in recs.iterrows()) or "- No reassignment showed a predicted benefit."
quality = "The model's accuracy comes mainly from ship mode. Distance shows almost no relationship with lead time (correlation about 0.00), so this data does not prove that moving a product to another factory will shorten delivery. Treat recommendations as hypotheses."
limits = """- Raw date differences are 904-1642 days. Whole years and a 904 day offset were removed to get shipping days; confirm this with the data owner.
- Each product is made in only one factory historically, so the effect of moving it is not observed; it is inferred mainly from distance.
- Shipping cost is not in the data; profit impact uses an assumed cost per unit per 1000 km.
- Destinations are approximated by region centres. Factory capacity is not considered."""
metrics_text = "\n".join(
    f"| {r.Model} | {r.MAE:.2f} | {r.RMSE:.2f} | {r.R2:.3f} |" for r in metrics.itertuples())

(out / "research_paper.md").write_text(f"""# Factory Reallocation and Shipping Optimisation for Nassau Candy Distributor

## 1. Background
Leadership needs to know what to change, not only what happened.

## 2. Problem statement
Static product-factory rules can cause long shipping distances, high lead times and margin erosion.

## 3. Data and preparation
{info['rows_used']} of {info['rows_raw']} rows used. Median lead time: {info['median_lead_days']:.0f} days.
Categories were one-hot encoded, numeric features standardised and extreme outliers removed.

## 4. Exploratory analysis
![Lead time](lead_distribution.png)
![By region](lead_by_Region.png)
![By ship mode](lead_by_Ship_Mode.png)
![By factory](lead_by_Factory.png)
![Profit](profit_by_product.png)
![Distance](distance_vs_lead.png)

{eda.to_string()}

## 5. Models
| Model | MAE | RMSE | R2 |
|---|---|---|---|
{metrics_text}

Selected model: {best['Model']}. {quality}

## 6. Simulation and ranking
Every product is simulated at all five factories and ranked by lead time reduction, risk reduction and profit impact.

## 7. Recommendations
{rec_text}

## 8. KPIs
{kpi_text}

## 9. Limitations
{limits}

## 10. Conclusion
The project moves analysis from description to decision support. {quality}
""", encoding="utf-8")

(out / "executive_summary.md").write_text(f"""# Executive Summary (for government stakeholders)
**Goal:** improve shipping efficiency without sacrificing profitability.

## Key results
{kpi_text}

## Recommended actions
{rec_text}

## Caution
{quality}
{limits}
""", encoding="utf-8")

print(metrics.round(3).to_string(index=False))
print("Done. reports/ folder dekho.")
