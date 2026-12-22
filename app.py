"""Run: streamlit run app.py"""
import plotly.express as px
import streamlit as st

from core import kpis, load_data, recommend, simulate, train_models

st.set_page_config(page_title="Nassau Candy Factory Optimizer", layout="wide")
st.title("Nassau Candy factory optimizer")

file = st.sidebar.file_uploader("Orders CSV upload karo", type="csv")
if file is None:
    st.info("Shuru karne ke liye sidebar mein orders CSV upload karo.")
    st.stop()


@st.cache_resource(show_spinner="Models train ho rahe hain...")
def prepare(f):
    df, info = load_data(f)
    models, metrics = train_models(df)
    return df, info, models, metrics


try:
    df, info, models, metrics = prepare(file)
except ValueError as e:
    st.error(str(e))
    st.stop()

if info["unmapped_products"]:
    st.warning(f"In products ki factory mapping nahi hai: {info['unmapped_products']}")

# ---------- User capabilities ----------
product = st.sidebar.selectbox("Product", sorted(df["Product Name"].unique()))
region = st.sidebar.selectbox("Region", ["All"] + sorted(df["Region"].unique()))
mode = st.sidebar.selectbox("Ship mode", ["All"] + sorted(df["Ship Mode"].unique()))
speed = st.sidebar.slider("Optimization priority (0 = profit, 1 = speed)", 0.0, 1.0, 0.5, 0.05)
cost = st.sidebar.number_input("Assumed shipping cost ($/unit/1000 km)", 0.0, 5.0, 0.05, 0.01)
top_n = st.sidebar.slider("Top N recommendations", 1, 15, 10)


@st.cache_data(show_spinner="Scenarios simulate ho rahe hain...")
def run(file_id, cost, region, mode):
    return simulate(df, models, metrics, cost,
                    None if region == "All" else region, None if mode == "All" else mode)


sim = run(file.file_id, cost, region, mode)
if sim.empty:
    st.warning("Is filter ke liye data nahi hai.")
    st.stop()
recs = recommend(sim, speed, top_n)

# KPIs: coverage must use all recommendations, not only top N
for col, (name, value) in zip(st.columns(4), kpis(sim, recommend(sim, speed, len(sim))).items()):
    col.metric(name, f"{value:.1f}")

if metrics.iloc[0]["R2"] < 0.3:
    st.warning("Model ka R² kam hai. Recommendations ko confirmed result mat maano.")

t1, t2, t3, t4, t5 = st.tabs(["Factory simulator", "What-if analysis",
                              "Recommendations", "Risk and impact", "EDA and models"])
one = sim[sim["Product"] == product]

with t1:
    if one.empty:
        st.info("Is filter mein selected product ke orders nahi hain.")
    else:
        st.plotly_chart(px.bar(one, x="Factory", y="New_Lead", title="Predicted lead time (days)"))
        st.dataframe(one.round(2), hide_index=True)

with t2:
    if not one.empty:
        current = one["Current"].iloc[0]
        options = [f for f in one["Factory"] if f != current]
        best = recs[recs["Product"] == product]
        default = options.index(best["Factory"].iloc[0]) if not best.empty else 0
        target = st.selectbox(f"Current: {current}. Compare with", options, index=default)
        row = one[one["Factory"] == target].iloc[0]
        a, b, c = st.columns(3)
        a.metric("Current lead (days)", f"{row['Current_Lead']:.1f}")
        b.metric("New lead (days)", f"{row['New_Lead']:.1f}",
                 f"{row['New_Lead'] - row['Current_Lead']:.1f}", delta_color="inverse")
        c.metric("Estimated profit change ($)", f"{row['Profit_Change']:.2f}")
        st.plotly_chart(px.bar(x=[current, target], y=[row["Current_Lead"], row["New_Lead"]],
                               labels={"x": "Factory", "y": "Lead days"}))

with t3:
    if recs.empty:
        st.info("Is priority par koi beneficial reassignment nahi mila.")
    else:
        st.dataframe(recs.round(2), hide_index=True)
        st.plotly_chart(px.bar(recs, x="Lead_Reduction_%", y="Product", color="Factory",
                               orientation="h", title="Expected efficiency gain"))
        st.download_button("Download recommendations", recs.to_csv(index=False), "recommendations.csv")

with t4:
    if recs.empty:
        st.info("Check karne ke liye koi recommendation nahi hai.")
    else:
        risky = recs[recs["Alert"] != "OK"]
        for _, r in risky.iterrows():
            st.warning(f"{r['Product']} → {r['Factory']}: {r['Alert']}")
        if risky.empty:
            st.success("Koi high-risk reassignment nahi mila.")
        st.plotly_chart(px.scatter(recs, x="Lead_Reduction_%", y="Profit_Change_%",
                                   color="Alert", hover_name="Product"))

with t5:
    st.dataframe(metrics.round(3), hide_index=True)
    st.plotly_chart(px.histogram(df, x="Lead_Time", title="Lead time distribution"))
    st.plotly_chart(px.box(df, x="Region", y="Lead_Time", color="Ship Mode"))
    st.plotly_chart(px.bar(df.groupby("Factory", as_index=False)["Gross Profit"].sum(),
                           x="Factory", y="Gross Profit"))
    st.map(df[["Factory"]].drop_duplicates().assign(
        lat=lambda d: d["Factory"].map(lambda f: __import__("core").FACTORIES[f][0]),
        lon=lambda d: d["Factory"].map(lambda f: __import__("core").FACTORIES[f][1])))
