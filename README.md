# Nassau Candy Factory Reallocation and Shipping Optimizer

Predicts shipping lead time and simulates moving products between five factories.

**Live dashboard:** https://candy-factory-arun.streamlit.app

## Features
- Data cleaning, encoding and outlier removal
- Linear Regression, Random Forest and Gradient Boosting models
- Factory simulator and what-if analysis
- Ranked reassignment recommendations with risk alerts
- Filters for product, region, ship mode and speed vs profit priority

## Files
- `app.py`: Streamlit dashboard
- `core.py`: data preparation, models, simulation and KPIs
- `train.py`: EDA and report generation
- `requirements.txt`: required libraries

## Run locally
    pip install -r requirements.txt
    python train.py data.csv
    streamlit run app.py

The dataset is not included. Upload your orders CSV in the dashboard sidebar.

## Results
- Best model: Linear Regression (R² about 0.62)
- Average predicted lead time reduction for recommendations: about 2.5%

## Limitations
- Raw date differences are 904 to 1642 days. An offset is removed to estimate shipping days. This is an assumption.
- Distance shows almost no relationship with lead time, so the data does not prove that changing factories will speed up delivery.
- Shipping cost and region coordinates are assumed values.
