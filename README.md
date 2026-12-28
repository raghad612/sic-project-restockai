# ReStock AI

Demand forecasting and order recommendations for grocery stores. A 6-person capstone project for the Samsung Innovation Campus AI course (2026).

## The problem

Stores lose money by ordering too much (waste) or too little (empty shelves). ReStock AI forecasts next-day demand for each store and product and turns it into a suggested order quantity.

## Results

Test period: May to July 2017, products sold by count. WAPE is the total forecast error as a share of total sales (lower is better).

| Model | Test WAPE | Lower than baseline |
|---|---|---|
| XGBoost | 40.56% | 31.4% |
| LightGBM | 41.66% | 29.5% |
| Neural network (MLP, tuned) | 43.11% | 27.0% |
| Baseline: same day last week | 59.09% | |

- XGBoost gave the most accurate single forecast.
- The app's low, middle and high forecasts come from LightGBM. Actual sales fell inside the low-to-high range 78.57% of the time.

## The app (Streamlit, runs locally)

▶ [Watch the demo on LinkedIn](https://lnkd.in/p/d8YMgb7h)

- **Recommended orders:** forecast range, suggested order and a template-based explanation per product.
- **What-if planner:** change the stock on hand and see the order update.
- **Ask What-If (optional, GenAI):** type a stock question in plain English. Built-in rules read it first; a language model helps when they cannot, and can word the explanation. Order quantities are always calculated in Python, and the model's output is checked before it is used.

## How it works

1. **Data:** Corporación Favorita sales from Kaggle, subsampled to 12 stores, 250 products and August 2015 to July 2017.
2. **Features:** recent sales, rolling averages, calendar, holidays and promotions.
3. **Evaluation:** split by time, never randomly. Settings were chosen on a separate validation period.
4. **Ordering:** the middle forecast for perishable products and the high forecast for others, minus stock on hand.

## Limitations

- The ordering rule is a demonstration and has not been validated with a real store.
- There is no inventory data, so stock is zero unless you change it.
- Results come from one test period and one seed per model, on a grocery chain in Ecuador.
- The app is not deployed, and the data is not included in this repo.

## Run it

```bash
pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

On the start page, choose **STUB sample data** (artificial data for trying the app). To try Ask What-If, turn on **Show the Ask What-If page** and set the language model to none (rules only). To use a language model instead, see [notes/whatif.md](notes/whatif.md).

## My role

I'm Raghad, the team leader. I coordinated the work and reviewed pull requests, did the promotion and holiday analysis, and worked on the neural network, its tuning and the final model comparison, partly in pairs.

## More detail

[Results](notes/results.md) · [App](notes/app.md) · [What-If](notes/whatif.md) · [Explanations](notes/explanations.md) · [Progress log](docs/PROGRESS.md) · [Team](docs/TEAM.md)

**Tech:** Python, pandas, LightGBM, XGBoost, TensorFlow/Keras, Streamlit, Google Colab.
