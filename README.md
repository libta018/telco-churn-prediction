# 📞 Telco Customer Churn Prediction

**Machine learning + Streamlit**

**Live app:** https://telco-churn-predictions.streamlit.app/

A telecom company loses revenue when customers leave. This app scores how likely a customer is to churn, ranks a whole customer list, and shows which changes lower a customer's score.

## Highlights

| | |
|---|---|
| Customers analysed | 7,032 (7,043 rows, 11 removed for blank `TotalCharges`) |
| Churn rate | 26.6% (1,869 customers) |
| ROC-AUC on test set | 0.828 |
| Churners caught | 79% (296 of 374) |
| Top 20% by risk score | contains 48% of all churners |

## Features

- **Single customer:** risk score, risk level and what-if actions
- **Bulk scoring:** upload a CSV, download a ranked list
- **Insights:** churn rate by contract, tenure, internet service and payment method
- **Model performance:** test metrics with their limits

## Why it is useful

- A retention team can work from the top of a ranked list instead of calling everyone.
- What-if results suggest which offer to try for each customer.
- No code is needed to use it.

## What makes it different

The Telco dataset is a popular one, so the difference is in what happens after the model:

1. It is deployed, not only a notebook.
2. Preprocessing, SMOTE and the model are saved as one pipeline.
3. It goes from prediction to action with what-if scoring.
4. It scores many customers at once.
5. It states its limits.

## EDA insights

| Segment | Churn rate |
|---|---|
| Month-to-month contract | 42.7% |
| One-year contract | 11.3% |
| Two-year contract | 2.8% |
| Tenure 1–12 months | 47.7% |
| Tenure over 60 months | 6.6% |
| Fiber optic internet | 41.9% |
| DSL internet | 19.0% |
| Electronic check | 45.3% |
| Automatic card payment | 15.3% |
| No tech support (internet users) | 41.6% |
| With tech support | 15.2% |
| Senior citizens | 41.7% |
| Non-senior | 23.7% |

- The median churner had stayed 10 months, against 38 for those who stayed.
- The median monthly charge was 79.65 for churners, against 64.45.
- Gender made little difference (27.0% female, 26.2% male).

**Takeaway:** focus on first-year, month-to-month customers. These are associations, not proven causes.

## Preprocessing

- Converted `TotalCharges` to numbers and dropped 11 blank rows
- Dropped `customerID`
- Mapped `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling` to 1/0
- Added `tenure_group`
- Numeric columns: median imputation and scaling
- Categorical columns: most-frequent imputation and one-hot encoding
- SMOTE inside the pipeline, so it is applied only during training

## Modeling

80/20 stratified split.

| Model | Threshold | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.50 | 0.51 | 0.79 | 0.62 | 0.834 |
| Random Forest (tuned) | 0.40 | 0.52 | 0.79 | 0.63 | 0.828 |

Random Forest is deployed. Logistic Regression performs about the same (slightly higher ROC-AUC) and is simpler.

**Top features (Random Forest):** month-to-month contract, electronic check, tenure, no online security, no tech support.

## Limitations

- The 0.40 threshold was chosen on the test set, so threshold metrics are likely optimistic.
- SMOTE shifts the scores, so read them as risk rankings, not exact probabilities.
- What-if results are not causal.
- This is a public sample dataset, not live company data.

## Run locally

```bash
git clone https://github.com/libta018/telco-churn-prediction.git
cd telco-churn-prediction
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Use Python 3.11.

## Files

| File | Purpose |
|---|---|
| `01_EDA.ipynb` | Exploration |
| `02_modeling.ipynb` | Training and evaluation |
| `streamlit_app.py` | Web app |
| `churn_pipeline_v1.joblib` | Saved pipeline |
| `Telco-Customer-Churn.csv` | Data |

**Data source:** [Kaggle: Telco Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn)
