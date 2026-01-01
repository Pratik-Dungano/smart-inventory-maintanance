# 📦 Smart Inventory Maintanance

A machine learning-powered web app to forecast product demand and provide intelligent reorder alerts based on inventory levels. Built using **XGBoost** and **Dash**.

## 🔍 What It Does

- Predicts daily/weekly demand for each product based on historical trends.
- Flags items with low inventory compared to forecasted demand.
- Helps prevent stockouts and overstocking in retail environments.

---

## 📁 Dataset

- `retail_store_inventory.csv`  
  Contains sample supermarket inventory data with fields like:
  - Product ID, Date, Inventory, Sales, Discounts, Promotions, etc.

---

## 🧠 Model Details

### Model Used
- **XGBoost Regressor** (outperformed Linear Regression and Prophet)
- Hyperparameters:
  - `learning_rate = 0.1`
  - `max_depth = 5`
  - `n_estimators = 100`
  - `subsample = 1.0`

### Feature Engineering
- Time Features: `year`, `month`, `day_of_week`, `week_of_year`
- Lag Features: demand from past `1`, `7`, and `30` days
- Other Features: promotions, holidays, weather (if provided)
- One-hot encoding for categorical variables

### Evaluation Metrics
- **R² Score**: `0.9936` — Excellent fit to the data
- **RMSE**: `8.73` — Low error magnitude
- **MAE**: `7.51` — Average absolute error
- **MAPE**: `12.64%` — Mean percentage error

---

## 🧪 Files & Artifacts

| File | Description |
|------|-------------|
| `xgboost_inventory_best_model.ipynb` | Training notebook with evaluation |
| `final_xgboost_model.joblib` | Trained XGBoost model |
| `scaler_for_xgboost.joblib` | Scaler used to normalize numeric features |
| `feature_columns_for_xgboost.joblib` | Feature names used during training |
| `appV1.py` | Dash frontend for model deployment |
| `requirements.txt` | Python dependencies |

---

## 🖥️ Dash Web App

### Features
- Upload a CSV file via the drag-and-drop interface.
- View predicted demand and reorder alerts.
- Simple, fast, and effective dashboard for business teams.

### Run the App
```bash
pip install -r requirements.txt
python appV1.py
```
Then visit http://127.0.0.1:8050 in your browser.

### 🔔 Output Explained
- **Predicted Demand** – How much of each product is expected to sell in the next period.

- **Reorder Alert** -

   ✅ OK: Inventory is sufficient.

   ⚠️ Reorder Needed: Predicted demand exceeds current inventory. Restock recommended.

