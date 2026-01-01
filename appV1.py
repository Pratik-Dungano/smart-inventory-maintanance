import dash
from dash import dcc, html, Input, Output, State
import pandas as pd
import numpy as np
import joblib
import base64
import io

# Load trained artifacts
model = joblib.load("final_xgboost_model.joblib")
scaler = joblib.load("scaler_for_xgboost.joblib")
feature_cols = joblib.load("feature_columns_for_xgboost.joblib")

app = dash.Dash(__name__)
app.title = "Inventory Demand Forecasting"

app.layout = html.Div([
    html.H1("Smart Inventory Demand Forecasting"),
    
    dcc.Upload(
        id='upload-data',
        children=html.Div(['Drag and Drop or ', html.A('Select CSV File')]),
        style={'width': '60%', 'margin': 'auto', 'padding': '20px', 
               'borderWidth': '2px', 'borderStyle': 'dashed', 'borderRadius': '5px', 'textAlign': 'center'},
        multiple=False
    ),
    
    html.Div(id='upload-status'),
    html.Div(id='prediction-output')
])

def preprocess(df):
    df['Date'] = pd.to_datetime(df['Date'])
    df['year'] = df['Date'].dt.year
    df['month'] = df['Date'].dt.month
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['week_of_year'] = df['Date'].dt.isocalendar().week.astype(int)

    df['Demand_lag1'] = df['Demand Forecast'].shift(1).ffill().fillna(0)
    df['Demand_lag7'] = df['Demand Forecast'].shift(7).ffill().fillna(0)
    df['Demand_lag30'] = df['Demand Forecast'].shift(30).ffill().fillna(0)

    df['Price_Discount_Interaction'] = df['Price'] * df['Discount']
    df['Price_CompetitorPrice_Interaction'] = df['Price'] * df['Competitor Pricing']
    df['Price_Squared'] = df['Price'] ** 2
    df['Competitor_Pricing_Squared'] = df['Competitor Pricing'] ** 2

    categorical_cols = ['Category', 'Region', 'Weather Condition', 'Seasonality']
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=False)

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_cols]
    num_cols = df.select_dtypes(include=np.number).columns
    df[num_cols] = scaler.transform(df[num_cols])
    return df

@app.callback(
    Output('upload-status', 'children'),
    Output('prediction-output', 'children'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename')
)
def update_output(contents, filename):
    if contents is None:
        return "", "Upload a CSV file to see demand predictions."
    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    try:
        df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
    except Exception as e:
        return "There was an error processing this file.", ""
    
    try:
        df_proc = preprocess(df)
        preds = model.predict(df_proc)
        df['Predicted Demand'] = preds.round(2)
        
        # Simple reorder alert: stockout risk if inventory < predicted demand
        # If your CSV uses 'Inventory Level' instead of 'Inventory':
        if 'Inventory Level' in df.columns and 'Inventory' not in df.columns:
            df['Inventory'] = df['Inventory Level']
        df['Reorder Alert'] = np.where(df['Inventory'] < df['Predicted Demand'], "⚠️ Reorder Needed", "OK")
        
        table = html.Table([
            html.Thead([html.Tr([html.Th(col) for col in ['Product ID', 'Date', 'Inventory', 'Predicted Demand', 'Reorder Alert']])]),
            html.Tbody([
                html.Tr([
                    html.Td(df.iloc[i][col]) for col in ['Product ID', 'Date', 'Inventory', 'Predicted Demand', 'Reorder Alert']
                ]) for i in range(min(len(df), 20))
            ])
        ])
        
        return f"File '{filename}' processed successfully.", table
    except Exception as e:
        return f"Error during prediction: {str(e)}", ""

app.run(debug=True)
