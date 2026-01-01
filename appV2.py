import dash
from dash import dcc, html, Input, Output, State
import pandas as pd
import numpy as np
import joblib
import base64
import io
import plotly.express as px

# Load artifacts
model = joblib.load("final_xgboost_model.joblib")
scaler = joblib.load("scaler_for_xgboost.joblib")
feature_cols = joblib.load("feature_columns_for_xgboost.joblib")

app = dash.Dash(__name__)
app.title = "Inventory Demand Forecasting"

app.layout = html.Div([
    html.H1("📦 Smart Inventory Demand Forecasting", style={'textAlign': 'center'}),
    
    dcc.Upload(
        id='upload-data',
        children=html.Div(['📁 Drag and Drop or ', html.A('Select CSV File')]),
        style={
            'width': '60%', 'margin': 'auto', 'padding': '20px',
            'borderWidth': '2px', 'borderStyle': 'dashed', 'borderRadius': '5px',
            'textAlign': 'center'
        },
        multiple=False
    ),

    html.Div(id='upload-status', style={'textAlign': 'center', 'margin': '10px', 'color': 'green'}),
    html.Div(id='prediction-output'),
    dcc.Graph(id='bar-chart')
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
    Output('bar-chart', 'figure'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename')
)
def update_output(contents, filename):
    if contents is None:
        return "", "", dash.no_update

    content_type, content_string = contents.split(',')
    decoded = base64.b64decode(content_string)
    try:
        df = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
    except Exception as e:
        return "❌ Error reading file.", "", dash.no_update

    try:
        # Ensure Inventory column present
        if 'Inventory Level' in df.columns and 'Inventory' not in df.columns:
            df['Inventory'] = df['Inventory Level']
        
        df_proc = preprocess(df)
        preds = model.predict(df_proc)
        df['Predicted Demand'] = preds.round(2)

        df['Reorder Alert'] = np.where(df['Inventory'] < df['Predicted Demand'], "⚠️ Reorder Needed", "✅ OK")

        table_rows = []
        for _, row in df.iterrows():
            alert = row['Reorder Alert']
            color = 'red' if "Reorder" in alert else 'green'
            table_rows.append(html.Tr([
                html.Td(row['Product ID']),
                html.Td(row['Date']),
                html.Td(row['Inventory']),
                html.Td(row['Predicted Demand']),
                html.Td(alert, style={'color': color, 'fontWeight': 'bold'})
            ]))

        table = html.Table([
            html.Thead(html.Tr([html.Th(col) for col in ['Product ID', 'Date', 'Inventory', 'Predicted Demand', 'Reorder Alert']])),
            html.Tbody(table_rows)
        ], style={'width': '100%', 'marginTop': '20px'})

        # Bar Chart
        fig = px.bar(
            df.head(20),  # limit to first 20 for readability
            x='Product ID',
            y=['Inventory', 'Predicted Demand'],
            barmode='group',
            title="Inventory vs Predicted Demand"
        )

        return f"✅ File '{filename}' processed successfully.", table, fig

    except Exception as e:
        return f"❌ Prediction Error: {str(e)}", "", dash.no_update


if __name__ == '__main__':
    app.run(debug=True)
