# AQI + Historical Weather + GWO Research Lab

Streamlit research app that fuses city-level AQI data (2021–2024) with historical
weather, engineers lag/rolling/temporal features, selects features with Grey Wolf
Optimization (GWO), trains ML regressors + an AQI-category classifier, forecasts
future AQI, and explains models with SHAP/LIME.

## Included data

- `AQI_Updated.csv` — daily city-level AQI + pollutants, 2021–2024
- `DST_XAI_AQ_Modeling_Dataset_Weather_AQI_Only_2021_2024.csv` — weather+AQI dataset

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then upload both CSVs in the Data tab and step through the tabs:
Fusion → Features → GWO → ML → Category → Forecast → SHAP/LIME → Early Warning → Export.
