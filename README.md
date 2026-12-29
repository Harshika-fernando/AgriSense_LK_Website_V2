# AgriSense LK — Vegetable Price Forecasting

Academic Applied ML application for Sri Lankan retail vegetable price forecasting. This app uses the original CatBoost model exported from the student's Google Colab notebook. It does not retrain or simulate predictions.

## Run locally
Use Python 3.12 (tested). The requirements use pandas 2.3.3 for compatibility with Python 3.14 installers; test runtime on your Windows machine. Open a terminal inside this folder.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For a clean virtual environment on Windows: `python -m venv .venv`, then ` .venv\Scripts\activate`, then run the commands above.

The browser should open at http://localhost:8501. If you are upgrading the earlier version, stop the server with Ctrl+C, then install requirements and run the updated folder. You do not need to retrain the model.

## Deploy to Streamlit Community Cloud
Create your own GitHub repository and upload the whole contents of this folder, including the assets and model file. The main file is `app.py` and dependencies are in `requirements.txt`. Sign in to https://share.streamlit.io/ and deploy the app from that repository. Choose Python 3.11 or 3.12 if offered. Test predictions and download features on the deployed URL before submission. This bundle is not already publicly deployed.

## How to use
* Home shows dataset coverage and recent observed prices.
* Price forecast: choose a vegetable and either the last four published DCS prices or enter four consecutive recent prices from oldest to newest. Generate the four future reporting-period forecasts. Choose a quantity and forecast period for a budget estimate or download a CSV or PDF report including the chart.
* Price insights: filter historical observations by vegetable and years; toggle weekly and monthly charts, zoom and filter; compare and sort forecasts using the same latest official input period. Download PDF and CSV reports for both views.
* About: sources, method overview, coverage and limitations.

## Model and source data
* CatBoost exported from Colab, with depth 8, learning rate 0.03, 473 iterations; 12 inputs, direct multi-horizon forecasts.
* The model uses 41,665 engineered examples from the complete 2017–2026 dataset for deployment. The accompanying comparison CSV and forecast evaluation CSV are from the separate held-out 2026 evaluation of an earlier 2017–2025 trained version, not an independent evaluation of the production model.
* Dataset: 11,496 product-period records, 24 vegetables, 11,247 observed prices; January 2017 through December 2026 week 3.
* Department of Census and Statistics, Sri Lanka. https://www.statistics.gov.lk/DashBoard/Prices/ and https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices .
* DCS collects Colombo District average retail prices. Coverage of contributing markets changed in February 2023. The app uses four DCS reporting periods per month, not the ISO week calendar. The data are nominal LKR/kg, not current market quotes.
* Actual latest official data in the supplied file end at W3 Dec 2026. The default forecast is relative to that period; it is not a live forecast tied to the system date. Missing data are not imputed at inference. User-entered prices are scenarios and should be from the same location/unit.
* The forecast horizon can be up to four reporting periods. Predictions do not guarantee actual retail prices; longer periods are less reliable. No confidence interval is displayed because one has not been calibrated.
* Source image: "Carrot Plantation.jpg" by Mhmshabeer, Wikimedia Commons, https://commons.wikimedia.org/wiki/File:Carrot_Plantation.jpg, CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/. The included original photo is displayed using a CSS gradient overlay; retain attribution.

## Testing
```bash
python test_app.py
```
The tests load the supplied model and compare all vegetable forecasts, check feature calculations and period transitions, verify invalid input handling, then exercise page navigation, budget inputs, automatic and manual forecast paths.

## Files
* `app.py` — Streamlit UI
* `forecasting.py` — validated CatBoost inference
* `agrisense_model.cbm`, `model_metadata.json` — trained model and feature specification
* `DCS_Vegetable_Prices_2017_2026.csv` — prepared data
* `model_comparison.csv`, `forecast_evaluation.csv`, `hyperparameter_tuning.csv` — student's reported training/evaluation outcomes, retained for the academic report; not displayed on the consumer UI
* `test_app.py` — smoke tests
* `assets/farm.jpg` — credited photo

* `pdf_reports.py` — branded PDF export with chart and selected data.
