"""Direct four-horizon inference using the original AgriSense CatBoost artifact."""
from pathlib import Path
import json
import calendar
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "DCS_Vegetable_Prices_2017_2026.csv"
PRICE = "retail_price_lkr_per_kg"

DISPLAY = {"Bandakka":"Okra (Bandakka)", "Bitter Guard":"Bitter gourd",
           "Beans Butter":"Butter beans", "Beans Green":"Green beans",
           "Beet Root":"Beetroot", "Cabbagge Seed":"Cabbage (seed)",
           "Cap Chillies":"Capsicum", "KnolKhol":"Kohlrabi",
           "Raddish":"Radish", "Tomatoe No1.":"Tomato (No. 1)",
           "Vetakolu":"Ridge gourd (Vetakolu)", "Drumstick":"Drumstick",
           "Green Chillies":"Green chillies", "Ash Plantain":"Ash plantain",
           "Ash Pumpkin":"Ash pumpkin", "Red Pumpkin":"Red pumpkin",
           "Snake Gourd":"Snake gourd", "Kohila Yams":"Kohila yams",
           "Long Beans":"Long beans"}
def display(name):
    return DISPLAY.get(name, name)

def period_parts(index):
    if int(index) < 1:
        raise ValueError("Reporting period must start in January 2017 or later.")
    i = int(index)-1
    return 2017+i//48, i%48//4+1, i%4+1

def period_index(year, month, week):
    if not (2017 <= year <= 2100 and 1<=month<=12 and 1<=week<=4):
        raise ValueError("Invalid DCS reporting period.")
    return (year-2017)*48+(month-1)*4+week

def period_label(index):
    y,m,w = period_parts(index)
    return f"{calendar.month_abbr[m]} {y} · W{w}"

def load_bundle():
    metadata=json.loads((ROOT/"model_metadata.json").read_text())
    data=pd.read_csv(DATA_FILE).sort_values(["product_code","period_index"])
    if data.duplicated(["product_code","period_index"]).any():
        raise ValueError("Duplicate product-period rows.")
    if int(data.period_index.max()) != metadata["latest_period"]:
        raise ValueError("Data cutoff and model metadata disagree.")
    model=CatBoostRegressor()
    model.load_model(str(ROOT/"agrisense_model.cbm"))
    if list(model.feature_names_) != metadata["features"]:
        raise ValueError("Model feature order does not match metadata.")
    return data, metadata, model

def product_info(data, vegetable):
    r=data[data.vegetable_type==vegetable]
    if r.empty or r["category"].nunique()!=1:
        raise ValueError("Unknown or ambiguous vegetable.")
    return str(r.category.iloc[0])

def observed_prices(data, vegetable, end):
    """Four consecutive observed prices, oldest to newest; never fill gaps."""
    rows=data[data.vegetable_type.eq(vegetable)].set_index("period_index")
    vals=rows[PRICE].reindex(range(end-3,end+1)).to_numpy(float)
    if not np.all(np.isfinite(vals)) or np.any(vals<=0):
        raise ValueError("Four consecutive positive observed prices are required. Choose a different vegetable or enter recent prices.")
    return vals.tolist()

def forecast_inputs(vegetable, category, origin, prices, metadata):
    price=np.asarray(prices,dtype=float)
    if len(price)!=4 or not np.all(np.isfinite(price)) or np.any(price<=0):
        raise ValueError("Enter four positive, finite prices, oldest to newest.")
    latest,lag1,lag2,lag3=price[::-1]
    features=[]
    for h in metadata["forecast_horizons"]:
        target=origin+h
        _,m,w=period_parts(target)
        features.append(dict(vegetable_type=vegetable,category=category,
            forecast_horizon=h,target_month=m,target_week=w,
            latest_price=latest,lag_1=lag1,lag_2=lag2,lag_3=lag3,
            rolling_mean_4=float(price.mean()),rolling_std_4=float(price.std(ddof=1)),
            price_change_pct=float((latest-lag1)/lag1*100)))
    return pd.DataFrame(features)[metadata["features"]]

def predict(data, metadata, model, vegetable, origin, prices):
    inputs=forecast_inputs(vegetable,product_info(data,vegetable),origin,prices,metadata)
    values=np.asarray(model.predict(inputs),dtype=float)
    if len(values)!=4 or not np.all(np.isfinite(values)) or np.any(values<=0):
        raise ValueError("The model returned an invalid price; revise the inputs.")
    out=pd.DataFrame({"horizon":metadata["forecast_horizons"],
                      "period_index":[origin+h for h in metadata["forecast_horizons"]],
                      "estimated_price_lkr_per_kg":values})
    out["reporting_period"]=out.period_index.map(period_label)
    out["change_pct"]=(out.estimated_price_lkr_per_kg/prices[-1]-1)*100
    return out

def latest_comparison(data, metadata, model):
    origin=int(metadata["latest_period"])
    result=[]
    for veg in sorted(data.vegetable_type.unique()):
        try:
            prices=observed_prices(data,veg,origin)
            forecasts=predict(data,metadata,model,veg,origin,prices)
            for row in forecasts.to_dict("records"):
                result.append({"vegetable_type":veg,"vegetable":display(veg),
                               "last_price":prices[-1],**row})
        except ValueError:
            continue
    return pd.DataFrame(result)
