"""Smoke tests for the provided model, forecast logic and Streamlit interactions."""
import numpy as np
from forecasting import *
from streamlit.testing.v1 import AppTest

def test_model():
    d,m,model=load_bundle()
    assert len(d)==11496
    assert d[PRICE].notna().sum()==11247
    assert len(model.feature_names_)==12
    comp=latest_comparison(d,m,model)
    assert len(comp)==96 and comp.vegetable_type.nunique()==24
    prices=observed_prices(d,"Carrot",479)
    feats=forecast_inputs("Carrot",product_info(d,"Carrot"),479,prices,m)
    assert len(feats)==4
    assert np.isclose(feats.rolling_std_4.iloc[0],np.std(prices,ddof=1))
    assert list(feats.target_month)==[12,1,1,1]
    assert list(feats.target_week)==[4,1,2,3]
    pred=predict(d,m,model,"Carrot",479,prices)
    assert np.allclose(pred.estimated_price_lkr_per_kg,[822.638346,716.148290,656.353996,637.403136],atol=.01)
    try:
        forecast_inputs("Carrot","Up Country Vegetables",479,[20,0,55,60],m)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonpositive price accepted.")

def test_ui():
    app=AppTest.from_file("app.py",default_timeout=45).run()
    assert not app.exception, app.exception
    app.button(key="home_start").click().run()
    assert not app.exception, app.exception
    assert app.radio(key="page").value=="Price forecast"
    next(b for b in app.button if b.label=="Generate forecast").click().run()
    assert not app.exception, app.exception
    assert app.session_state["forecast_result"][1].shape[0]==4
    app.number_input(key="budget_qty").set_value(10).run()
    assert not app.exception, app.exception
    app.radio(key="forecast_source").set_value("Enter recent prices").run()
    assert not app.exception, app.exception
    app.number_input(key="manual_Carrot_3").set_value(850.0).run()
    next(b for b in app.button if b.label=="Generate forecast").click().run()
    assert not app.exception, app.exception
    assert app.session_state["forecast_result"][0][3][-1]==850.0
    next(b for b in app.button if b.label=="Clear forecast").click().run()
    assert not app.exception, app.exception
    app.radio(key="page").set_value("Price insights").run()
    assert not app.exception, app.exception
    next(w for w in app.selectbox if w.label=="Chart frequency").set_value("Monthly averages").run()
    assert not app.exception, app.exception
    next(w for w in app.selectbox if w.label=="Sort by").set_value("Largest price decrease").run()
    assert not app.exception, app.exception
    next(w for w in app.selectbox if w.label=="Forecast period (from latest data)").set_value(4).run()
    assert not app.exception, app.exception
    app.radio(key="page").set_value("About").run()
    assert not app.exception, app.exception

def test_pdf():
    import plotly.graph_objects as go
    from pdf_reports import make_pdf
    from io import BytesIO
    d,m,model=load_bundle()
    r=predict(d,m,model,"Carrot",479,observed_prices(d,"Carrot",479))
    table=r[["reporting_period","estimated_price_lkr_per_kg"]]
    fig=go.Figure(go.Scatter(x=r.reporting_period,y=r.estimated_price_lkr_per_kg))
    pdf=make_pdf("Carrot price forecast","Colombo District",table,figure=fig,notes=("Model estimates, not guarantees.",))
    assert pdf.startswith(b"%PDF")
    assert b"%%EOF" in pdf[-30:] and len(pdf)>1000

if __name__=="__main__":
    test_model()
    test_ui()
    test_pdf()
    print("All backend and Streamlit interaction checks passed.")
