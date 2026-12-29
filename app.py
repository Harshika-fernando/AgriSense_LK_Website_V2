"""AgriSense LK — Streamlit front end for the provided CatBoost model."""
import base64
from html import escape
from pathlib import Path
import calendar
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pdf_reports import make_pdf
from forecasting import (
    ROOT, PRICE, display, period_label, period_parts, period_index,
    load_bundle, observed_prices, predict, latest_comparison,
)

st.set_page_config(page_title="AgriSense LK | Vegetable Price Forecasts",
                   page_icon="🌱", layout="wide", initial_sidebar_state="collapsed")

GREEN="#185b42"
DARK="#153d2e"
GOLD="#bb7934"
MUTED="#607267"
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, #root, [class*="css"] {font-family: 'DM Sans', sans-serif;}
html, body {height:100%;overflow:hidden!important;}
#root {height:100%;min-height:100vh;overflow:hidden!important;}
.stApp {background:#f6f7f0;color:#20392c;}
[data-testid="stAppViewContainer"] {height:100vh!important;min-height:100vh;overflow:hidden!important;}
[data-testid="stMain"] {box-sizing:border-box;height:100vh!important;min-height:0!important;overflow-y:scroll!important;overflow-x:hidden!important;scrollbar-gutter:stable;scrollbar-color:#9caf9e #edf2eb;}
[data-testid="stAppViewContainer"] .main .block-container, .block-container {box-sizing:border-box;max-width:none!important;width:100%!important;margin-left:auto!important;margin-right:auto!important;padding:6.5rem clamp(1.2rem,3vw,3.5rem) 2rem!important;}
[data-testid="stMainBlockContainer"] {height:auto!important;overflow:visible!important;}
[data-testid="stHeader"] {background:transparent;z-index:900!important;pointer-events:none!important;}
[data-testid="stToolbar"] {z-index:900!important;pointer-events:none!important;}
[data-testid="stMainMenuButton"] {position:relative!important;z-index:1100!important;pointer-events:auto!important;}
footer {visibility:hidden;}
h1,h2,h3 {font-family:'Manrope',sans-serif !important;letter-spacing:-.045em;color:#153d2e;}
h1 {font-weight:800!important;}
p, label, [data-testid="stMarkdownContainer"] {color:#294438;}
.brand{display:flex;align-items:center;gap:12px;font-weight:800;color:#153d2e;font-size:26px;letter-spacing:-1.5px;}
.brand-icon{background:#174d37;color:#e1efc8;border-radius:12px;display:inline-grid;place-items:center;width:44px;height:44px;font-size:24px;}
.brand-sub{font-size:11px;color:#607267;font-weight:500;letter-spacing:.02em;margin-top:-1px;}
.navrule{border-bottom:1px solid #d9e2d5;margin:0 0 19px;}
.hero{min-height:352px;overflow:hidden;border-radius:24px;background-color:#153d2e;background-size:cover;background-position:center 72%;display:flex;align-items:center;padding:49px 48px;color:white;box-shadow:0 15px 32px rgba(21,61,46,.10);}
.hero .hero-inner{max-width:700px;}
.hero h1{color:#fff!important;font-size:clamp(34px,4vw,56px);line-height:1.07;margin:12px 0 18px;letter-spacing:-2px;}
.hero p{color:#e7f1e2!important;font-size:18px;max-width:455px;line-height:1.55;margin:0;}
.hero-kicker{color:#d5f0b4;font-size:12px;font-weight:700;letter-spacing:1.8px;text-transform:uppercase;}
.page-banner{background:#e4ecdd;border-radius:18px;padding:24px 30px;margin-bottom:6px;}
.page-banner h1{font-size:35px;line-height:1.15;margin:0 0 4px;}
.page-banner p{margin:4px 0 0;color:#53675a;font-size:15px;}
.stat{padding:19px 21px;background:#fff;border:1px solid #e1e8dc;border-radius:16px;min-height:106px;}
.stat-label{font-size:13px;color:#607267;font-weight:600;}
.stat-value{font-size:27px;font-weight:800;letter-spacing:-1.3px;color:#153d2e;margin:6px 0 2px;}
.stat-note{font-size:12px;color:#607267;}
.forecastcard{background:#fff;border:1px solid #dce5da;padding:19px;border-radius:16px;min-height:132px;}
.forecastcard.lead{background:#174c37;border-color:#174c37;}
.forecastcard .period{font-size:12px;color:#5d7365;font-weight:600;}
.forecastcard .amount{font-size:29px;font-weight:800;color:#174c37;letter-spacing:-1.5px;margin:6px 0;}
.forecastcard .unit{font-size:12px;color:#5d7365;}
.forecastcard.lead .period,.forecastcard.lead .unit{color:#d4e8cb;}
.forecastcard.lead .amount{color:#fff;}
.mini{font-size:12px;color:#5c7263;}
.panelnote{font-size:13px;color:#637667;background:#ebf1e5;border-left:3px solid #71966b;border-radius:6px;padding:11px 15px;}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border-color:#dee7da;border-radius:17px;}
.stButton > button, .stDownloadButton > button {border-radius:11px;font-weight:700;min-height:44px;border:1px solid #b9cdbb;background:#fff;color:#185b42!important;}
.stButton > button *, .stDownloadButton > button * {color:inherit!important;}
.stButton > button:hover, .stDownloadButton > button:hover {border-color:#185b42;background:#edf5ec;color:#12432f!important;}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {background:#185b42;border-color:#185b42;color:#fff!important;}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {background:#12432f;border-color:#12432f;color:#fff!important;}
.stButton > button:disabled, .stDownloadButton > button:disabled {color:#607267!important;opacity:.72;}
[data-testid="stRadio"] [role=radiogroup]{gap:15px;flex-wrap:wrap;}
[data-testid="stRadio"] label{font-weight:600;font-size:14px;}
[data-baseweb="select"]>div, [data-testid="stNumberInput"] input{border-radius:9px;}
.small-footer {border-top:1px solid #dce4d8;color:#718275;margin:24px 0 0;padding:16px 0;font-size:12px;}

/* Responsive application shell and readable analytics typography. */
html,body {font-size:18px;}
.stApp {background:#f2f5ef;}
[data-testid="stMarkdownContainer"] p, [data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label, [data-testid="stCaptionContainer"] p {font-size:16px;line-height:1.55;}
[data-testid="stWidgetLabel"] p {font-weight:650;color:#244636;}
[data-testid="stCaptionContainer"] p {color:#586d60;}
[data-baseweb="select"], [data-baseweb="input"], [data-testid="stNumberInput"] input {font-size:17px!important;}
[data-testid="stTab"] p {font-size:17px;font-weight:650;}
.stButton button p,.stDownloadButton button p {font-size:16px!important;font-weight:700;color:inherit!important;}
.stButton > button,.stDownloadButton > button {min-height:48px;transition:background .16s,border-color .16s;}
.brand{font-size:28px;letter-spacing:-1.2px;line-height:1.2;}
.brand-sub{font-size:14px;letter-spacing:0;line-height:1.5;}
.brand-icon{width:48px;height:48px;}
.st-key-brand_home button {position:relative!important;display:flex!important;align-items:center!important;text-align:left!important;width:280px!important;max-width:100%!important;height:76px!important;min-height:76px!important;padding:0 0 20px!important;border:0!important;border-radius:0!important;background:transparent!important;color:#153d2e!important;box-shadow:none!important;justify-content:flex-start!important;}
.st-key-brand_home button:hover {background:transparent!important;color:#185b42!important;}
.st-key-brand_home button::before {content:"🌱";position:absolute;left:0;top:50%;transform:translateY(-50%);display:grid;place-items:center;width:48px;height:48px;border-radius:12px;background:#174d37;color:#e1efc8;font-size:24px;}
.st-key-brand_home button::after {content:"Vegetable price forecasting";position:absolute;left:60px;bottom:5px;font-family:'DM Sans',sans-serif;font-size:14px;font-weight:500;letter-spacing:0;color:#607267;white-space:nowrap;}
.st-key-brand_home button [data-testid="stMarkdownContainer"] {width:100%;}
.st-key-brand_home button p {margin:0!important;padding-left:60px;font-family:'Manrope',sans-serif!important;font-size:28px!important;font-weight:800!important;letter-spacing:-1.2px;line-height:1.2;color:inherit!important;}
.st-key-brand_home button:focus-visible {outline:3px solid #bb7934!important;outline-offset:4px;}
.navrule{margin:8px 0 20px;}
.st-key-app_header {position:fixed;top:0;left:0;right:0;z-index:1000;box-sizing:border-box;width:100%;min-height:88px;margin:0;padding:.65rem clamp(1.2rem,3vw,3.5rem);background:rgba(247,249,245,.97);backdrop-filter:blur(10px);box-shadow:0 5px 18px rgba(21,61,46,.09);}
.st-key-app_header [data-testid="stHorizontalBlock"] {align-items:center;min-height:68px;}
.st-key-main_nav [role=radiogroup]{gap:4px;background:white;border:1px solid #dce6da;padding:5px;border-radius:999px;justify-content:flex-end;flex-wrap:wrap;}
.st-key-main_nav [role=radiogroup] label{margin:0;padding:8px 15px;border-radius:999px;transition:background .2s,color .2s,box-shadow .2s;cursor:pointer;}
.st-key-main_nav [role=radiogroup] label > div:first-child {margin:0;width:0;opacity:0;overflow:hidden;}
.st-key-main_nav label[data-testid="stRadioOption"] > div:first-of-type > div:first-of-type {display:none!important;}
.st-key-main_nav [role=radiogroup] label:has(input:checked){background:#e0eedf;color:#185b42;}
.st-key-main_nav [role=radiogroup] label:hover{background:#ebf2e9;color:#185b42;}
.st-key-main_nav [role=radiogroup] label p{margin:0;color:inherit!important;font-weight:650;}
.st-key-main_nav [role=radiogroup] label:has(input:focus-visible){outline:3px solid #bb7934;outline-offset:2px;}
.hero{min-height:380px;padding:48px 55px;background-position:center 72%;}
.hero-actions-gap {height:18px;}
.hero p{font-size:20px;}
.page-banner{background:linear-gradient(118deg,#143c2e,#2b7652);color:#fff;padding:20px 26px;border-radius:18px;box-shadow:0 6px 18px #183a2612;}
.page-banner h1{color:white!important;font-size:clamp(29px,2.6vw,36px);}
.page-banner p{font-size:16px;color:#e4efe6!important;}
.stat{min-height:126px;padding:22px 25px;border:1px solid #dce6db;border-radius:16px;box-shadow:0 4px 15px #193d2c08;}
.stat-value{font-size:clamp(25px,2.3vw,36px);line-height:1.15;}
.stat-label{font-size:15px;}
.stat-note{font-size:14px;margin-top:6px;}
.forecastcard{min-height:156px;padding:24px;}
.forecastcard .period,.forecastcard .unit{font-size:15px;}
.forecastcard .amount{font-size:clamp(25px,2.3vw,38px);}
.panelnote{font-size:15px;padding:14px 18px;}
.small-footer{font-size:14px;}
[data-testid="stPlotlyChart"]{background:#fff;border:1px solid #dfe7dc;border-radius:16px;padding:10px 14px;box-shadow:0 4px 15px #193d2c08;}
[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden;}
.stat,.forecastcard,[data-testid="stVerticalBlockBorderWrapper"] {transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease,background-color .22s ease;}
.stat:hover,.forecastcard:hover,[data-testid="stVerticalBlockBorderWrapper"]:hover {transform:translateY(-3px);border-color:#b8d1ba;box-shadow:0 10px 22px rgba(24,91,66,.10);}
.stat:hover,[data-testid="stVerticalBlockBorderWrapper"]:hover {background-color:#fbfdf9;}
.forecastcard:not(.lead):hover {background-color:#fbfdf9;}
.forecastcard {margin-bottom:14px;}
[data-testid="stCaptionContainer"] p {color:#4e6354!important;}
@media(max-width:760px){
  [data-testid="stAppViewContainer"] .main .block-container,.block-container{padding:12.3rem .85rem 1.4rem!important;}
  .st-key-app_header{padding:.55rem .85rem;min-height:unset;}
  .st-key-app_header [data-testid="stHorizontalBlock"]{flex-direction:column;align-items:stretch;gap:.25rem!important;}
  .st-key-app_header [data-testid="stHorizontalBlock"] > div{width:100%!important;flex:1 1 auto!important;}
  .st-key-main_nav [role=radiogroup]{justify-content:center;border-radius:16px;}
  .st-key-main_nav [role=radiogroup] label{padding:7px 10px;font-size:14px;}
  .hero{min-height:300px;padding:28px 23px}.hero h1{font-size:36px}.hero p{font-size:15px}
  .page-banner{padding:17px 19px}.page-banner h1{font-size:28px}.stat-value{font-size:23px}
}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{scroll-behavior:auto!important;transition:none!important;animation:none!important}.stat:hover,.forecastcard:hover,[data-testid="stVerticalBlockBorderWrapper"]:hover{transform:none!important;}}
</style>
""",unsafe_allow_html=True)

@st.cache_resource
def bundle():
    return load_bundle()

@st.cache_data(show_spinner=False)
def comparison():
    d, m, model=bundle()
    return latest_comparison(d,m,model)

data, meta, model=bundle()
origin=int(meta["latest_period"])
vegetables=sorted(data.vegetable_type.unique(),key=display)
valid_count=int(data[PRICE].notna().sum())

def nav_to(page):
    st.session_state.page=page

def card(label,value,note=""):
    st.markdown(f'<div class="stat"><div class="stat-label">{escape(str(label))}</div>'
                f'<div class="stat-value">{escape(str(value))}</div>'
                f'<div class="stat-note">{escape(str(note))}</div></div>',unsafe_allow_html=True)

def money(x): return f"Rs. {x:,.2f}"
def banner(title,caption):
    st.markdown(f'<div class="page-banner"><h1>{escape(title)}</h1><p>{escape(caption)}</p></div>',unsafe_allow_html=True)

def chart_layout(fig,ytitle="Retail price (LKR/kg)",height=430):
    fig.update_layout(template="plotly_white",paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",height=height,margin=dict(l=45,r=65,t=68,b=58),
        font=dict(family="DM Sans, Arial",color="#294838",size=15),
        legend=dict(orientation="h",y=1.10,x=0,font=dict(size=15)),hovermode="x unified",
        yaxis=dict(title=ytitle,gridcolor="#e6ece3",zeroline=False,automargin=True),
        xaxis=dict(gridcolor="#edf1eb",zeroline=False,automargin=True))
    return fig

def plot_prices(veg,history_end,result=None,manual_prices=None):
    fig=go.Figure()
    if manual_prices is None:
        h=data[(data.vegetable_type==veg)&(data.period_index.between(history_end-11,history_end))]
        x=h.period_index.tolist(); y=h[PRICE].tolist()
        labels=h.period_index.map(period_label).tolist()
        name="DCS observed price"
    else:
        x=list(range(history_end-3,history_end+1));y=list(manual_prices)
        labels=[period_label(i) for i in x]; name="User-entered price"
    fig.add_trace(go.Scatter(x=x,y=y,customdata=labels,mode="lines+markers",name=name,
        line=dict(color=GREEN,width=3),marker=dict(size=6),connectgaps=False,
        hovertemplate="%{customdata}<br>Rs. %{y:,.2f}/kg<extra></extra>"))
    if result is not None:
        last=y[-1]
        fx=[history_end]+result.period_index.tolist()
        fy=[last]+result.estimated_price_lkr_per_kg.tolist()
        fig.add_trace(go.Scatter(x=fx,y=fy,customdata=[period_label(history_end)]+result.reporting_period.tolist(),
            mode="lines+markers",name="Model estimate",line=dict(color=GOLD,dash="dash",width=3),
            marker=dict(size=8),hovertemplate="%{customdata}<br>Rs. %{y:,.2f}/kg<extra></extra>"))
        fig.add_vrect(x0=history_end+.5,x1=fx[-1]+.5,fillcolor="#e5efde",opacity=.45,line_width=0,layer="below")
    end=history_end+4 if result is not None else history_end
    ticks=list(range(max(1,x[0]),end+1,2))
    if end not in ticks: ticks.append(end)
    fig.update_xaxes(tickvals=ticks,ticktext=[period_label(i) for i in ticks],tickangle=-30,title=None)
    return chart_layout(fig)

def show_home():
    photo_path=ROOT/"assets"/"hero.png"
    photo=base64.b64encode(photo_path.read_bytes()).decode() if photo_path.exists() else ""
    bg=f"linear-gradient(90deg,rgba(10,43,29,.97) 0%,rgba(13,54,35,.88) 42%,rgba(14,52,34,.34) 100%),url('data:image/png;base64,{photo}')" if photo else "linear-gradient(120deg,#133e2e,#427955)"
    st.markdown(f'<section class="hero" style="background-image:{bg}"><div class="hero-inner">'
        '<h1>Know the price.<br>Plan with confidence.</h1>'
        '<p>Explore Colombo District prices and four-period vegetable forecasts.</p></div></section>',unsafe_allow_html=True)
    st.markdown('<div class="hero-actions-gap"></div>',unsafe_allow_html=True)
    a,b,c=st.columns([1,1,2])
    a.button("Explore price forecasts",type="primary",on_click=nav_to,args=("Price forecast",),width="stretch")
    b.button("Browse price trends",on_click=nav_to,args=("Price insights",),width="stretch")
    st.write("")
    s=st.columns(3)
    with s[0]: card("Reported price observations",f"{valid_count:,}","Verified published prices")
    with s[1]: card("Vegetable varieties",len(vegetables),"Up-country & low-country")
    with s[2]: card("Latest DCS reporting period",period_label(origin),"Colombo District average")
    st.write("")
    left,right=st.columns([1.55,1])
    with left:
        st.subheader("Price snapshot")
        st.caption("Latest reported price per kilogram · selected common vegetables")
        snapshot=data[data.period_index.eq(origin)&data.vegetable_type.isin(["Carrot","Brinjal","Beans Green","Tomatoe No1.","Red Pumpkin","Leeks"])].copy()
        snapshot["Vegetable"]=snapshot.vegetable_type.map(display)
        snapshot=snapshot.sort_values(PRICE)
        fig=go.Figure(go.Bar(x=snapshot[PRICE],y=snapshot.Vegetable,orientation="h",marker_color="#498762",
           text=[f"Rs. {x:,.0f}" for x in snapshot[PRICE]],textposition="outside",cliponaxis=False,
           hovertemplate="%{y}: Rs. %{x:,.2f}/kg<extra></extra>"))
        fig=chart_layout(fig,"",310);fig.update_xaxes(title="LKR/kg",range=[0,snapshot[PRICE].max()*1.25]);fig.update_yaxes(title=None,gridcolor="#fff")
        st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"scrollZoom":True,"responsive":True})
    with right:
        with st.container(border=True):
            st.subheader("Make a shopping plan")
            st.write("Choose a vegetable, review its next four reporting-period estimates, and calculate an estimated purchase cost.")
            st.markdown('<div class="panelnote">Estimates use the latest published observations, not live shop prices.</div>',unsafe_allow_html=True)
            st.button("Start a forecast",on_click=nav_to,args=("Price forecast",),width="stretch",key="home_start")

def show_forecast():
    banner("Price forecast","Estimate retail prices for the next four DCS reporting periods.")
    left,right=st.columns([1,1.65],gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Forecast settings")
            veg=st.selectbox("Vegetable",vegetables,index=vegetables.index("Carrot"),format_func=display,key="forecast_veg")
            source=st.radio("Price inputs",["Latest official prices","Enter recent prices"],key="forecast_source")
            custom=source=="Enter recent prices"
            prices=None
            try:
                existing=observed_prices(data,veg,origin)
            except ValueError:
                existing=None
            if custom:
                st.caption("Enter the latest four consecutive reporting prices from oldest to newest.")
                y,m,w=period_parts(origin)
                a,b,c=st.columns(3)
                with a: y=st.number_input("Year",2017,2100,y,key="manual_year")
                with b: m=st.selectbox("Month",range(1,13),index=m-1,format_func=lambda n:calendar.month_abbr[n],key="manual_month")
                with c: w=st.selectbox("Week",range(1,5),index=w-1,key="manual_week")
                end=period_index(y,m,w)
                defaults=existing or [100.0]*4
                prices=[]
                for j in range(4):
                    prices.append(st.number_input(f"{period_label(end-3+j) if end-3+j>=1 else 'Prior period'} · LKR/kg",min_value=0.01,max_value=1_000_000.0,value=float(defaults[j]),step=5.0,key=f"manual_{veg}_{j}"))
                if end<4: st.warning("Choose a reporting period with four consecutive periods available.")
            else:
                end=origin; prices=existing
                st.caption("Source: Department of Census and Statistics")
                if prices:
                    card("Last observed price",money(prices[-1])+ " / kg",period_label(end))
                    st.caption("The previous four observations are filled automatically.")
                else:
                    st.warning("Recent observations are missing; enter your own four consecutive prices.")
            if custom and prices:
                known=data.loc[data.vegetable_type.eq(veg),PRICE].dropna()
                if min(prices)<known.min() or max(prices)>known.max():
                    st.warning("One or more prices are outside the historical range; forecasts may be unreliable.")
            go=st.button("Generate forecast",type="primary",width="stretch",disabled=prices is None or end<4)
            sig=(veg,source,end,tuple(prices or []))
            if st.button("Clear forecast",width="stretch"):
                st.session_state.pop("forecast_result",None)
            if go:
                try:
                    result=predict(data,meta,model,veg,end,prices)
                    st.session_state["forecast_result"]=(sig,result)
                except ValueError as exc:
                    st.error(str(exc))
    with right:
        saved=st.session_state.get("forecast_result")
        result=saved[1] if saved is not None and saved[0]==sig else None
        if result is None:
            st.subheader(f"{display(veg)} · recent prices")
            if prices is not None and end>=4:
                st.plotly_chart(plot_prices(veg,end,manual_prices=prices if custom else None),width="stretch",config={"displaylogo":False,"scrollZoom":True,"responsive":True})
            st.info("Adjust the settings and select Generate forecast to see the estimates.")
        else:
            st.subheader(f"{display(veg)} · forecast")
            st.caption(f"From {period_label(end)} · {'User-entered scenario' if custom else 'DCS observed prices'} · Colombo District")
            cards=st.columns(2)
            for i,r in result.iterrows():
                col=cards[i%2]
                with col:
                    st.markdown(f'<div class="forecastcard {"lead" if i==0 else ""}"><div class="period">{escape(r.reporting_period)} · +{int(r.horizon)}</div>'
                     f'<div class="amount">{money(r.estimated_price_lkr_per_kg)}</div><div class="unit">per kg · {r.change_pct:+.1f}% vs latest input</div></div>',unsafe_allow_html=True)
            st.markdown("")
            forecast_fig=plot_prices(veg,end,result,manual_prices=prices if custom else None)
            st.plotly_chart(forecast_fig,width="stretch",config={"displaylogo":False,"scrollZoom":True,"responsive":True})
            st.caption("Solid line: observed/input prices. Dashed line: CatBoost point estimates. Uncertainty grows farther ahead.")
            with st.container(border=True):
                st.subheader("Budget calculator")
                qtycol,weekcol=st.columns(2)
                with qtycol:
                    qty=st.number_input("Quantity (kg)",min_value=0.01,max_value=100000.0,value=5.0,step=.5,key="budget_qty")
                with weekcol:
                    horizon=st.selectbox("Reporting period",result.horizon.tolist(),format_func=lambda h:result.loc[result.horizon.eq(h),"reporting_period"].iloc[0],key="budget_period")
                price=float(result.loc[result.horizon.eq(horizon),"estimated_price_lkr_per_kg"].iloc[0])
                card("Estimated total cost",money(price*qty),f"{qty:g} kg × {money(price)}/kg")
                export=result.copy()
                export.insert(0,"vegetable",display(veg))
                export["area"]="Colombo District"
                export["input_source"]="manual scenario" if custom else "DCS"
                export["origin_period"]=period_label(end)
                export["estimated_cost_lkr"]=(export.estimated_price_lkr_per_kg*qty).round(2)
                export["estimated_price_lkr_per_kg"]=export.estimated_price_lkr_per_kg.round(2)
                export["change_pct"]=export.change_pct.round(2)
                export["quantity_kg"]=qty
                st.markdown("#### Export your forecast")
                printable=export[["reporting_period","estimated_price_lkr_per_kg","change_pct","estimated_cost_lkr"]].copy()
                printable.columns=["Reporting period","Estimate (LKR/kg)","Change vs input (%)",f"Cost for {qty:g} kg (LKR)"]
                st.dataframe(printable,hide_index=True,width="stretch")
                csv_col,pdf_col=st.columns(2)
                csv_col.download_button("Download CSV",export.to_csv(index=False),
                    file_name="agrisense_forecast.csv",mime="text/csv",width="stretch")
                pdf_col.download_button("Download PDF",make_pdf(
                    f"{display(veg)} price forecast",f"Origin: {period_label(end)} | Input: {'User-entered scenario' if custom else 'DCS published prices'} | Last input: {money(prices[-1])}/kg",
                    printable,notes=(f"Selected budget: {qty:g} kg in {period_label(end+horizon)} = {money(price*qty)}.",
                    "CatBoost point estimates, not guaranteed prices. Four DCS reporting periods per month; uncertainty increases with horizon."),figure=forecast_fig),
                    file_name="agrisense_forecast.pdf",mime="application/pdf",width="stretch")
    st.markdown('<div class="panelnote">DCS uses four reporting periods per month, not ISO calendar weeks. Forecasts are relative to the selected input period. Actual shop prices may differ.</div>',unsafe_allow_html=True)

def show_insights():
    banner("Price insights","Explore historical retail prices and compare upcoming vegetable prices.")
    tabs=st.tabs(["Historical trends","Vegetable comparison"])
    with tabs[0]:
        with st.container(border=True):
            a,b,c=st.columns([1.8,1.2,1])
            with a:
                selected=st.multiselect("Vegetables to compare",vegetables,default=["Carrot","Brinjal"],format_func=display,max_selections=5)
            with b:
                yr=st.slider("Year range",int(data.year.min()),int(data.year.max()),(2023,2026))
            with c:
                frequency=st.selectbox("Chart frequency",["Weekly reporting periods","Monthly averages"])
        if not selected:
            st.info("Select at least one vegetable.")
        else:
            h=data[data.vegetable_type.isin(selected)&data.year.between(*yr)].copy()
            observed=h.dropna(subset=[PRICE])
            if observed.empty:
                st.warning("No reported prices in this selection.")
            else:
                mean_prices=observed.groupby("vegetable_type")[PRICE].mean()
                if len(selected)==1:
                    one=observed[observed.vegetable_type.eq(selected[0])].sort_values("period_index")
                    stat_cards=st.columns(4)
                    with stat_cards[0]: card("Lowest recorded",money(one[PRICE].min())+"/kg",display(selected[0]))
                    with stat_cards[1]: card("Average price",money(one[PRICE].mean())+"/kg",f"{len(one):,} observations")
                    with stat_cards[2]: card("Highest recorded",money(one[PRICE].max())+"/kg",display(selected[0]))
                    with stat_cards[3]: card("Latest available",money(one[PRICE].iloc[-1])+"/kg",one.week_label.iloc[-1])
                    st.subheader("Retail price movements")
                else:
                    a,b,c,d=st.columns(4)
                    with a: card("Observed prices",f"{len(observed):,}",f"{yr[0]}–{yr[1]}")
                    with b: card("Vegetables selected",len(selected),"Compare up to five")
                    with c: card("Lowest average",money(mean_prices.min())+"/kg",display(mean_prices.idxmin()))
                    with d: card("Highest average",money(mean_prices.max())+"/kg",display(mean_prices.idxmax()))
                st.subheader("Retail price movements")
                st.caption("Hover over a reporting period to compare values, drag to zoom, or double-click to reset. Select a legend item to hide a vegetable.")
                fig=go.Figure()
                colors=[GREEN,"#bd7a34","#397da1","#a2669f","#7b8842"]
                for n,v in enumerate(selected):
                    vdata=h[h.vegetable_type.eq(v)].sort_values("period_index")
                    if frequency=="Monthly averages":
                        monthly=vdata.groupby(["year","month"],as_index=False)[PRICE].mean()
                        xs=[period_index(y,m,1) for y,m in zip(monthly.year,monthly.month)]
                        ys=monthly[PRICE]
                        labels=[f"{calendar.month_abbr[m]} {y}" for y,m in zip(monthly.year,monthly.month)]
                    else:
                        xs=vdata.period_index; ys=vdata[PRICE]; labels=vdata.week_label
                    fig.add_trace(go.Scatter(x=xs,y=ys,name=display(v),
                       mode="lines",line=dict(color=colors[n],width=3),customdata=labels,
                       connectgaps=False,hovertemplate="%{customdata}<br>Rs. %{y:,.2f}/kg<extra>%{fullData.name}</extra>"))
                step=12 if yr[1]-yr[0]<=4 else 48
                ticks=list(range(period_index(yr[0],1,1),int(h.period_index.max())+1,step))
                fig.update_xaxes(tickvals=ticks,ticktext=[period_label(i).split(" · ")[0] for i in ticks],title=None)
                chart_layout(fig,height=500)
                fig.update_layout(dragmode="zoom")
                fig.update_xaxes(rangeslider=dict(visible=True,thickness=.07))
                st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"scrollZoom":True,"responsive":True},key="history_chart")
                st.caption("Gaps indicate missing reported prices. Monthly averages use available observations only. Prices are nominal LKR, not adjusted for inflation.")
                summary=observed.groupby("vegetable_type")[PRICE].agg(["min","mean","max","count"]).reset_index()
                if len(selected)==1:
                    latest=observed.sort_values("period_index").groupby("vegetable_type")[PRICE].last()
                    summary["latest"]=summary.vegetable_type.map(latest)
                summary["vegetable_type"]=summary.vegetable_type.map(display)
                summary.columns=(["Vegetable","Lowest (LKR/kg)","Average (LKR/kg)","Highest (LKR/kg)","Observed records","Latest (LKR/kg)"] if len(selected)==1 else ["Vegetable","Lowest (LKR/kg)","Average (LKR/kg)","Highest (LKR/kg)","Observed records"])
                st.subheader("Price statistics")
                st.dataframe(summary,hide_index=True,width="stretch",height=420,column_config={
                    "Lowest (LKR/kg)":st.column_config.NumberColumn(format="%.2f"),
                    "Average (LKR/kg)":st.column_config.NumberColumn(format="%.2f"),
                    "Highest (LKR/kg)":st.column_config.NumberColumn(format="%.2f"),
                    "Latest (LKR/kg)":st.column_config.NumberColumn(format="%.2f")})
                a,b=st.columns(2)
                a.download_button("Download historical CSV",h[["year","month","week_in_month","vegetable_type",PRICE]].to_csv(index=False),file_name="agrisense_historical_prices.csv",mime="text/csv",width="stretch")
                b.download_button("Download historical PDF",make_pdf("Historical price insights",
                    f"Selection: {', '.join(map(display,selected))} | {yr[0]}–{yr[1]} | {frequency}",
                    summary,notes=("Table statistics use individual reported prices within the selected years. Missing values are excluded. Monthly chart averages use available observations only.",),figure=fig),
                    file_name="agrisense_historical_report.pdf",mime="application/pdf",width="stretch")
    with tabs[1]:
        st.caption(f"Forecasts using the latest four DCS reporting prices ending {period_label(origin)}.")
        with st.container(border=True):
            a,b,c=st.columns(3)
            with a: horizon=st.selectbox("Forecast period (from latest data)",[1,2,3,4],format_func=lambda h:period_label(origin+h))
            with b: filter_category=st.selectbox("Vegetable category",["All"]+sorted(data.category.unique()))
            with c: order=st.selectbox("Sort by",["Lowest estimated price","Highest estimated price","Largest price increase","Largest price decrease"])
        rows=comparison()
        if rows.empty:
            st.warning("No vegetables have four consecutive observed prices.")
            return
        view=rows[rows.horizon.eq(horizon)].copy()
        if filter_category!="All":
            allowed=set(data.loc[data.category.eq(filter_category),"vegetable_type"])
            view=view[view.vegetable_type.isin(allowed)]
        if view.empty:
            st.warning("No forecasts available for this selection.")
        else:
            low=view.loc[view.estimated_price_lkr_per_kg.idxmin()]
            high=view.loc[view.estimated_price_lkr_per_kg.idxmax()]
            asc=order in ["Lowest estimated price","Largest price decrease"]
            sort_by="estimated_price_lkr_per_kg" if "estimated price" in order else "change_pct"
            view=view.sort_values(sort_by,ascending=asc)
            a,b,c,d=st.columns(4)
            with a: card("Lowest estimate",money(low.estimated_price_lkr_per_kg)+"/kg",low.vegetable)
            with b: card("Highest estimate",money(high.estimated_price_lkr_per_kg)+"/kg",high.vegetable)
            with c: card("Forecasts available",len(view),period_label(origin+horizon))
            with d: card("Below last price",int((view.change_pct<0).sum()),"Compared with latest observation")
            st.subheader("Forecast ranking")
            fig=go.Figure(go.Bar(x=view.estimated_price_lkr_per_kg,y=view.vegetable,orientation="h",
               marker_color=["#297b55" if x<0 else "#bd7934" for x in view.change_pct],
               text=[f"Rs. {v:,.0f}" for v in view.estimated_price_lkr_per_kg],textposition="outside",cliponaxis=False,
               customdata=view.change_pct,hovertemplate="%{y}<br>Rs. %{x:,.2f}/kg<br>Change: %{customdata:+.1f}%<extra></extra>"))
            fig=chart_layout(fig,"",max(520,38*len(view)+130))
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title="Estimated price (LKR/kg)",range=[0,view.estimated_price_lkr_per_kg.max()*1.32],automargin=True)
            fig.update_yaxes(title="",autorange="reversed",gridcolor="#fff")
            st.plotly_chart(fig,width="stretch",config={"displaylogo":False,"scrollZoom":True,"responsive":True})
            st.caption("Green: estimated decrease. Amber: estimated increase or no change. Comparisons are between vegetable types, not individual shops.")
            report=view[["vegetable","last_price","estimated_price_lkr_per_kg","change_pct"]].copy()
            report.columns=["Vegetable","Latest (LKR/kg)","Estimate (LKR/kg)","Change (%)"]
            st.dataframe(report,hide_index=True,width="stretch",height=520,column_config={
                "Latest (LKR/kg)":st.column_config.NumberColumn(format="%.2f"),
                "Estimate (LKR/kg)":st.column_config.NumberColumn(format="%.2f"),
                "Change (%)":st.column_config.NumberColumn(format="%.2f")})
            a,b=st.columns(2)
            a.download_button("Download comparison CSV",view.to_csv(index=False),file_name="agrisense_comparison.csv",mime="text/csv",width="stretch")
            b.download_button("Download comparison PDF",make_pdf("Vegetable forecast comparison",
                f"Target: {period_label(origin+horizon)} | Category: {filter_category} | Sorted by: {order}",
                report,notes=("CatBoost forecasts, not guaranteed prices. Changes are measured against the last observed price.",),figure=fig),
                file_name="agrisense_comparison.pdf",mime="application/pdf",width="stretch")

def show_about():
    banner("About AgriSense LK","An Applied ML project for Sri Lankan retail price forecasting.")
    a,b=st.columns([1.1,1])
    with a:
        with st.container(border=True):
            st.subheader("What this system does")
            st.write("AgriSense LK estimates the average retail price per kilogram of 24 vegetable varieties in Colombo District for four future DCS reporting periods. It uses the trained CatBoost model and the most recent four consecutive prices.")
            st.subheader("Data & provenance")
            st.markdown("[DCS weekly price dashboard](https://www.statistics.gov.lk/DashBoard/Prices/) · [Official weekly bulletins](https://www.statistics.gov.lk/InflationAndPrices/StaticalInformation/RetailPrices)")
            st.write(f"January 2017 to {period_label(origin)}. {len(data):,} product-period records; {valid_count:,} valid reported prices.")
            st.caption("Dataset collection coverage changed in February 2023. The DCS reporting schedule has four periods per month.")
    with b:
        with st.container(border=True):
            st.subheader("Limitations")
            st.markdown("- Not live or individual-market prices.\n- Forecasts are estimates, not guaranteed prices.\n- The model relies on recent input price patterns, not weather or supply-chain forecasts.\n- Longer-horizon estimates are less reliable.\n- User-entered prices are scenarios and are not official data.")
            st.caption("Academic demonstration; no affiliation with DCS.")

with st.container(key="app_header"):
    brand,menu=st.columns([1,2.5],vertical_alignment="center")
    with brand:
        st.button("AgriSense LK",key="brand_home",on_click=nav_to,args=("Home",),help="AgriSense LK home · Vegetable price forecasting")
    with menu:
        if "page" not in st.session_state: st.session_state.page="Home"
        with st.container(key="main_nav"):
            st.radio("Navigation",["Home","Price forecast","Price insights","About"],horizontal=True,key="page",label_visibility="collapsed")
{"Home":show_home,"Price forecast":show_forecast,"Price insights":show_insights,"About":show_about}[st.session_state.page]()
st.markdown('<div class="small-footer">AgriSense LK &nbsp; · &nbsp; Applied ML project &nbsp; · &nbsp; Data: Department of Census and Statistics, Sri Lanka</div>',unsafe_allow_html=True)
