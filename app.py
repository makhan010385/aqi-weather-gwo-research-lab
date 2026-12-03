import warnings
warnings.filterwarnings("ignore")

import re
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    GradientBoostingRegressor, RandomForestClassifier
)
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score
)

try:
    from xgboost import XGBRegressor
    XGB_OK = True
except Exception:
    XGB_OK = False

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_OK = True
except Exception:
    LIGHTGBM_OK = False

try:
    from catboost import CatBoostRegressor
    CATBOOST_OK = True
except Exception:
    CATBOOST_OK = False

try:
    import shap
    SHAP_OK = True
except Exception:
    SHAP_OK = False

try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_OK = True
except Exception:
    LIME_OK = False

st.set_page_config(
    page_title="AQI + Weather GWO Research Lab",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 AQI + Historical Weather + GWO Research Lab")
st.caption(
    "AQI_Updated(2).csv (2021–2024) + India historical weather → "
    "date/city fusion → lag/rolling → GWO → ML → future AQI → "
    "SHAP/LIME → early warning"
)

# ------------------------------------------------------------
# SESSION STATE
# ------------------------------------------------------------
STATE = {
    "aqi": None, "weather": None, "integrated": None,
    "features": None, "selected": None, "gwo_history": None,
    "models": {}, "results": None, "forecast": None,
    "class_model": None, "class_results": None
}
for k, v in STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ------------------------------------------------------------
# CITY NORMALIZATION
# ------------------------------------------------------------
CITY = {
    "bangalore": ("Bangalore", 12.9716, 77.5946, "Karnataka",
                  ["bangalore", "bengaluru", "bangalore urban", "bengaluru urban"]),
    "chennai": ("Chennai", 13.0827, 80.2707, "Tamil Nadu",
                ["chennai", "madras"]),
    "delhi": ("Delhi", 28.6139, 77.2090, "Delhi",
              ["delhi", "new delhi", "newdelhi", "central delhi",
               "south delhi", "north delhi", "east delhi", "west delhi"]),
    "mumbai": ("Mumbai", 19.0760, 72.8777, "Maharashtra",
               ["mumbai", "bombay", "mumbai city", "mumbai suburban"])
}

ALIAS = {}
for key, info in CITY.items():
    for a in info[4]:
        ALIAS[re.sub(r"[^a-z0-9]+", " ", a.lower()).strip()] = key

def norm(v):
    if pd.isna(v):
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(v).lower())).strip()

def city_key(v):
    s = norm(v)
    if s in ALIAS:
        return ALIAS[s]
    for a, k in sorted(ALIAS.items(), key=lambda x: -len(x[0])):
        if a and a in s:
            return k
    return s

def clean_cols(df):
    df = df.copy()
    df.columns = [
        re.sub(r"[^a-z0-9]+", "_", str(c).lower().strip()).strip("_")
        for c in df.columns
    ]
    return df

def find_col(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None

def dates(s):
    try:
        return pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")
    except TypeError:
        return pd.to_datetime(s, errors="coerce", dayfirst=True)

def aqi_cat(v):
    if pd.isna(v): return "Unknown"
    v = float(v)
    if v <= 50: return "Good"
    if v <= 100: return "Satisfactory"
    if v <= 200: return "Moderate"
    if v <= 300: return "Poor"
    if v <= 400: return "Very Poor"
    return "Severe"

def mape(y, p):
    return np.mean(np.abs((np.asarray(y)-np.asarray(p)) /
                          np.maximum(np.abs(np.asarray(y)), 1e-6))) * 100

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1 = np.radians([lat1, lon1])
    lat2, lon2 = np.radians(np.asarray(lat2)), np.radians(np.asarray(lon2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

# ------------------------------------------------------------
# AQI DATASET: AQI_Updated(2).csv
# ------------------------------------------------------------
def prepare_aqi(raw):
    d = clean_cols(raw)
    city = find_col(d, ["city", "city_name", "location"])
    date = find_col(d, ["date", "datetime", "record_date", "last_update"])
    aqi = find_col(d, ["aqi", "air_quality_index", "aqi_value"])
    if not city or not date or not aqi:
        raise ValueError("Expected City, Date and AQI columns.")

    ren = {city:"city", date:"date", aqi:"aqi"}
    aliases = {
        "pm25":["pm25","pm2_5","pm_2_5","pm25_avg"],
        "pm10":["pm10","pm_10","pm10_avg"],
        "no2":["no2","no2_avg"], "so2":["so2","so2_avg"],
        "co":["co","co_avg"], "o3":["o3","ozone","o3_avg"]
    }
    for target, names in aliases.items():
        c = find_col(d, names)
        if c: ren[c] = target
    d = d.rename(columns=ren)
    d["date"] = dates(d["date"]).dt.normalize()
    d["city_key"] = d["city"].apply(city_key)
    d["city_original"] = d["city"].astype(str)
    d["city"] = d["city_key"].map({k:v[0] for k,v in CITY.items()}).fillna(d["city_original"])
    for c in ["aqi","pm25","pm10","no2","so2","co","o3"]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["date"]).copy()

    agg = {"aqi":"mean"}
    for c in ["pm25","pm10","no2","so2","co","o3"]:
        if c in d: agg[c] = "mean"
    d = d.groupby(["city_key","date"], as_index=False).agg(agg)
    d["city"] = d["city_key"].map({k:v[0] for k,v in CITY.items()}).fillna(d["city_key"])
    d["aqi_target"] = d["aqi"]
    d["aqi_category"] = d["aqi_target"].apply(aqi_cat)
    d["city_latitude"] = d["city_key"].map({k:v[1] for k,v in CITY.items()})
    d["city_longitude"] = d["city_key"].map({k:v[2] for k,v in CITY.items()})
    return d.sort_values(["city_key","date"]).reset_index(drop=True)

# ------------------------------------------------------------
# WEATHER DATASET: india_weather_rainfall_data(4).xlsx
# ------------------------------------------------------------
def prepare_weather(raw):
    w = clean_cols(raw)
    aliases = {
        "date":["date_of_record","date","datetime","timestamp"],
        "station_name":["station_name","station","location"],
        "state":["state","state_name"],
        "district":["district","city","city_name"],
        "latitude":["latitude","lat"], "longitude":["longitude","lon","lng"],
        "temperature":["avg_temp","temperature","temperature_2m_mean","temperature_mean","tavg"],
        "min_temp":["min_temp","temperature_2m_min","temperature_min","tmin"],
        "max_temp":["max_temp","temperature_2m_max","temperature_max","tmax"],
        "humidity":["relative_humidity_2m_mean","relative_humidity_2m","humidity","relative_humidity","humidity_mean"],
        "wind_speed":["wind_speed","wind_speed_10m_mean","wind_speed_10m","wind_speed_mean"],
        "wind_direction":["wind_direction","wind_direction_10m_dominant","wind_direction_10m"],
        "rainfall":["rainfall","precipitation_sum","precipitation","rain"],
        "pressure":["air_pressure","surface_pressure_mean","surface_pressure","pressure","pressure_mean"],
        "elevation":["elevation"]
    }
    ren = {}
    for target, names in aliases.items():
        if target not in w:
            c = find_col(w, names)
            if c: ren[c] = target
    w = w.rename(columns=ren)
    if "date" not in w:
        raise ValueError("Weather file needs date_of_record/date.")
    w["date"] = dates(w["date"]).dt.normalize()
    for c in ["station_name","state","district"]:
        if c not in w: w[c] = "Unknown"
        w[c] = w[c].astype(str).replace({"nan":"Unknown"})
    for c in ["latitude","longitude","temperature","min_temp","max_temp",
              "humidity","wind_speed","wind_direction","rainfall","pressure","elevation"]:
        if c in w: w[c] = pd.to_numeric(w[c], errors="coerce")
    for c in ["latitude","longitude"]:
        if c not in w: w[c] = np.nan
    w["city_key"] = w["district"].apply(city_key)
    return w.dropna(subset=["date"]).reset_index(drop=True)

# ------------------------------------------------------------
# FUSION
# ------------------------------------------------------------
def fuse(aqi, weather, max_km):
    amin, amax = aqi.date.min(), aqi.date.max()
    w = weather[(weather.date >= amin) & (weather.date <= amax)].copy()
    wf = ["temperature","min_temp","max_temp","humidity","wind_speed",
          "wind_direction","rainfall","pressure","elevation"]
    for c in wf:
        if c not in w: w[c] = np.nan

    # Primary: exact date + city
    wc = w[w.city_key.isin(aqi.city_key.unique())].copy()
    agg = wc.groupby(["date","city_key"], as_index=False).agg(
        {**{c:"mean" for c in wf}, "latitude":"mean", "longitude":"mean"}
    )
    out = aqi.merge(agg, on=["date","city_key"], how="left", suffixes=("","_wx"))
    for c in wf:
        out.rename(columns={c:f"weather_{c}"}, inplace=True)

    out["weather_match_method"] = np.where(
        out[[f"weather_{c}" for c in wf]].notna().any(axis=1),
        "Date + City", "Not matched"
    )
    out["weather_distance_km"] = np.nan

    # Fallback: same date + nearest weather coordinate
    miss = out.weather_match_method.eq("Not matched")
    wc2 = w.dropna(subset=["latitude","longitude"]).copy()
    if miss.any() and not wc2.empty:
        for dt, idxs in out.loc[miss].groupby("date").groups.items():
            ww = wc2[wc2.date.eq(dt)]
            if ww.empty: continue
            lat, lon = ww.latitude.to_numpy(), ww.longitude.to_numpy()
            for idx in idxs:
                ck = out.at[idx,"city_key"]
                if ck not in CITY: continue
                dist = haversine(CITY[ck][1], CITY[ck][2], lat, lon)
                pos = int(np.argmin(dist))
                if float(dist[pos]) > max_km: continue
                row = ww.iloc[pos]
                for c in wf: out.at[idx,f"weather_{c}"] = row[c]
                out.at[idx,"weather_distance_km"] = float(dist[pos])
                out.at[idx,"weather_match_method"] = "Date + nearest coordinate"

    out["weather_source"] = np.where(
        out.weather_match_method.eq("Not matched"), "Unavailable",
        "Uploaded historical weather"
    )
    return out

# ------------------------------------------------------------
# FEATURES
# ------------------------------------------------------------
def engineer(df, horizon):
    x = df.copy().sort_values(["city_key","date"]).reset_index(drop=True)
    numeric = ["aqi_target","pm25","pm10","no2","so2","co","o3",
               "weather_temperature","weather_min_temp","weather_max_temp",
               "weather_humidity","weather_wind_speed","weather_wind_direction",
               "weather_rainfall","weather_pressure","weather_elevation"]
    for c in numeric:
        if c in x: x[c] = pd.to_numeric(x[c], errors="coerce")
    # No future target imputation.
    for c in numeric:
        if c != "aqi_target" and c in x:
            x[c] = x.groupby("city_key")[c].transform(lambda s:s.ffill())
            x[c] = x[c].fillna(x[c].median())

    x["year"] = x.date.dt.year
    x["month"] = x.date.dt.month
    x["day"] = x.date.dt.day
    x["dayofweek"] = x.date.dt.dayofweek
    x["dayofyear"] = x.date.dt.dayofyear
    x["is_weekend"] = (x.dayofweek >= 5).astype(int)
    x["month_sin"] = np.sin(2*np.pi*x.month/12)
    x["month_cos"] = np.cos(2*np.pi*x.month/12)
    x["dow_sin"] = np.sin(2*np.pi*x.dayofweek/7)
    x["dow_cos"] = np.cos(2*np.pi*x.dayofweek/7)
    x["season_code"] = x.month.map({
        12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:2,10:3,11:3
    })

    g = x.groupby("city_key", group_keys=False)
    for lag in [1,3,6,12,24]:
        x[f"aqi_lag_{lag}"] = g.aqi_target.shift(lag)
    for win in [3,7]:
        x[f"aqi_roll_mean_{win}"] = g.aqi_target.transform(
            lambda s:s.shift(1).rolling(win,min_periods=max(2,win//2)).mean()
        )
    x["aqi_roll_std_7"] = g.aqi_target.transform(
        lambda s:s.shift(1).rolling(7,min_periods=3).std()
    )
    x["aqi_roll_max_7"] = g.aqi_target.transform(
        lambda s:s.shift(1).rolling(7,min_periods=3).max()
    )

    for p in ["pm25","pm10","no2","so2","co","o3"]:
        if p in x:
            x[f"{p}_lag_1"] = g[p].shift(1)
            x[f"{p}_lag_3"] = g[p].shift(3)
            x[f"{p}_roll_mean_3"] = g[p].transform(
                lambda s:s.shift(1).rolling(3,min_periods=2).mean()
            )

    for c in ["weather_temperature","weather_humidity","weather_wind_speed",
              "weather_rainfall","weather_pressure"]:
        if c in x:
            n = c.replace("weather_","")
            x[f"weather_{n}_lag_1"] = g[c].shift(1)
            x[f"weather_{n}_roll_mean_3"] = g[c].transform(
                lambda s:s.shift(1).rolling(3,min_periods=2).mean()
            )

    x[f"target_aqi_{horizon}d"] = g.aqi_target.shift(-horizon)
    return x

def candidates(df,target):
    exclude = {
        target,"aqi_target","aqi","date","city","city_key",
        "city_original","aqi_category","season"
    }
    return [
        c for c in df.columns
        if c not in exclude
        and pd.api.types.is_numeric_dtype(df[c])
        and df[c].nunique(dropna=True)>1
    ]

# ------------------------------------------------------------
# GWO
# ------------------------------------------------------------
def gwo(X,y,names,wolves,iters,max_features):
    from sklearn.ensemble import RandomForestRegressor
    rng=np.random.default_rng(42)
    nf=X.shape[1]
    max_features=min(max_features,nf)
    wolves=max(3,min(wolves,25))
    split=int(len(X)*.8)
    if split<50 or len(X)-split<20:
        raise ValueError("Too few complete observations for chronological GWO.")
    Xtr,Xv,ytr,yv=X[:split],X[split:],y[:split],y[split:]
    pop=rng.integers(0,2,(wolves,nf))
    for i in range(wolves):
        if pop[i].sum()==0: pop[i,rng.integers(nf)]=1
        if pop[i].sum()>max_features:
            keep=rng.choice(np.where(pop[i]==1)[0],max_features,False)
            pop[i]=0; pop[i,keep]=1
    cache={}
    def fit(mask):
        key=tuple(np.where(mask==1)[0])
        if key in cache:return cache[key]
        idx=np.where(mask==1)[0]
        m=RandomForestRegressor(n_estimators=50,max_depth=8,min_samples_leaf=2,
                                random_state=42,n_jobs=-1)
        m.fit(Xtr[:,idx],ytr)
        p=m.predict(Xv[:,idx])
        score=np.sqrt(mean_squared_error(yv,p))+.01*len(idx)
        cache[key]=score
        return score
    scores=np.array([fit(m) for m in pop]); hist=[]
    for it in range(iters):
        order=np.argsort(scores)
        alpha,beta,delta=[pop[i].copy() for i in order[:3]]
        hist.append({"iteration":it+1,"best_score":float(scores[order[0]]),
                     "selected_features":int(alpha.sum())})
        a=2-2*it/max(1,iters-1)
        for i in range(wolves):
            if i in order[:3]:continue
            nm=np.zeros(nf,dtype=int)
            for j in range(nf):
                zs=[]
                for leader in [alpha,beta,delta]:
                    r1,r2=rng.random(),rng.random()
                    A=2*a*r1-a; C=2*r2
                    D=abs(C*leader[j]-pop[i,j])
                    zs.append(leader[j]-A*D)
                prob=1/(1+np.exp(-np.clip(np.mean(zs),-10,10)))
                nm[j]=int(rng.random()<prob)
            if nm.sum()==0:nm[rng.integers(nf)]=1
            if nm.sum()>max_features:
                keep=rng.choice(np.where(nm==1)[0],max_features,False)
                nm[:]=0;nm[keep]=1
            pop[i]=nm
        scores=np.array([fit(m) for m in pop])
    best=pop[int(np.argmin(scores))]
    sel=[names[i] for i in np.where(best==1)[0]]
    return sel or [names[0]],pd.DataFrame(hist)

# ------------------------------------------------------------
# MODELS
# ------------------------------------------------------------
def train_models(df,features,target):
    d=df[features+[target]].replace([np.inf,-np.inf],np.nan).dropna()
    if len(d)<100:return {},pd.DataFrame()
    split=int(len(d)*.8)
    models={
        "Random Forest":RandomForestRegressor(n_estimators=250,max_depth=18,
            min_samples_leaf=2,max_features="sqrt",random_state=42,n_jobs=-1),
        "Extra Trees":ExtraTreesRegressor(n_estimators=250,max_depth=18,
            min_samples_leaf=2,max_features="sqrt",random_state=42,n_jobs=-1),
        "Gradient Boosting":GradientBoostingRegressor(n_estimators=250,
            learning_rate=.05,max_depth=3,random_state=42)
    }
    if XGB_OK:
        models["XGBoost"]=XGBRegressor(n_estimators=350,max_depth=6,
            learning_rate=.04,subsample=.8,colsample_bytree=.8,
            objective="reg:squarederror",random_state=42,n_jobs=-1)
    if LIGHTGBM_OK:
        models["LightGBM"]=LGBMRegressor(n_estimators=350,learning_rate=.04,
            num_leaves=31,subsample=.8,colsample_bytree=.8,
            random_state=42,verbosity=-1,n_jobs=-1)
    if CATBOOST_OK:
        models["CatBoost"]=CatBoostRegressor(iterations=350,depth=7,
            learning_rate=.05,loss_function="RMSE",verbose=False,random_seed=42)

    Xtr,ytr=d[features].iloc[:split],d[target].iloc[:split]
    Xte,yte=d[features].iloc[split:],d[target].iloc[split:]
    fitted={}; rows=[]
    for name,m in models.items():
        try:
            m.fit(Xtr,ytr); p=m.predict(Xte)
            fitted[name]=m
            rows.append({"Model":name,"MAE":mean_absolute_error(yte,p),
                         "RMSE":np.sqrt(mean_squared_error(yte,p)),
                         "R2":r2_score(yte,p),"MAPE_%":mape(yte,p),
                         "Test Samples":len(yte)})
        except Exception as e:
            rows.append({"Model":name,"MAE":np.nan,"RMSE":np.nan,
                         "R2":np.nan,"MAPE_%":np.nan,"Error":str(e)})
    return fitted,pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)

def train_classifier(df,features,target):
    d=df[features+[target]].replace([np.inf,-np.inf],np.nan).dropna()
    if len(d)<100:return None,pd.DataFrame()
    y=d[target].apply(aqi_cat); split=int(len(d)*.8)
    if y.iloc[:split].nunique()<2:return None,pd.DataFrame()
    m=RandomForestClassifier(n_estimators=250,max_depth=18,min_samples_leaf=2,
                             class_weight="balanced",random_state=42,n_jobs=-1)
    m.fit(d[features].iloc[:split],y.iloc[:split])
    p=m.predict(d[features].iloc[split:])
    return m,pd.DataFrame([{
        "Accuracy":accuracy_score(y.iloc[split:],p),
        "Precision":precision_score(y.iloc[split:],p,average="weighted",zero_division=0),
        "Recall":recall_score(y.iloc[split:],p,average="weighted",zero_division=0),
        "F1":f1_score(y.iloc[split:],p,average="weighted",zero_division=0),
        "Test Samples":len(p)
    }])

# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    horizon=st.selectbox("Forecast horizon (days)",[1,3,6,12,24])
    max_km=st.slider("Max weather coordinate distance (km)",10,500,300,10)
    wolves=st.slider("GWO wolves",5,25,10,5)
    iters=st.slider("GWO iterations",5,40,15,5)
    max_selected=st.slider("Maximum selected features",5,50,20,5)

tabs=st.tabs([
    "📥 Data","🔗 Weather Fusion","🧹 Cleaning","⚙️ Features",
    "🐺 GWO","🤖 ML","🏷️ Category","🔮 Forecast",
    "🔎 SHAP + LIME","⚠️ Early Warning","📁 Export"
])

# ------------------------------------------------------------
# DATA
# ------------------------------------------------------------
with tabs[0]:
    st.header("📥 Upload Actual Datasets")
    st.write("AQI: `AQI_Updated(2).csv` — 2021–2024 daily city-level AQI.")
    st.write("Weather: `india_weather_rainfall_data(4).xlsx` — historical station/weather data.")

    c1,c2=st.columns(2)
    with c1:
        f=st.file_uploader("AQI_Updated(2).csv",type=["csv"])
    with c2:
        wf=st.file_uploader("india_weather_rainfall_data(4).xlsx",type=["xlsx","xls","csv"])

    if f:
        try:
            st.session_state.aqi=prepare_aqi(pd.read_csv(f,low_memory=False))
            st.success(f"AQI loaded: {len(st.session_state.aqi):,} rows")
        except Exception as e:st.error(f"AQI error: {e}")

    if wf:
        try:
            raw=pd.read_excel(wf) if wf.name.lower().endswith((".xlsx",".xls")) else pd.read_csv(wf,low_memory=False)
            st.session_state.weather=prepare_weather(raw)
            st.success(f"Weather loaded: {len(st.session_state.weather):,} rows")
        except Exception as e:st.error(f"Weather error: {e}")

    if st.session_state.aqi is not None:
        d=st.session_state.aqi
        a,b,c,d4=st.columns(4)
        a.metric("AQI rows",f"{len(d):,}")
        b.metric("Cities",d.city.nunique())
        c.metric("Dates",f"{d.date.nunique():,}")
        d4.metric("Missing AQI",f"{d.aqi_target.isna().sum():,}")
        st.write(f"**Date range:** {d.date.min():%Y-%m-%d} → {d.date.max():%Y-%m-%d}")
        st.dataframe(d.head(50),use_container_width=True)
        st.bar_chart(d.date.dt.year.value_counts().sort_index())

    if st.session_state.weather is not None:
        w=st.session_state.weather
        st.write(f"**Weather range:** {w.date.min():%Y-%m-%d} → {w.date.max():%Y-%m-%d}")
        st.metric("Weather rows",f"{len(w):,}")

# ------------------------------------------------------------
# FUSION
# ------------------------------------------------------------
with tabs[1]:
    st.header("🔗 Date + City Weather Fusion")
    if st.session_state.aqi is None or st.session_state.weather is None:
        st.info("Upload both datasets first.")
    else:
        a=st.session_state.aqi; w=st.session_state.weather
        start=max(a.date.min(),w.date.min()); end=min(a.date.max(),w.date.max())
        st.info(f"Common period: {start:%Y-%m-%d} → {end:%Y-%m-%d}")
        if st.button("🔗 Create Final Integrated Dataset",type="primary",use_container_width=True):
            with st.spinner("Matching AQI with historical weather..."):
                try:
                    st.session_state.integrated=fuse(a,w,max_km)
                    st.success("Fusion completed.")
                except Exception as e:st.error(f"Fusion error: {e}")
        if st.session_state.integrated is not None:
            d=st.session_state.integrated
            st.dataframe(d.weather_match_method.value_counts().rename_axis("Method").reset_index(name="Rows"),
                         use_container_width=True)
            st.dataframe(d.head(100),use_container_width=True)

# ------------------------------------------------------------
# CLEANING
# ------------------------------------------------------------
with tabs[2]:
    st.header("🧹 Data Quality")
    if st.session_state.integrated is None:st.info("Run Weather Fusion first.")
    else:
        d=st.session_state.integrated
        m=d.isna().sum().sort_values(ascending=False)
        st.dataframe(pd.DataFrame({"Missing":m,"Missing_%":(m/len(d)*100).round(2)}),
                     use_container_width=True)
        st.info("AQI target is never forward-filled or reconstructed from future values. Predictor gaps are filled within city using past values and a median fallback.")

# ------------------------------------------------------------
# FEATURES
# ------------------------------------------------------------
with tabs[3]:
    st.header("⚙️ Feature Engineering")
    if st.session_state.integrated is None:st.info("Run Weather Fusion first.")
    else:
        if st.button("⚙️ Create Lag + Rolling + Temporal Features",type="primary",use_container_width=True):
            with st.spinner("Creating features..."):
                try:
                    st.session_state.features=engineer(st.session_state.integrated,horizon)
                    st.success(f"Created {st.session_state.features.shape[1]} columns.")
                except Exception as e:st.error(f"Feature error: {e}")
        if st.session_state.features is not None:
            st.dataframe(st.session_state.features.head(50),use_container_width=True)

# ------------------------------------------------------------
# GWO
# ------------------------------------------------------------
with tabs[4]:
    st.header("🐺 Grey Wolf Optimization")
    if st.session_state.features is None:st.info("Create features first.")
    else:
        d=st.session_state.features; target=f"target_aqi_{horizon}d"
        cand=candidates(d,target)
        u=d[cand+[target]].replace([np.inf,-np.inf],np.nan).dropna()
        st.write(f"Complete observations: **{len(u):,}** | Candidate features: **{len(cand)}**")
        if st.button("🐺 Run GWO",type="primary",use_container_width=True):
            with st.spinner("Running chronological GWO..."):
                try:
                    sel,h=gwo(u[cand].to_numpy(float),u[target].to_numpy(float),
                              cand,wolves,iters,max_selected)
                    st.session_state.selected=sel
                    st.session_state.gwo_history=h
                    st.success(f"GWO selected {len(sel)} features.")
                except Exception as e:st.error(f"GWO error: {e}")
        if st.session_state.selected:
            st.dataframe(pd.DataFrame({"Feature":st.session_state.selected}),use_container_width=True)
            if st.session_state.gwo_history is not None:
                st.line_chart(st.session_state.gwo_history.set_index("iteration")["best_score"])

# ------------------------------------------------------------
# ML
# ------------------------------------------------------------
with tabs[5]:
    st.header("🤖 Model Training")
    if st.session_state.features is None or not st.session_state.selected:
        st.info("Complete Features + GWO first.")
    else:
        if st.button("🚀 Train Models",type="primary",use_container_width=True):
            with st.spinner("Training models..."):
                try:
                    models,res=train_models(st.session_state.features,st.session_state.selected,
                                            f"target_aqi_{horizon}d")
                    st.session_state.models=models;st.session_state.results=res
                    st.success("Training completed.")
                except Exception as e:st.error(f"ML error: {e}")
        if st.session_state.results is not None and not st.session_state.results.empty:
            st.dataframe(st.session_state.results,use_container_width=True)
            st.bar_chart(st.session_state.results.set_index("Model")["RMSE"])

# ------------------------------------------------------------
# CATEGORY
# ------------------------------------------------------------
with tabs[6]:
    st.header("🏷️ AQI Category Classification")
    if st.session_state.features is None or not st.session_state.selected:
        st.info("Complete Features + GWO first.")
    else:
        if st.button("🏷️ Train Category Classifier",type="primary",use_container_width=True):
            try:
                m,r=train_classifier(st.session_state.features,st.session_state.selected,
                                     f"target_aqi_{horizon}d")
                st.session_state.class_model=m;st.session_state.class_results=r
            except Exception as e:st.error(f"Classification error: {e}")
        if st.session_state.class_results is not None and not st.session_state.class_results.empty:
            st.dataframe(st.session_state.class_results,use_container_width=True)

# ------------------------------------------------------------
# FORECAST
# ------------------------------------------------------------
with tabs[7]:
    st.header("🔮 Future AQI Forecast")
    if st.session_state.results is None or st.session_state.results.empty:
        st.info("Train models first.")
    else:
        best=st.session_state.results.iloc[0]["Model"]
        model=st.session_state.models[best]
        d=st.session_state.features.copy()
        latest=d.sort_values("date").groupby("city_key",as_index=False).tail(1).copy()
        latest=latest.dropna(subset=st.session_state.selected)
        if latest.empty:st.warning("No complete latest city observations.")
        else:
            latest["forecast_aqi"]=model.predict(latest[st.session_state.selected]).clip(0)
            latest["forecast_category"]=latest.forecast_aqi.apply(aqi_cat)
            latest["forecast_horizon_days"]=horizon
            latest["forecast_model"]=best
            st.session_state.forecast=latest
            st.success(f"Best model: {best}")
            st.dataframe(latest[["date","city","aqi_target","forecast_aqi",
                                  "forecast_category","forecast_horizon_days","forecast_model"]],
                         use_container_width=True)
            st.download_button("⬇️ Download Forecast",latest.to_csv(index=False).encode(),
                               "future_aqi_forecast.csv","text/csv")

# ------------------------------------------------------------
# SHAP / LIME
# ------------------------------------------------------------
with tabs[8]:
    st.header("🔎 SHAP + LIME")
    if not st.session_state.models or not st.session_state.selected:
        st.info("Train models first.")
    else:
        best=st.session_state.results.iloc[0]["Model"]
        model=st.session_state.models[best]
        X=st.session_state.features[st.session_state.selected].replace([np.inf,-np.inf],np.nan).dropna().tail(300)
        c1,c2=st.columns(2)
        with c1:
            st.subheader("SHAP")
            if not SHAP_OK:st.warning("Install: pip install shap")
            elif st.button("Generate SHAP"):
                try:
                    ex=shap.TreeExplainer(model)
                    sv=ex.shap_values(X)
                    if isinstance(sv,list):sv=sv[0]
                    imp=pd.DataFrame({"Feature":st.session_state.selected,
                                      "Mean_|SHAP|":np.abs(sv).mean(axis=0)}).sort_values("Mean_|SHAP|",ascending=False)
                    st.dataframe(imp,use_container_width=True)
                    st.bar_chart(imp.head(15).set_index("Feature"))
                except Exception as e:st.error(f"SHAP error: {e}")
        with c2:
            st.subheader("LIME")
            if not LIME_OK:st.warning("Install: pip install lime")
            elif st.button("Generate LIME"):
                try:
                    train_x=st.session_state.features[st.session_state.selected].replace([np.inf,-np.inf],np.nan).dropna().to_numpy()
                    ex=LimeTabularExplainer(train_x,feature_names=st.session_state.selected,mode="regression",random_state=42)
                    z=ex.explain_instance(X.iloc[-1].to_numpy(),model.predict,num_features=min(15,len(st.session_state.selected)))
                    st.dataframe(pd.DataFrame(z.as_list(),columns=["Feature","Contribution"]),use_container_width=True)
                except Exception as e:st.error(f"LIME error: {e}")

# ------------------------------------------------------------
# WARNING
# ------------------------------------------------------------
with tabs[9]:
    st.header("⚠️ Early Warning")
    if st.session_state.forecast is None:st.info("Generate forecast first.")
    else:
        f=st.session_state.forecast
        high=f[f.forecast_aqi>200].sort_values("forecast_aqi",ascending=False)
        a,b,c=st.columns(3)
        a.metric("Cities",len(f));b.metric("AQI > 200",len(high));c.metric("AQI > 300",int((f.forecast_aqi>300).sum()))
        if high.empty:st.success("No forecast exceeds AQI 200.")
        else:st.warning("Research warning threshold exceeded.");st.dataframe(
            high[["city","date","forecast_aqi","forecast_category"]],use_container_width=True)
        st.caption("Research decision-support only; not an official CPCB alert.")

# ------------------------------------------------------------
# EXPORT
# ------------------------------------------------------------
with tabs[10]:
    st.header("📁 Export")
    outputs={
        "AQI_Restructured.csv":st.session_state.aqi,
        "Weather_Prepared.csv":st.session_state.weather,
        "AQI_Weather_Integrated.csv":st.session_state.integrated,
        "AQI_Feature_Engineered.csv":st.session_state.features,
        "GWO_Selected_Features.csv":pd.DataFrame({"Feature":st.session_state.selected}) if st.session_state.selected else None,
        "GWO_Convergence.csv":st.session_state.gwo_history,
        "ML_Model_Results.csv":st.session_state.results,
        "Future_AQI_Forecast.csv":st.session_state.forecast,
        "AQI_Category_Results.csv":st.session_state.class_results
    }
    for name,obj in outputs.items():
        if obj is not None:
            st.download_button(f"⬇️ {name}",obj.to_csv(index=False).encode(),
                               name,"text/csv",key=name)

st.markdown("---")
st.caption(
    "Designed for the supplied 2021–2024 AQI city dataset and India historical weather dataset. "
    "Weather matching uses Date + City first and nearest coordinates only as fallback."
)
