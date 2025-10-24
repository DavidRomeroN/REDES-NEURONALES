# app_saratoga.py — UI Streamlit para predicción en Saratoga (robusta)
import os, json
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import joblib

st.set_page_config(page_title="Predicción Saratoga", page_icon="🏠", layout="centered")
st.title("🏠 Predicción de precios de casas (Saratoga)")

# ---------- Config ----------
ART_DIR = "artifacts/universal"  # cambia a "artifacts/saratoga" si entrenas específico
CSV_DEFAULT = "SaratogaHouses.csv"

UNIVERSAL_NUM = [
    "lot_size","age","living_area","bedrooms","bathrooms","rooms",
    "land_value","median_income","total_rooms","total_bedrooms",
    "households","population","longitude","latitude",
    "rooms_per_household","bedrooms_per_room",
]
UNIVERSAL_CAT = [
    "heating","fuel","sewer","ocean_proximity","central_air",
    "street","waterfront","new_construction","zoning",
]
UNIVERSAL_TARGET = "price"

def adapter_saratoga_df(df: pd.DataFrame) -> pd.DataFrame:
    """Mapea SaratogaHouses.csv → esquema universal (igual que en predict_saratoga.py)."""
    out = pd.DataFrame()
    if "price" in df.columns:
        out[UNIVERSAL_TARGET] = pd.to_numeric(df["price"], errors="coerce")
    out["lot_size"] = df.get("lotSize")
    out["age"] = df.get("age")
    out["living_area"] = df.get("livingArea")
    out["bedrooms"] = df.get("bedrooms")
    out["bathrooms"] = df.get("bathrooms")
    out["rooms"] = df.get("rooms")
    out["land_value"] = df.get("landValue")
    # columnas no presentes en Saratoga:
    out["median_income"] = np.nan
    out["total_rooms"] = np.nan
    out["total_bedrooms"] = np.nan
    out["households"] = np.nan
    out["population"] = np.nan
    out["longitude"] = np.nan
    out["latitude"] = np.nan
    out["rooms_per_household"] = np.nan
    out["bedrooms_per_room"] = np.nan
    # categóricas
    out["heating"] = df.get("heating", "UNK")
    out["fuel"] = df.get("fuel", "UNK")
    out["sewer"] = df.get("sewer", "UNK")
    out["ocean_proximity"] = "UNK"
    out["central_air"] = df.get("centralAir", "UNK")
    out["street"] = "UNK"
    out["waterfront"] = df.get("waterfront", "UNK")
    out["new_construction"] = df.get("newConstruction", "UNK")
    out["zoning"] = "UNK"

    # asegurar todas las columnas
    for c in UNIVERSAL_NUM:
        if c not in out.columns: out[c] = np.nan
    for c in UNIVERSAL_CAT:
        if c not in out.columns: out[c] = "UNK"

    cols = ([UNIVERSAL_TARGET] if UNIVERSAL_TARGET in out.columns else []) + UNIVERSAL_NUM + UNIVERSAL_CAT
    return out[cols]

@st.cache_resource(show_spinner=False)
def load_artifacts(art_dir: str):
    model_path = os.path.join(art_dir, "model.keras")
    preproc_path = os.path.join(art_dir, "preprocessor.joblib")
    meta_path = os.path.join(art_dir, "meta.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No encontré el modelo: {model_path}")
    if not os.path.exists(preproc_path):
        raise FileNotFoundError(f"No encontré el preprocesador: {preproc_path}")

    # Carga robusta: compile=False evita errores de optimizer/state
    model = tf.keras.models.load_model(model_path, compile=False)
    preproc = joblib.load(preproc_path)
    log_target = False
    if os.path.exists(meta_path):
        try:
            meta = json.load(open(meta_path, "r", encoding="utf-8"))
            log_target = bool(meta.get("log_target", False))
        except Exception:
            pass
    return model, preproc, log_target

# ---------- Panel lateral ----------
st.sidebar.header("Configuración")
art_dir = st.sidebar.text_input("Carpeta de artifacts", ART_DIR)
csv_path = st.sidebar.text_input("CSV (Saratoga)", CSV_DEFAULT)

try:
    model, preproc, log_target = load_artifacts(art_dir)
    st.caption(f"✅ Artifacts cargados desde: {art_dir} • log_target={'sí' if log_target else 'no'}")
except Exception as e:
    st.error(f"No se pudieron cargar artifacts de '{art_dir}'.\n{e}")
    st.stop()

# ---------- Dos modos: 1) Predicción individual  2) Predicción masiva CSV ----------
st.subheader("🔹 Predicción individual")
col1, col2 = st.columns(2)
with col1:
    lotSize = st.number_input("lotSize (acres)", min_value=0.0, value=0.25, step=0.01)
    age = st.number_input("age (años)", min_value=0, value=25, step=1)
    livingArea = st.number_input("livingArea (ft²)", min_value=100, value=1800, step=10)
    bedrooms = st.number_input("bedrooms", min_value=1, value=3, step=1)
    bathrooms = st.number_input("bathrooms", min_value=1.0, value=2.0, step=0.5)
with col2:
    rooms = st.number_input("rooms (totales)", min_value=1, value=7, step=1)
    landValue = st.number_input("landValue ($)", min_value=0, value=20000, step=1000)
    heating = st.selectbox("heating", ["hot air", "hot water/steam", "electric", "other"])
    fuel = st.selectbox("fuel", ["gas", "oil", "electric", "other"])
    sewer = st.selectbox("sewer", ["septic", "public/commercial", "none", "other"])
col3, col4, col5 = st.columns(3)
with col3:
    waterfront = st.selectbox("waterfront", ["No", "Yes"])
with col4:
    newConstruction = st.selectbox("newConstruction", ["No", "Yes"])
with col5:
    centralAir = st.selectbox("centralAir", ["No", "Yes"])

if st.button("🔮 Predecir (individual)"):
    X_input = pd.DataFrame([{
        "lotSize": lotSize, "age": age, "livingArea": livingArea,
        "bedrooms": bedrooms, "bathrooms": bathrooms, "rooms": rooms,
        "landValue": landValue, "heating": heating, "fuel": fuel,
        "sewer": sewer, "waterfront": waterfront,
        "newConstruction": newConstruction, "centralAir": centralAir,
    }])

    X_u = adapter_saratoga_df(X_input)
    X_proc = preproc.transform(X_u)  # columnas ya mapeadas al esquema universal
    pred = model.predict(X_proc).ravel()[0]
    if log_target:
        pred = np.expm1(pred)
    st.success(f"Precio estimado: **${pred:,.0f}**")

st.subheader("🔹 Predicción masiva con CSV")
c1, c2 = st.columns([2,1])
with c1:
    st.caption(f"Archivo actual: `{csv_path}`")
uploaded = st.file_uploader("O sube un CSV con columnas de Saratoga", type=["csv"])

if st.button("📦 Predecir CSV"):
    try:
        if uploaded is not None:
            df_raw = pd.read_csv(uploaded)
        else:
            if not os.path.exists(csv_path):
                st.error(f"No encuentro el CSV: {csv_path}")
                st.stop()
            df_raw = pd.read_csv(csv_path)

        df_u = adapter_saratoga_df(df_raw)
        has_target = (UNIVERSAL_TARGET in df_u.columns)
        X_u = df_u.drop(columns=[UNIVERSAL_TARGET]) if has_target else df_u.copy()
        X_proc = preproc.transform(X_u)
        preds = model.predict(X_proc).ravel()
        if log_target:
            preds = np.expm1(preds)

        df_out = df_raw.copy()
        df_out["pred_price"] = preds
        st.dataframe(df_out.head(20))
        st.download_button("💾 Descargar predicciones", data=df_out.to_csv(index=False).encode("utf-8-sig"),
                           file_name="predicciones_saratoga.csv", mime="text/csv")

        # Métricas si hay y real
        if has_target:
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
            y_true = pd.to_numeric(df_u[UNIVERSAL_TARGET], errors="coerce").values
            msk = np.isfinite(y_true) & np.isfinite(preds)
            y_true_f = y_true[msk]; y_pred_f = preds[msk]
            mae = mean_absolute_error(y_true_f, y_pred_f)
            mse = mean_squared_error(y_true_f, y_pred_f)
            r2  = r2_score(y_true_f, y_pred_f)
            st.info(f"**MAE:** {mae:,.2f}  |  **MSE:** {mse:,.2f}  |  **R²:** {r2:.4f}")

    except Exception as e:
        st.error(f"Ocurrió un error al predecir: {e}")
