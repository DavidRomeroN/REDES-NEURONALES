# predict_saratoga.py  — predicción para Saratoga usando artifacts "universal"
import argparse, os, json
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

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
UNIVERSAL_TARGET = "price"  # si existe en el CSV

def adapter_saratoga_df(df: pd.DataFrame) -> pd.DataFrame:
    """Mapea SaratogaHouses.csv al esquema universal (SIN concatenar con otros)."""
    out = pd.DataFrame()
    # target si existe
    if "price" in df.columns:
        out[UNIVERSAL_TARGET] = df["price"].astype(float)
    # mapeos 1-1
    out["lot_size"] = df.get("lotSize")
    out["age"] = df.get("age")
    out["living_area"] = df.get("livingArea")
    out["bedrooms"] = df.get("bedrooms")
    out["bathrooms"] = df.get("bathrooms")
    out["rooms"] = df.get("rooms")
    out["land_value"] = df.get("landValue")
    # columnas que no existen en Saratoga → NaN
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

    # asegura todas las columnas
    for c in UNIVERSAL_NUM:
        if c not in out.columns: out[c] = np.nan
    for c in UNIVERSAL_CAT:
        if c not in out.columns: out[c] = "UNK"

    # orden consistente (incluye price si existe)
    cols = ([UNIVERSAL_TARGET] if UNIVERSAL_TARGET in out.columns else []) + UNIVERSAL_NUM + UNIVERSAL_CAT
    return out[cols]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="SaratogaHouses.csv")
    ap.add_argument("--artifacts_dir", default="artifacts/universal")
    ap.add_argument("--out_csv", default="predicciones_saratoga.csv")
    args = ap.parse_args()

    model_path = os.path.join(args.artifacts_dir, "model.keras")
    preproc_path = os.path.join(args.artifacts_dir, "preprocessor.joblib")
    meta_path = os.path.join(args.artifacts_dir, "meta.json")

    if not (os.path.exists(model_path) and os.path.exists(preproc_path)):
        raise FileNotFoundError(f"No encuentro artifacts en {args.artifacts_dir}. Revisa rutas.")

    model = tf.keras.models.load_model(model_path)
    preproc = joblib.load(preproc_path)
    log_target = False
    if os.path.exists(meta_path):
        try:
            meta = json.load(open(meta_path, "r", encoding="utf-8"))
            log_target = bool(meta.get("log_target", False))
        except Exception:
            pass

    raw = pd.read_csv(args.csv)
    df_u = adapter_saratoga_df(raw)              # ← MAPEO AL ESQUEMA UNIVERSAL
    has_target = UNIVERSAL_TARGET in df_u.columns

    X_u = df_u.drop(columns=[UNIVERSAL_TARGET]) if has_target else df_u.copy()
    X_proc = preproc.transform(X_u)              # ← ahora sí, columnas correctas

    preds = model.predict(X_proc).ravel()
    if log_target:
        preds = np.expm1(preds)

    out = raw.copy()
    out["pred_price"] = preds
    out.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    print(f"✅ Predicciones guardadas en: {args.out_csv}")

    if has_target:
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        y_true = df_u[UNIVERSAL_TARGET].values.astype(float)
        mae = mean_absolute_error(y_true, preds)
        mse = mean_squared_error(y_true, preds)
        r2  = r2_score(y_true, preds)
        print(f"[Saratoga] MAE: {mae:,.2f} | MSE: {mse:,.2f} | R²: {r2:.4f}")

if __name__ == "__main__":
    main()
