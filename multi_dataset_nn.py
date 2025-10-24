# multi_dataset_nn.py v2.5 — modelo único para múltiples datasets de casas (adapters)
# - Split por índices + métricas en dólares (expm1 correcto)
# - Gradient clipping (clipnorm=1.0)
# - Clipping de predicciones parametrizable (--no_clip, --clip_pct_lo/hi)
# - Limpieza target NaN/inf
# - Adapters Saratoga / California → esquema universal

import argparse, os, json
import numpy as np
import pandas as pd
import joblib
from typing import List

# Sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# TF/Keras
import tensorflow as tf
from tensorflow.keras import Sequential, regularizers
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# =========================
# 1) ESQUEMA UNIVERSAL + ADAPTERS
# =========================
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

def _add_missing_cols(df: pd.DataFrame, num_cols, cat_cols) -> pd.DataFrame:
    for c in num_cols:
        if c not in df.columns:
            df[c] = np.nan
    for c in cat_cols:
        if c not in df.columns:
            df[c] = "UNK"
    return df

def adapter_saratoga(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame()
    out[UNIVERSAL_TARGET] = df["price"]
    out["lot_size"] = df.get("lotSize")
    out["age"] = df.get("age")
    out["living_area"] = df.get("livingArea")
    out["bedrooms"] = df.get("bedrooms")
    out["bathrooms"] = df.get("bathrooms")
    out["rooms"] = df.get("rooms")
    out["land_value"] = df.get("landValue")
    # columnas ausentes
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
    out["heating"] = df.get("heating","UNK")
    out["fuel"] = df.get("fuel","UNK")
    out["sewer"] = df.get("sewer","UNK")
    out["ocean_proximity"] = "UNK"
    out["central_air"] = df.get("centralAir","UNK")
    out["street"] = "UNK"
    out["waterfront"] = df.get("waterfront","UNK")
    out["new_construction"] = df.get("newConstruction","UNK")
    out["zoning"] = "UNK"
    out = _add_missing_cols(out, UNIVERSAL_NUM, UNIVERSAL_CAT)
    out["_source"] = "saratoga"
    return out

def adapter_california(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    def pick(*names):
        for n in names:
            if n in cols: return df[cols[n]]
        return None

    out = pd.DataFrame()
    out[UNIVERSAL_TARGET] = pick("median_house_value","medianhousevalue")
    out["lot_size"] = np.nan
    out["age"] = pick("housing_median_age","houseage")
    out["living_area"] = np.nan
    out["bedrooms"] = pick("total_bedrooms")
    out["bathrooms"] = np.nan
    out["rooms"] = np.nan
    out["land_value"] = np.nan
    out["median_income"] = pick("median_income")
    out["total_rooms"] = pick("total_rooms")
    out["total_bedrooms"] = pick("total_bedrooms")
    out["households"] = pick("households")
    out["population"] = pick("population")
    out["longitude"] = pick("longitude")
    out["latitude"] = pick("latitude")
    # derivados
    tr = out["total_rooms"].astype(float)
    tb = out["total_bedrooms"].astype(float)
    hh = out["households"].astype(float)
    out["rooms_per_household"] = tr / np.where(hh==0, np.nan, hh)
    out["bedrooms_per_room"] = tb / np.where(tr==0, np.nan, tr)
    # categóricas
    op = pick("ocean_proximity")
    out["heating"] = "UNK"
    out["fuel"] = "UNK"
    out["sewer"] = "UNK"
    out["ocean_proximity"] = op if op is not None else "UNK"
    out["central_air"] = "UNK"
    out["street"] = "UNK"
    out["waterfront"] = "UNK"
    out["new_construction"] = "UNK"
    out["zoning"] = "UNK"
    out = _add_missing_cols(out, UNIVERSAL_NUM, UNIVERSAL_CAT)
    out["_source"] = "california"
    return out

ADAPTERS = {
    "saratoga": adapter_saratoga,
    "california": adapter_california,
}

def load_and_standardize(pairs: List[str]) -> pd.DataFrame:
    frames = []
    for pair in pairs:
        if ":" not in pair:
            raise ValueError(f"Formato inválido '{pair}'. Usa tipo:path.csv")
        kind, path = pair.split(":", 1)
        kind = kind.strip().lower()
        if kind not in ADAPTERS:
            raise ValueError(f"Tipo '{kind}' no soportado. Soportados: {list(ADAPTERS.keys())}")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        frames.append(ADAPTERS[kind](path))
    data = pd.concat(frames, ignore_index=True)
    cols = [UNIVERSAL_TARGET] + UNIVERSAL_NUM + UNIVERSAL_CAT + ["_source"]
    return data[cols]

# =========================
# 2) PREPROCESAMIENTO + MODELO
# =========================
def set_seeds(seed=42):
    np.random.seed(seed)
    tf.random.set_seed(seed)

def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    X = df.drop(columns=[UNIVERSAL_TARGET, "_source"])
    num_cols = [c for c in UNIVERSAL_NUM if c in X.columns]
    cat_cols = [c for c in UNIVERSAL_CAT if c in X.columns]
    num_tr = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_tr = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", num_tr, num_cols), ("cat", cat_tr, cat_cols)], remainder="drop")
    return pre

def build_model(input_dim: int, width: int = 128) -> tf.keras.Model:
    l2 = regularizers.l2(1e-4)
    opt = tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)  # gradient clipping
    m = Sequential([
        Dense(width, activation="relu", kernel_regularizer=l2, input_shape=(input_dim,)),
        BatchNormalization(), Dropout(0.20),
        Dense(width//2, activation="relu", kernel_regularizer=l2),
        BatchNormalization(), Dropout(0.15),
        Dense(width//4, activation="relu", kernel_regularizer=l2),
        Dropout(0.10),
        Dense(1, activation="linear")
    ])
    m.compile(optimizer=opt, loss=tf.keras.losses.Huber(delta=1.0),
              metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")])
    return m

def evaluate_regression(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2  = r2_score(y_true, y_pred)
    print(f"[REG] MSE: {mse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f}")

# =========================
# 3) TRAIN / EVAL
# =========================
def main(args):
    set_seeds(args.seed)

    data = load_and_standardize(args.data)
    print(f"Datasets combinados: {data['_source'].value_counts().to_dict()}")

    # --- limpieza del target (NaN/inf)
    y_series = pd.to_numeric(data[UNIVERSAL_TARGET], errors="coerce")
    mask_valid = np.isfinite(y_series.values)
    n_drop = (~mask_valid).sum()
    if n_drop > 0:
        print(f"🧹 Drop de {n_drop} filas con target NaN/inf")
    data = data.loc[mask_valid].reset_index(drop=True)

    y_orig = data[UNIVERSAL_TARGET].astype(float).values  # dólares
    Xdf = data.drop(columns=[UNIVERSAL_TARGET, "_source"])

    # Preprocesador
    if args.from_preproc and os.path.exists(args.from_preproc):
        print(f"Usando preprocesador existente: {args.from_preproc}")
        pre = joblib.load(args.from_preproc)
        X = pre.transform(Xdf)
    else:
        print("Creando y ajustando preprocesador…")
        pre = build_preprocessor(data)
        X = pre.fit_transform(Xdf)

    # Objetivo para entrenamiento (log opcional)
    y_log = np.log1p(y_orig) if args.log_target else y_orig

    # Split por índices (alineación exacta)
    idx = np.arange(len(y_orig))
    idx_tr, idx_te = train_test_split(idx, test_size=args.test_size, random_state=args.seed)
    X_train, X_test = X[idx_tr], X[idx_te]
    y_train = y_log[idx_tr]      # escala de entrenamiento
    y_test_orig = y_orig[idx_te] # dólares para métricas

    # Límites robustos (percentiles) para clipping
    if not args.no_clip:
        lo = float(np.percentile(y_train, args.clip_pct_lo))
        hi = float(np.percentile(y_train, args.clip_pct_hi))
    else:
        lo, hi = None, None

    # Modelo (nuevo o fine-tune)
    if args.from_model and os.path.exists(args.from_model):
        print(f"Haciendo fine-tune desde: {args.from_model}")
        model = tf.keras.models.load_model(args.from_model)
        if model.input_shape[-1] != X_train.shape[1]:
            raise ValueError(
                f"Dimensión del modelo ({model.input_shape[-1]}) ≠ features actuales ({X_train.shape[1]}). "
                f"Usa el preprocesador correcto (--from_preproc) o entrena desde cero."
            )
        # recompile con LR menor y clipping
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4, clipnorm=1.0),
                      loss=tf.keras.losses.Huber(delta=1.0),
                      metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")])
    else:
        model = build_model(X_train.shape[1], width=args.width)

    callbacks = [
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1, min_lr=1e-5),
        EarlyStopping(patience=20, restore_best_weights=True, monitor="val_loss", verbose=1),
        ModelCheckpoint(filepath=args.out_model, save_best_only=True, monitor="val_loss", verbose=1),
    ]

    history = model.fit(
        X_train, y_train,
        epochs=args.epochs,
        batch_size=args.batch,
        validation_split=args.val_size,
        callbacks=callbacks,
        verbose=1
    )

    # ===== Evaluación en dólares =====
    y_pred_raw = model.predict(X_test).ravel()

    if args.log_target:
        y_pred_log = y_pred_raw
        if not args.no_clip:
            y_pred_log = np.clip(y_pred_log, lo, hi)   # clip en log-space
        y_pred = np.expm1(y_pred_log)
    else:
        y_pred = y_pred_raw
        if not args.no_clip:
            y_pred = np.clip(y_pred, lo, hi)           # clip en dólares

    y_true = y_test_orig

    # Filtros de valores finitos
    msk = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true_f = y_true[msk]; y_pred_f = y_pred[msk]

    print(f"Rangos -> y_true[min,max]: [{np.min(y_true_f):.1f}, {np.max(y_true_f):.1f}] | "
          f"y_pred[min,max]: [{np.min(y_pred_f):.1f}, {np.max(y_pred_f):.1f}]")

    if len(y_true_f) == 0:
        print("⚠️ No hay valores finitos para evaluar. Revisa la data / flags.")
    else:
        evaluate_regression(y_true_f, y_pred_f)

    # Guardar artifacts
    os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
    if not (args.from_preproc and os.path.exists(args.from_preproc)):
        joblib.dump(pre, args.out_preproc); print(f"✅ Preprocesador guardado en: {args.out_preproc}")
    print(f"✅ Modelo guardado en: {args.out_model}")

    # Ejemplo
    sample_pred = model.predict(X_test[:1]).ravel()
    if args.log_target:
        sample_pred = np.expm1(sample_pred if args.no_clip else np.clip(sample_pred, lo, hi))
    else:
        sample_pred = sample_pred if args.no_clip else np.clip(sample_pred, lo, hi)
    print("Ejemplo de predicción:", sample_pred.reshape(1, -1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Modelo único de precios de casas con adapters y evaluación robusta.")
    ap.add_argument("--data", nargs="+", required=True,
                    help='Pares tipo:path.csv (ej: "saratoga:SaratogaHouses.csv" "california:housing.csv")')
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--val_size", type=float, default=0.2)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_target", action="store_true")
    ap.add_argument("--out_model", default="artifacts/model.keras")
    ap.add_argument("--out_preproc", default="artifacts/preprocessor.joblib")
    ap.add_argument("--from_model", default=None)
    ap.add_argument("--from_preproc", default=None)
    # NUEVO: control de clipping
    ap.add_argument("--no_clip", action="store_true", help="Desactiva el clipping de predicciones en evaluación")
    ap.add_argument("--clip_pct_lo", type=float, default=0.5, help="Percentil inferior para clip (default 0.5)")
    ap.add_argument("--clip_pct_hi", type=float, default=99.5, help="Percentil superior para clip (default 99.5)")
    args = ap.parse_args()
    main(args)
