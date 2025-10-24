# universal_nn.py (v2.1) - fine-tune fijo + mejoras

import argparse
import os
import json
import numpy as np
import pandas as pd
import joblib
from typing import Tuple, Optional

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_recall_fscore_support, roc_auc_score
)

import tensorflow as tf
from tensorflow.keras import Sequential, regularizers
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# ----------------------------- utils
def set_seeds(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)

def infer_task_type(y: pd.Series, user_task: Optional[str]) -> Tuple[str, bool, int]:
    if user_task in {"regression", "classification"}:
        if user_task == "classification":
            uniq = np.unique(y)
            return "classification", (len(uniq) == 2), len(uniq)
        return "regression", False, 0
    yv = y.dropna().values
    uniq = np.unique(yv)
    is_int_like = np.all(np.equal(np.mod(uniq, 1), 0))
    if is_int_like and len(uniq) <= 10:
        return "classification", (len(uniq) == 2), len(uniq)
    return "regression", False, 0

def build_preprocessor(df: pd.DataFrame, target: str) -> Tuple[ColumnTransformer, list, list]:
    X = df.drop(columns=[target])
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    num_tr = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_tr = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])

    pre = ColumnTransformer([("num", num_tr, numeric), ("cat", cat_tr, categorical)], remainder="drop")
    return pre, numeric, categorical

def build_model(input_dim: int, task: str, is_binary: bool, n_classes: int, width: int = 128) -> tf.keras.Model:
    l2 = regularizers.l2(1e-4)
    m = Sequential()
    m.add(Dense(width, activation="relu", kernel_regularizer=l2, input_shape=(input_dim,)))
    m.add(BatchNormalization()); m.add(Dropout(0.20))
    m.add(Dense(width // 2, activation="relu", kernel_regularizer=l2))
    m.add(BatchNormalization()); m.add(Dropout(0.15))
    m.add(Dense(width // 4, activation="relu", kernel_regularizer=l2))
    m.add(Dropout(0.10))

    if task == "regression":
        m.add(Dense(1, activation="linear"))
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.Huber(delta=1.0),
                  metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")])
    else:
        if is_binary:
            m.add(Dense(1, activation="sigmoid"))
            m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                      loss="binary_crossentropy", metrics=["accuracy"])
        else:
            m.add(Dense(n_classes, activation="softmax"))
            m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

def evaluate(task: str, is_binary: bool, y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray]=None):
    if task == "regression":
        print(f"[REG] MSE: {mean_squared_error(y_true, y_pred):.4f} | "
              f"MAE: {mean_absolute_error(y_true, y_pred):.4f} | "
              f"R2: {r2_score(y_true, y_pred):.4f}")
    else:
        avg = "binary" if is_binary else "macro"
        acc = accuracy_score(y_true, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        print(f"[CLA] Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        if is_binary and y_prob is not None:
            try:
                auc = roc_auc_score(y_true, y_prob)
                print(f"[CLA] ROC-AUC: {auc:.4f}")
            except Exception:
                pass

def maybe_log_transform(y: pd.Series, enable: bool):
    if not enable:
        return y.values, (lambda a: a)
    y_log = np.log1p(y.values.astype(float))
    inv = lambda a: np.expm1(a)
    return y_log, inv

# ----------------------------- main
def main(args):
    set_seeds(args.seed)

    df = pd.read_csv(args.csv)
    if args.target not in df.columns:
        raise ValueError(f"No existe la columna objetivo '{args.target}'. Columnas: {list(df.columns)}")

    y_raw = df[args.target]
    task, is_binary, n_classes = infer_task_type(y_raw, args.task)
    print(f"Tarea detectada: {task} | binaria={is_binary} | clases={n_classes if task=='classification' else '-'}")

    # Preprocesamiento
    if args.from_preproc and os.path.exists(args.from_preproc):
        print(f"Usando preprocesador existente: {args.from_preproc}")
        pre = joblib.load(args.from_preproc)
        X = df.drop(columns=[args.target])
        X_tr = pre.transform(X)
    else:
        print("Creando y ajustando preprocesador...")
        pre, _, _ = build_preprocessor(df, args.target)
        X = df.drop(columns=[args.target])
        X_tr = pre.fit_transform(X)

    # Objetivo (posible log)
    if task == "regression":
        y_proc, inv_target = maybe_log_transform(y_raw, args.log_target)
    else:
        y_proc, inv_target = y_raw.values, (lambda a: a)

    strat = y_proc if (task == "classification" and len(np.unique(y_proc)) > 1) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_tr, y_proc, test_size=args.test_size, random_state=args.seed, stratify=strat
    )

    input_dim_data = X_train.shape[1]

    # --------- modelo: cargar para fine-tune o crear nuevo
    if args.from_model and os.path.exists(args.from_model):
        print(f"Haciendo fine-tune desde: {args.from_model}")
        model = tf.keras.models.load_model(args.from_model)
        # chequeo de dimensiones
        in_dim_model = model.input_shape[-1]
        if in_dim_model != input_dim_data:
            raise ValueError(
                f"Dimensiones no coinciden (modelo={in_dim_model}, datos={input_dim_data}). "
                f"Usa el preprocesador que corresponde a ese modelo (--from_preproc) o entrena desde cero."
            )
        # re-compile con LR menor para afinar
        if task == "regression":
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                          loss=tf.keras.losses.Huber(delta=1.0),
                          metrics=[tf.keras.metrics.MeanAbsoluteError(name='mae')])
        else:
            if is_binary:
                model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                              loss="binary_crossentropy", metrics=["accuracy"])
            else:
                model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    else:
        model = build_model(input_dim_data, task, is_binary, n_classes, width=args.width)

    # class weights (solo clasificación)
    class_weight = None
    if task == "classification":
        classes = np.unique(y_train)
        if len(classes) > 1:
            cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
            class_weight = {int(k): float(v) for k, v in zip(classes, cw)}
            print("Class weights:", class_weight)

    callbacks = [
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1, min_lr=1e-5),
        EarlyStopping(patience=20, restore_best_weights=True, monitor="val_loss", verbose=1),
        ModelCheckpoint(filepath=args.out_model, save_best_only=True, monitor="val_loss", verbose=1)
    ]

    history = model.fit(
        X_train, y_train,
        epochs=args.epochs,
        batch_size=args.batch,
        validation_split=args.val_size,
        callbacks=callbacks,
        verbose=1,
        class_weight=class_weight
    )

    # -------- evaluación
    if task == "regression":
        y_pred_log = model.predict(X_test).ravel()
        y_pred = inv_target(y_pred_log)
        # si usamos log, y_test está en log; lo invertimos para métricas en escala original
        y_true = inv_target(y_test) if args.log_target else y_test
        evaluate(task, is_binary, y_true, y_pred)
    else:
        if is_binary:
            y_prob = model.predict(X_test).ravel()
            y_pred = (y_prob > 0.5).astype(int)
            evaluate(task, is_binary, y_test, y_pred, y_prob)
        else:
            prob = model.predict(X_test)
            y_pred = np.argmax(prob, axis=1)
            evaluate(task, is_binary, y_test, y_pred)

    # -------- artefactos
    os.makedirs(os.path.dirname(args.out_model), exist_ok=True)
    if not (args.from_preproc and os.path.exists(args.from_preproc)):
        joblib.dump(pre, args.out_preproc)
        print(f"✅ Preprocesador guardado en: {args.out_preproc}")
    print(f"✅ Modelo (mejor checkpoint) guardado en: {args.out_model}")

    meta = {
        "task": task, "is_binary": is_binary,
        "n_classes": int(n_classes) if task == "classification" else None,
        "log_target": bool(args.log_target), "seed": args.seed
    }
    with open(os.path.join(os.path.dirname(args.out_model), "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    sample = X_test[:1]
    pred_sample = model.predict(sample)
    if task == "regression":
        pred_sample = inv_target(pred_sample)
    print("Ejemplo de predicción (primera fila del test):", pred_sample)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Red neuronal tabular (regresión/clasificación) con fine-tuning robusto.")
    p.add_argument("--csv", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--task", choices=["regression", "classification"], default=None)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--val_size", type=float, default=0.2)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--log_target", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_model", default="artifacts/model.keras")
    p.add_argument("--out_preproc", default="artifacts/preprocessor.joblib")
    p.add_argument("--from_model", default=None)
    p.add_argument("--from_preproc", default=None)
    args = p.parse_args()
    main(args)
