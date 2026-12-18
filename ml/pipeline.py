"""Pipeline ML: deteksi kolom otomatis -> target -> training -> evaluasi -> prediksi."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE / "models" / "model.joblib"
METRICS_PATH = BASE / "models" / "metrics.json"

ORDER = ["Rendah", "Sedang", "Tinggi"]
ADVICE = {
    "Rendah": "Konsumen relatif tidak terpengaruh ongkir. Fokus pada kualitas produk, ulasan, dan variasi pilihan.",
    "Sedang": "Ongkir mulai memengaruhi keputusan. Coba voucher gratis ongkir dengan minimum belanja atau bundling produk.",
    "Tinggi": "Konsumen sangat sensitif terhadap ongkir. Pertimbangkan subsidi ongkir, gratis ongkir, kurir hemat, atau pengiriman dari gudang terdekat.",
}


# Kolom hasil/pasca-transaksi (ulasan, loyalitas, churn, dst.) tidak diketahui saat prediksi -> tidak dipakai sebagai fitur.
EXCLUDE = r"(^|_)(cot|ulasan|posterior|confidence|loyalitas|churn|rating|repeat)($|_)"


def is_text(s):
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def norm(c):
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


def read_csv(path):
    try:
        return pd.read_csv(path, sep=None, engine="python")
    except UnicodeDecodeError:
        return pd.read_csv(path, sep=None, engine="python", encoding="latin-1")


def find_col(df, keys, numeric=False, exclude=()):
    for k in keys:
        for c in df.columns:
            if c in exclude or k not in c:
                continue
            if numeric and not pd.api.types.is_numeric_dtype(df[c]):
                continue
            return c
    return None


def clean(df):
    df = df.copy()
    df.columns = [norm(c) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    for c in df.columns:
        if is_text(df[c]):
            s = df[c].astype(str).str.replace(r"[Rp\s]", "", regex=True).str.replace(",", "", regex=False)
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().mean() > 0.95:
                df[c] = num
    for c in [c for c in df.columns if re.search(r"tanggal|date|waktu|time", c)]:
        d = pd.to_datetime(df[c], errors="coerce")
        if d.notna().mean() > 0.8:
            df["bulan"] = d.dt.month
            df["hari_minggu"] = d.dt.dayofweek
        df = df.drop(columns=c)
    return df


def build_target(df):
    """Return (df, y, info, kolom_dibuang)."""
    drop = []
    tcol = find_col(df, ["sensitiv", "sensitivitas"])
    if tcol:
        y = df[tcol]
        if pd.api.types.is_numeric_dtype(y) and y.nunique() > 5:
            y = pd.qcut(y, 3, labels=ORDER, duplicates="drop")
        else:
            y = y.astype(str).where(y.notna())  # baris tanpa label diabaikan
        info = {"mode": "kolom target dari dataset", "kolom": tcol}
        drop.append(tcol)
    else:
        ship = find_col(df, ["ongkir", "ongkos", "shipping", "biaya_kirim", "delivery", "freight"], numeric=True)
        price = find_col(df, ["harga", "price", "nilai_pesanan", "order_value", "subtotal", "gmv", "total"],
                         numeric=True, exclude=(ship,))
        if not ship or not price:
            raise ValueError(
                "Kolom target tidak ditemukan. Dataset perlu kolom 'sensitivitas' ATAU kolom ongkir + harga "
                f"(numerik). Kolom terbaca: {list(df.columns)}")
        ratio = (df[ship] / df[price].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
        q1, q2 = ratio.quantile([.33, .66])
        y = pd.cut(ratio, [-np.inf, q1, q2, np.inf], labels=ORDER)
        info = {"mode": f"turunan rasio {ship} / {price} (kuantil 33% & 66%)", "kolom": f"{ship}/{price}",
                "batas_rendah_sedang": round(float(q1), 4), "batas_sedang_tinggi": round(float(q2), 4)}
        drop.append(ship)
    ok = y.notna()
    return df[ok], y[ok].astype(str), info, drop


def select_features(df, drop):
    X = df.drop(columns=drop, errors="ignore")
    for c in list(X.columns):
        if re.search(r"(^|_)(id|uuid|nama|name|email|phone|telepon|alamat|address|no|resi)($|_)", c) \
                or re.search(r"ratio|rasio|sensitiv", c) or re.search(EXCLUDE, c):
            X = X.drop(columns=c)
        elif X[c].nunique(dropna=True) <= 1:
            X = X.drop(columns=c)
        elif is_text(X[c]) and X[c].nunique() > 60:
            X = X.drop(columns=c)
    return X


def make_schema(X):
    schema = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
            s = X[c].dropna()
            schema.append({"name": c, "type": "num", "min": float(s.min()), "max": float(s.max()),
                           "median": float(s.median())})
        else:
            opts = X[c].dropna().astype(str).value_counts().index.tolist()[:60]
            schema.append({"name": c, "type": "cat", "options": sorted(opts)})
    return schema


def train(csv_path):
    df = clean(read_csv(csv_path))
    df, y, tinfo, drop = build_target(df)
    X = select_features(df, drop)
    schema = make_schema(X)
    num = [s["name"] for s in schema if s["type"] == "num"]
    cat = [s["name"] for s in schema if s["type"] == "cat"]
    for c in cat:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        X[c] = X[c].map(lambda v: str(v) if isinstance(v, (str, int, float, bool)) and v == v else np.nan)

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    results, best, best_f1, best_name = [], None, -1, ""
    for name, clf in candidates.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)]).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        f1 = f1_score(yte, pred, average="macro")
        results.append({"model": name, "accuracy": round(accuracy_score(yte, pred), 4), "f1_macro": round(f1, 4)})
        if f1 > best_f1:
            best, best_f1, best_name = pipe, f1, name

    labels = [l for l in ORDER if l in set(y)] or sorted(set(y))
    pred = best.predict(Xte)
    cm = confusion_matrix(yte, pred, labels=labels).tolist()
    sample = Xte.sample(min(600, len(Xte)), random_state=1)
    pi = permutation_importance(best, sample, yte.loc[sample.index], n_repeats=3, random_state=1, n_jobs=-1)
    imp = sorted(({"fitur": c, "nilai": round(float(v), 4)} for c, v in zip(X.columns, pi.importances_mean)),
                 key=lambda d: -d["nilai"])
    best.fit(X, y)  # refit pada seluruh data untuk dipakai prediksi

    metrics = {
        "baris": int(len(X)), "jumlah_fitur": int(X.shape[1]), "model_terbaik": best_name,
        "accuracy": next(r["accuracy"] for r in results if r["model"] == best_name),
        "f1_macro": round(best_f1, 4), "perbandingan": results, "labels": labels,
        "confusion_matrix": cm,
        "distribusi": {k: int(v) for k, v in y.value_counts().reindex(labels).fillna(0).items()},
        "importance": imp, "target": tinfo,
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    from .insight import build_profile  # profil data untuk analisis detail hasil prediksi
    profil = build_profile(X, y, schema)
    joblib.dump({"pipeline": best, "schema": schema, "labels": labels, "profil": profil}, MODEL_PATH)    
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def load():
    return joblib.load(MODEL_PATH)

def to_row(bundle, values):
    row = {}
    for s in bundle["schema"]:
        v = values.get(s["name"])
        if v in (None, ""):
            row[s["name"]] = np.nan
        elif s["type"] == "num":
            row[s["name"]] = float(v)
        else:
            row[s["name"]] = str(v)
    return row


def predict(bundle, values):
    row = to_row(bundle, values)
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(pd.DataFrame([row]))[0]
    classes = list(pipe.classes_)
    label = classes[int(np.argmax(proba))]
    return {"label": label, "saran": ADVICE.get(label, ""),
            "probabilitas": {c: round(float(p), 4) for c, p in zip(classes, proba)}}
