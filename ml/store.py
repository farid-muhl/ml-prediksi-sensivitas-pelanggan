"""Manajemen data transaksi (CRUD) di atas file CSV yang dipakai untuk training."""
import csv
import math
import re
import threading
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "dataset.csv"
DEMO = BASE / "data" / "demo_dataset.csv"
LOCK = threading.RLock()


class DataError(ValueError):
    pass


def active_path():
    return DATA if DATA.exists() else DEMO


def _delimiter(path):
    try:
        head = path.read_bytes()[:8192].decode("utf-8-sig", errors="ignore")
        return csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
    except Exception:
        return ","


def load():
    p = active_path()
    sep = _delimiter(p)
    try:
        df = pd.read_csv(p, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(p, sep=sep, dtype=str, keep_default_na=False, encoding="latin-1")
    df.columns = [str(c).strip() for c in df.columns]
    return df, sep, p


def save(df, sep, p):
    tmp = p.with_suffix(".tmp")
    df.to_csv(tmp, sep=sep, index=False, encoding="utf-8")
    tmp.replace(p)


def id_col(df):
    for c in df.columns:
        n = re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")
        if n == "id" or n.endswith("_id"):
            return c
    return None


def next_id(df, col):
    best, prefix, width = -1, "", 0
    for v in df[col]:
        m = re.fullmatch(r"(.*?)(\d+)", v)
        if m and int(m.group(2)) > best:
            best, prefix, width = int(m.group(2)), m.group(1), len(m.group(2))
    return f"{prefix}{best + 1:0{width}d}" if best >= 0 else ""


def columns_meta(df):
    meta = []
    for c in df.columns:
        s = df[c][df[c] != ""]
        if len(s) and pd.to_numeric(s, errors="coerce").notna().mean() > 0.95:
            meta.append({"name": c, "type": "num"})
        elif len(s) and s.str.fullmatch(r"\d{4}-\d{2}-\d{2}").mean() > 0.95:
            meta.append({"name": c, "type": "date"})
        elif len(s) and s.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}").mean() > 0.95:
            meta.append({"name": c, "type": "datetime"})
        elif 0 < s.nunique() <= 60:
            meta.append({"name": c, "type": "cat", "options": sorted(s.unique().tolist())})
        else:
            meta.append({"name": c, "type": "text", "long": bool(len(s) and s.str.len().max() > 120)})
    return meta


def clean_record(df, rec, create, skip=None):
    out = {}
    for m in columns_meta(df):
        v = rec.get(m["name"])
        v = "" if v is None else str(v).strip()
        if v and m["type"] == "num":
            try:
                ok = math.isfinite(float(v))
            except ValueError:
                ok = False
            if not ok:
                raise DataError(f"Kolom '{m['name']}' harus berupa angka.")
        if v and m["type"] == "date" and pd.isna(pd.to_datetime(v, errors="coerce", format="%Y-%m-%d")):
            raise DataError(f"Kolom '{m['name']}' harus berformat tanggal YYYY-MM-DD.")
        if v and m["type"] == "datetime":
            v = v.replace("T", " ")
            v = v + ":00" if len(v) == 16 else v
            if pd.isna(pd.to_datetime(v, errors="coerce", format="%Y-%m-%d %H:%M:%S")):
                raise DataError(f"Kolom '{m['name']}' harus berformat YYYY-MM-DD HH:MM:SS.")
        out[m["name"]] = v
    if not any(out.values()):
        raise DataError("Isi minimal satu kolom.")
    idc = id_col(df)
    if idc:
        if not out[idc] and create:
            out[idc] = next_id(df, idc)
        if not out[idc]:
            raise DataError(f"Kolom '{idc}' wajib diisi.")
        dup = df[idc] == out[idc]
        if skip is not None:
            dup &= df.index != skip
        if dup.any():
            raise DataError(f"{idc} '{out[idc]}' sudah dipakai.")
    return out


def query(q="", sort="", direction="asc", page=1, per_page=15):
    with LOCK:
        df, _, p = load()
    meta = columns_meta(df)
    view = df
    if q:
        mask = pd.Series(False, index=df.index)
        for c in df.columns:
            mask |= df[c].str.contains(q, case=False, regex=False)
        view = df[mask]
    if sort in df.columns:
        num = next(m["type"] for m in meta if m["name"] == sort) == "num"
        key = pd.to_numeric(view[sort], errors="coerce") if num else view[sort].str.lower()
        view = view.assign(_k=key).sort_values("_k", ascending=direction != "desc", kind="stable",
                                               na_position="last").drop(columns="_k")
    per_page = min(max(per_page, 1), 200)
    pages = max(1, math.ceil(len(view) / per_page))
    page = min(max(page, 1), pages)
    chunk = view.iloc[(page - 1) * per_page: page * per_page]
    rows = [{**r, "_i": int(i)} for i, r in zip(chunk.index, chunk.to_dict("records"))]
    return {"columns": meta, "id_col": id_col(df), "rows": rows, "total": len(view), "total_all": len(df),
            "page": page, "pages": pages, "per_page": per_page, "demo": p == DEMO}


def create(rec):
    with LOCK:
        df, sep, p = load()
        out = clean_record(df, rec, create=True)
        save(pd.concat([df, pd.DataFrame([out])], ignore_index=True), sep, p)
    return {"n": 1}


def update(i, rec):
    with LOCK:
        df, sep, p = load()
        if not 0 <= i < len(df):
            raise DataError("Data tidak ditemukan (mungkin sudah dihapus). Muat ulang tabel.")
        out = clean_record(df, rec, create=False, skip=i)
        for c, v in out.items():
            df.at[i, c] = v
        save(df, sep, p)
    return {"n": 1}


def delete(ids):
    with LOCK:
        df, sep, p = load()
        ids = sorted({int(i) for i in ids if 0 <= int(i) < len(df)})
        if not ids:
            raise DataError("Data tidak ditemukan.")
        if len(ids) >= len(df):
            raise DataError("Dataset tidak boleh kosong.")
        save(df.drop(index=ids).reset_index(drop=True), sep, p)
    return {"n": len(ids)}
