"""Analisis detail hasil prediksi.

Selain label + probabilitas, modul ini menghasilkan:
- tingkat keyakinan model,
- keterangan (ringkasan, arti kelas, indikator ongkir dibanding profil tiap kelas),
- faktor pendorong prediksi (analisis sensitivitas lokal per fitur),
- simulasi pilihan (what-if: subsidi ongkir, nilai belanja, ekspedisi, pembayaran, platform),
- daftar saran tindakan berprioritas.

Semua kolom dideteksi dari nama fitur, jadi tetap jalan untuk dataset Kaggle maupun data demo.
"""
import re

import numpy as np
import pandas as pd

from . import pipeline

ARTI = {
    "Rendah": "Konsumen cenderung tetap membeli walau ada ongkir. Ongkir bukan penentu utama keputusan belanja.",
    "Sedang": "Ongkir ikut dipertimbangkan. Konsumen bisa menunda checkout atau membandingkan toko lain bila ongkir terasa mahal.",
    "Tinggi": "Ongkir sangat menentukan keputusan. Risiko keranjang ditinggalkan (cart abandonment) tinggi bila ongkir tidak ditekan.",
}
BASE_SARAN = {
    "Rendah": [("Pertahankan strategi saat ini", "Fokus pada kualitas produk, foto, ulasan, dan variasi pilihan; "
                "subsidi ongkir besar tidak terlalu diperlukan untuk transaksi seperti ini.")],
    "Sedang": [("Gunakan gratis ongkir bersyarat", "Pasang voucher gratis ongkir dengan minimum belanja agar konsumen "
                "menambah item, bukan subsidi penuh di semua transaksi.")],
    "Tinggi": [("Prioritaskan penurunan ongkir", "Konsumen sangat sensitif: tonjolkan label gratis ongkir/subsidi di "
                "halaman produk dan pilih kurir yang paling hemat untuk rute ini.")],
}
JAUH = r"antar-pulau|antar_pulau|3t|tertinggal|luar jawa|luar pulau"
ACTIONABLE = [  # (pola nama kolom kategorikal yang bisa dipilih penjual, judul)
    (r"ekspedisi|kurir|courier|logistik", "Layanan ekspedisi"),
    (r"pembayaran|payment", "Metode pembayaran"),
    (r"platform|marketplace", "Platform e-commerce"),
]


# ---------------- util ----------------
def _pick(names, pats, exclude=()):
    for p in pats:
        for n in names:
            if n not in exclude and re.search(p, n):
                return n
    return None


def _cols(schema):
    num = [s["name"] for s in schema if s["type"] == "num"]
    sub = _pick(num, [r"subsidi|gratis_ongkir|free_?ship"])
    ship = _pick(num, [r"ongkos_kirim|ongkir|shipping|biaya_kirim|freight"], exclude=(sub,))
    netto = _pick(num, [r"netto|_net($|_)"])
    price = _pick(num, [r"bruto", r"harga|price", r"nilai_transaksi|nilai_pesanan|subtotal|gmv"],
                  exclude=(sub, ship, netto))
    disc = _pick(num, [r"diskon|discount|voucher"], exclude=(sub, ship, netto, price))
    cat = [s["name"] for s in schema if s["type"] == "cat"]
    return {"sub": sub, "ship": ship, "price": price, "netto": netto, "disc": disc,
            "region": _pick(cat, [r"wilayah|zona|region"]),
            "late": _pick(cat, [r"terlambat|keterlambatan|delay"]),
            "pay": _pick(cat, [r"pembayaran|payment"])}


def _is_money(name):
    return bool(re.search(r"idr|rp|harga|price|ongkir|ongkos|subsidi|diskon|nilai|biaya|netto|bruto", name))


def rupiah(v):
    return "Rp" + f"{float(v):,.0f}".replace(",", ".")


def fmt_val(name, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, str):
        return v
    if _is_money(name):
        return rupiah(v)
    return f"{v:,.2f}".rstrip("0").rstrip(".").replace(",", "X").replace(".", ",").replace("X", ".")


def nice(name):
    return name.replace("_idr", "").replace("_", " ")


def pct(x):
    return f"{x * 100:.0f}%"


# ---------------- profil data (dihitung saat training / saat model dimuat) ----------------
def build_profile(X, y, schema):
    c = _cols(schema)
    ref, kelas = {}, {}
    for s in schema:
        col = X[s["name"]]
        if s["type"] == "num":
            ref[s["name"]] = float(col.median())
        else:
            m = col.dropna().astype(str).mode()
            ref[s["name"]] = str(m.iloc[0]) if len(m) else (s["options"][0] if s["options"] else "")
    df = X.copy()
    df["_y"] = y.values
    rasio = {}
    if c["ship"] and c["price"]:
        df["_r_ongkir"] = df[c["ship"]] / df[c["price"]].replace(0, np.nan)
    if c["sub"] and c["ship"]:
        df["_r_sub"] = (df[c["sub"]] / df[c["ship"]].replace(0, np.nan)).clip(0, 1)
    for lab, g in df.groupby("_y"):
        kelas[str(lab)] = {k: round(float(g[k].median()), 4) for k in ("_r_ongkir", "_r_sub") if k in g}
        kelas[str(lab)]["n"] = int(len(g))
    for k in ("_r_ongkir", "_r_sub"):
        if k in df:
            rasio[k] = round(float(df[k].median()), 4)
    netto_ok = False
    if all(c[k] for k in ("price", "ship", "sub", "netto")):
        calc = df[c["price"]] - (df[c["disc"]] if c["disc"] else 0) + df[c["ship"]] - df[c["sub"]]
        netto_ok = bool((np.abs(calc - df[c["netto"]]) < 1).mean() > 0.9)
    return {"ref": ref, "kelas": kelas, "rasio_global": rasio, "netto_ok": netto_ok}


def profile_from_csv(bundle, csv_path):
    """Untuk model lama yang belum menyimpan profil."""
    df = pipeline.clean(pipeline.read_csv(csv_path))
    df, y, _, _ = pipeline.build_target(df)
    names = [s["name"] for s in bundle["schema"]]
    X = df.reindex(columns=names)
    return build_profile(X, y, bundle["schema"])


# ---------------- analisis ----------------
def _score_fn(labels):
    order = [l for l in pipeline.ORDER if l in labels] or list(labels)
    w = {l: (i / (len(order) - 1) if len(order) > 1 else 0) for i, l in enumerate(order)}
    return lambda probs: float(sum(w.get(k, 0) * v for k, v in probs.items()) * 100), order


def _sync(row, c, prof):
    """Jaga konsistensi nilai netto saat simulasi mengubah subsidi / nilai belanja."""
    if prof.get("netto_ok"):
        row[c["netto"]] = row[c["price"]] - (row[c["disc"]] if c["disc"] else 0) + row[c["ship"]] - row[c["sub"]]
    return row


def _batch(pipe, rows):
    P = pipe.predict_proba(pd.DataFrame(rows))
    cls = list(pipe.classes_)
    return [{k: float(p) for k, p in zip(cls, r)} for r in P]


def analyze(bundle, values):
    schema, pipe = bundle["schema"], bundle["pipeline"]
    prof = bundle.get("profil") or {"ref": {}, "kelas": {}, "rasio_global": {}, "netto_ok": False}
    c = _cols(schema)
    sch = {s["name"]: s for s in schema}
    row = pipeline.to_row(bundle, values)
    for k, v in row.items():  # nilai kosong -> nilai acuan data
        if isinstance(v, float) and np.isnan(v) and k in prof["ref"]:
            row[k] = prof["ref"][k]
    score, order = _score_fn(bundle["labels"])
    base = _batch(pipe, [row])[0]
    label = max(base, key=base.get)
    ranked = sorted(base.items(), key=lambda kv: -kv[1])
    p1, p2 = ranked[0][1], (ranked[1][1] if len(ranked) > 1 else 0)
    s0 = score(base)

    # ---- keyakinan ----
    if p1 >= 0.75 and p1 - p2 >= 0.4:
        lvl, ket = "Tinggi", "Model cukup yakin; pola transaksi ini jelas mirip kelompok " + label + "."
    elif p1 >= 0.5:
        lvl, ket = "Sedang", f"Ada kemiripan juga dengan kelompok {ranked[1][0]}; gunakan hasil sebagai arahan."
    else:
        lvl, ket = "Rendah", "Transaksi berada di perbatasan antar kelas; cek ulang data input sebelum mengambil keputusan."
    keyakinan = {"level": lvl, "nilai": round(p1, 4), "selisih": round(p1 - p2, 4),
                 "kedua": ranked[1][0] if len(ranked) > 1 else None, "keterangan": ket}

    # ---- indikator ongkir ----
    indikator = []
    kel = prof.get("kelas", {})
    def cmp(key):
        return {l: kel[l][key] for l in order if l in kel and key in kel[l]}
    r_ongkir = r_sub = None
    if c["ship"] and c["price"] and row[c["price"]]:
        r_ongkir = row[c["ship"]] / row[c["price"]]
        indikator.append({"nama": "Porsi ongkir terhadap nilai belanja", "nilai": pct(r_ongkir),
                          "pembanding": {l: pct(v) for l, v in cmp("_r_ongkir").items()},
                          "keterangan": f"Ongkir {rupiah(row[c['ship']])} dari belanja {rupiah(row[c['price']])}."})
    if c["sub"] and c["ship"] and row[c["ship"]]:
        r_sub = min(max(row[c["sub"]] / row[c["ship"]], 0), 1)
        bayar = max(row[c["ship"]] - row[c["sub"]], 0)
        indikator.append({"nama": "Cakupan subsidi ongkir", "nilai": pct(r_sub),
                          "pembanding": {l: pct(v) for l, v in cmp("_r_sub").items()},
                          "keterangan": f"Konsumen masih menanggung ongkir {rupiah(bayar)}." if bayar
                          else "Ongkir sudah ditanggung penuh oleh subsidi."})
    jauh = bool(c["region"] and re.search(JAUH, str(row[c["region"]]).lower()))
    if c["region"]:
        indikator.append({"nama": "Wilayah pengiriman", "nilai": str(row[c["region"]]), "pembanding": {},
                          "keterangan": "Rute jauh: ongkir cenderung mahal dan pengiriman lebih lama." if jauh
                          else "Rute relatif dekat; ongkir umumnya lebih terkendali."})

    # ---- faktor pendorong (ganti satu fitur dengan nilai acuan, lihat perubahan peluang) ----
    names, rows = [], []
    for s in schema:
        n = s["name"]
        if n in prof["ref"] and str(prof["ref"][n]) != str(row[n]):
            r = dict(row); r[n] = prof["ref"][n]
            if c["netto"] and n in (c["sub"], c["price"], c["ship"], c["disc"]):
                r = _sync(r, c, prof)
            names.append(n); rows.append(r)
    faktor = []
    if rows:
        for n, pr in zip(names, _batch(pipe, rows)):
            d = base[label] - pr[label]
            if abs(d) >= 0.01:
                faktor.append({"fitur": nice(n), "nilai": fmt_val(n, row[n]), "acuan": fmt_val(n, prof["ref"][n]),
                               "efek": round(d, 4),
                               "arah": f"mendorong ke {label}" if d > 0 else f"menahan dari {label}"})
    faktor.sort(key=lambda f: -abs(f["efek"]))
    faktor = faktor[:6]

    # ---- simulasi pilihan ----
    sims, best_changes = [], {}
    def lab(p): return max(p, key=p.get)

    def lower_cls(p):
        return lab(p) in order and label in order and order.index(lab(p)) < order.index(label)

    def ladder(judul, col, vals, kalimat, saat_ini):
        """Coba beberapa nilai numerik; rekomendasikan nilai pertama (paling ringan) yang menurunkan kelas."""
        vals = [v for v in dict.fromkeys(vals) if sch[col]["min"] <= v <= sch[col]["max"]]
        if not vals:
            return None
        res = _batch(pipe, [_sync({**row, col: float(v)}, c, prof) if c["netto"] else {**row, col: float(v)}
                            for v in vals])
        opsi = [{"pilihan": rupiah(v), "label": lab(p), "skor": round(score(p))} for v, p in zip(vals, res)]
        rek, dampak = None, 0
        for v, p in zip(vals, res):
            if lower_cls(p):
                rek, dampak = kalimat(v, p), round(s0 - score(p))
                best_changes[col] = float(v)
                break
        sims.append({"judul": judul, "saat_ini": saat_ini, "opsi": opsi, "rekomendasi": rek, "dampak": dampak})
        return sims[-1]

    if c["ship"]:  # ongkir bisa ditekan lewat kurir ekonomi, kontrak ekspedisi, atau kemasan lebih ringan
        cur = row[c["ship"]]
        sm = ladder("Menekan ongkos kirim", c["ship"], [round(cur * f / 500) * 500 for f in (.9, .75, .6, .5)],
                    lambda v, p: f"Bila ongkir bisa ditekan ke {rupiah(v)} (kurir ekonomi, tarif kontrak, atau "
                                 f"kemasan lebih ringan), sensitivitas turun ke {lab(p)}.", rupiah(cur))
        if sm and not sm["rekomendasi"]:
            sm["rekomendasi"] = "Penurunan ongkir hingga 50% belum cukup untuk menurunkan kelas sensitivitas."

    if c["sub"] and c["ship"] and row[c["sub"]] < row[c["ship"]]:
        cur, ship = row[c["sub"]], row[c["ship"]]
        sm = ladder("Menambah subsidi ongkir", c["sub"],
                    [round((cur + (ship - cur) * f) / 500) * 500 for f in (.25, .5, .75, 1)],
                    lambda v, p: f"Naikkan subsidi ongkir ke {rupiah(v)} ({pct(v / ship)} dari ongkir) "
                                 f"agar sensitivitas turun ke {lab(p)}.", rupiah(cur))
        if sm and not sm["rekomendasi"]:
            sm["rekomendasi"] = ("Menurut pola data, menambah subsidi tidak menurunkan kelas: subsidi besar justru banyak "
                                 "diberikan pada transaksi yang memang sensitif. Pakai subsidi untuk menjaga konversi, "
                                 "bukan untuk mengubah kelas.")

    if c["price"]:
        cur = row[c["price"]]
        sm = ladder("Nilai belanja (bundling / minimum belanja)", c["price"],
                    [round(cur * m / 1000) * 1000 for m in (1.25, 1.5, 2, 3)],
                    lambda v, p: f"Dorong nilai keranjang minimal {rupiah(v)} (bundling / minimum belanja untuk gratis "
                                 f"ongkir) agar sensitivitas turun ke {lab(p)}.", rupiah(cur))
        if sm and not sm["rekomendasi"]:
            sm["rekomendasi"] = "Menaikkan nilai belanja hingga 3x belum menurunkan kelas sensitivitas."

    for pat, judul in ACTIONABLE:
        n = _pick([s["name"] for s in schema if s["type"] == "cat"], [pat])
        if not n:
            continue
        optsv = sch[n]["options"]
        res = _batch(pipe, [{**row, n: o} for o in optsv])
        pairs = sorted(zip(optsv, res), key=lambda t: score(t[1]))
        opsi = [{"pilihan": o, "label": lab(p), "skor": round(score(p))} for o, p in pairs]
        o, p = pairs[0]
        gain = s0 - score(p)
        rek = None
        if o != row[n] and gain >= 2:
            rek = f"Pilih {o} (skor {round(s0)} → {round(score(p))}, kelas {lab(p)})."
            best_changes[n] = o
        spread = max(score(q) for q in res) - min(score(q) for q in res)
        if not rek:
            rek = (f"Pilihan {judul.lower()} hampir tidak memengaruhi sensitivitas di data ini." if spread < 2
                   else f"{row[n]} sudah termasuk pilihan terbaik untuk transaksi ini.")
        sims.append({"judul": judul, "aksi": f"Ganti {judul.lower()}", "saat_ini": str(row[n]), "opsi": opsi[:5],
                     "rekomendasi": rek, "dampak": round(gain) if best_changes.get(n) == o else 0})

    if order and label == order[0]:
        for sm in sims:
            if not sm["dampak"]:
                sm["rekomendasi"] = f"Sensitivitas sudah {label}; {sm['judul'].lower()} tidak perlu diubah."

    gabungan = None
    if best_changes:
        r = _sync({**row, **best_changes}, c, prof) if c["netto"] else {**row, **best_changes}
        p = _batch(pipe, [r])[0]
        gabungan = {"perubahan": [f"{nice(k)}: {fmt_val(k, v)}" for k, v in best_changes.items()],
                    "label": lab(p), "skor": round(score(p)), "skor_awal": round(s0)}

    # ---- saran tindakan ----
    saran = []
    def add(judul, detail, prio):
        saran.append({"judul": judul, "detail": detail, "prioritas": prio})
    for sm in sorted([s for s in sims if s["dampak"] > 0], key=lambda s: -s["dampak"]):
        add(sm.get("aksi", sm["judul"]), sm["rekomendasi"], "Tinggi" if sm["dampak"] >= 15 else "Sedang")
    hi = label in order and order.index(label) >= len(order) - 1
    sim_ok = {s["judul"] for s in sims if s["dampak"] > 0}
    if r_ongkir is not None and r_ongkir >= 0.2 and not sim_ok & {"Menekan ongkos kirim",
                                                                   "Nilai belanja (bundling / minimum belanja)"}:
        add("Kurangi porsi ongkir", f"Ongkir mencapai {pct(r_ongkir)} dari nilai belanja. Tawarkan paket bundling, "
            "ongkir flat, atau kemasan lebih ringan agar porsi ongkir turun.", "Tinggi" if hi else "Sedang")
    if jauh:
        add("Optimalkan rute jauh", "Untuk tujuan antar-pulau/3T, pertimbangkan stok di gudang/mitra dekat pembeli, "
            "layanan kargo ekonomi, atau tampilkan estimasi ongkir sejak awal agar tidak mengejutkan saat checkout.",
            "Sedang")
    if c["late"] and re.search(r"terlambat", str(row[c["late"]]).lower()):
        add("Perbaiki ketepatan kirim", "Pengiriman terlambat menurunkan nilai yang dirasakan dari ongkir yang dibayar. "
            "Evaluasi ekspedisi dan waktu proses pesanan.", "Sedang")
    for j, d in BASE_SARAN.get(label, []):
        add(j, d, "Rendah" if saran else "Sedang")
    prio = {"Tinggi": 0, "Sedang": 1, "Rendah": 2}
    saran.sort(key=lambda s: prio[s["prioritas"]])

    # ---- ringkasan ----
    kal = [f"Transaksi ini diprediksi memiliki sensitivitas ongkir {label.upper()} "
           f"dengan peluang {pct(p1)} (keyakinan {lvl.lower()})."]
    if r_ongkir is not None:
        ref_r = kel.get(label, {}).get("_r_ongkir")
        kal.append(f"Ongkir setara {pct(r_ongkir)} dari nilai belanja" +
                   (f", sedangkan median kelompok {label} {pct(ref_r)}." if ref_r is not None else "."))
    if faktor:
        kal.append(f"Faktor paling berpengaruh: {faktor[0]['fitur']} ({faktor[0]['nilai']}).")
    if gabungan and gabungan["label"] != label:
        kal.append(f"Dengan menerapkan saran utama, kelas bisa turun ke {gabungan['label']}.")

    return {
        "label": label, "saran": pipeline.ADVICE.get(label, ""),
        "probabilitas": {k: round(v, 4) for k, v in base.items()},
        "skor": round(s0), "keyakinan": keyakinan, "arti": ARTI.get(label, ""),
        "ringkasan": " ".join(kal), "indikator": indikator, "faktor": faktor,
        "simulasi": sims, "gabungan": gabungan, "saran_detail": saran,
    }