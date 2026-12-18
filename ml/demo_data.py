"""Generator data sintetis (fallback) bila data/dataset.csv belum ada.
Struktur kolom mengikuti tema dataset UMKM e-commerce Indonesia."""
import numpy as np
import pandas as pd

PROVINSI = {
    "DKI Jakarta": 0.9, "Jawa Barat": 1.0, "Jawa Tengah": 1.1, "Jawa Timur": 1.15,
    "DI Yogyakarta": 1.1, "Banten": 1.0, "Sumatera Utara": 1.8, "Sulawesi Selatan": 2.0,
    "Kalimantan Timur": 2.2, "Bali": 1.6, "Nusa Tenggara Timur": 2.8, "Papua": 3.5,
}
PLATFORM = ["Shopee", "Tokopedia", "TikTok Shop", "Lazada", "Bukalapak"]
PAYMENT = ["COD", "Transfer Bank", "E-Wallet", "Kartu Kredit", "PayLater"]
KATEGORI = ["Fashion", "Makanan & Minuman", "Kecantikan", "Elektronik", "Rumah Tangga", "Kerajinan"]


def generate(n=10000, seed=42):
    r = np.random.default_rng(seed)
    prov = r.choice(list(PROVINSI), n)
    plat = r.choice(PLATFORM, n, p=[.4, .25, .2, .1, .05])
    pay = r.choice(PAYMENT, n, p=[.2, .25, .35, .08, .12])
    kat = r.choice(KATEGORI, n)
    harga = np.round(np.exp(r.normal(11.2, 0.9, n)), -2).clip(10000, 5_000_000)
    berat = np.round(r.gamma(2.0, 400, n)).clip(50, 10000)
    jumlah = r.integers(1, 6, n)
    voucher = r.choice([0, 1], n, p=[.6, .4])
    faktor = np.array([PROVINSI[p] for p in prov])
    ongkir = np.round((8000 + berat / 1000 * 4500) * faktor * r.uniform(.85, 1.2, n), -2)
    ongkir = np.where(voucher == 1, ongkir * .6, ongkir)
    rasio = ongkir / harga
    skor = (rasio * 6 + (pay == "COD") * .35 + (pay == "PayLater") * -.15
            + (plat == "TikTok Shop") * .1 + r.normal(0, .35, n))
    q1, q2 = np.quantile(skor, [.35, .70])
    label = np.where(skor < q1, "Rendah", np.where(skor < q2, "Sedang", "Tinggi"))
    tgl = pd.to_datetime("2026-01-01") + pd.to_timedelta(r.integers(0, 330, n), unit="D")
    return pd.DataFrame({
        "order_id": [f"ORD{100000 + i}" for i in range(n)], "tanggal": tgl.strftime("%Y-%m-%d"),
        "platform": plat, "provinsi": prov, "kategori_produk": kat, "harga_produk": harga,
        "berat_gram": berat, "jumlah_item": jumlah, "ada_voucher": voucher,
        "metode_pembayaran": pay, "ongkir": ongkir, "sensitivitas_ongkir": label,
    })


if __name__ == "__main__":
    generate().to_csv("data/demo_dataset.csv", index=False)
    print("OK -> data/demo_dataset.csv")
