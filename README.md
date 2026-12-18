# Shipping Cost Sensitivity Prediction System

Web app (Flask + scikit-learn) untuk memprediksi sensitivitas konsumen terhadap ongkos kirim
(Rendah / Sedang / Tinggi) dari harga produk, wilayah, platform e-commerce, dan metode pembayaran.

## Cara menjalankan
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python app.py
```
Buka http://127.0.0.1:5000

## Memakai dataset Kaggle
1. Unduh dataset dari Kaggle, ambil file CSV-nya.
2. Taruh sebagai `data/dataset.csv` lalu hapus `models/model.joblib`, **atau** unggah lewat tab **Latih Ulang** di web.
3. Tanpa dataset, aplikasi otomatis memakai data demo sintetis (ada banner di web).

Dataset Kaggle *Perilaku Belanja E-Commerce UMKM Indonesia 2026* sudah terpasang di `data/dataset.csv` dan modelnya sudah dilatih (target: `indeks_sensitivitas_ongkir`, dibagi 3 kelas kuantil).
Kolom hasil/pasca-transaksi (ulasan, loyalitas, churn, rating, repeat order, dll.) tidak dipakai sebagai fitur; daftarnya ada di `EXCLUDE` pada `ml/pipeline.py`.

## Logika target
- Jika dataset punya kolom berisi kata `sensitiv`/`sensitivitas`, kolom itu dipakai sebagai target.
- Jika tidak, target diturunkan dari rasio `ongkir / harga` (kuantil 33% dan 66% menjadi Rendah/Sedang/Tinggi).
  Kolom ongkir dikeluarkan dari fitur agar tidak terjadi kebocoran data (data leakage).
- Form prediksi dibuat dinamis dari kolom fitur yang dipakai saat training.

## Manajemen Data (CRUD)
Tab **Manajemen Data** untuk melihat, mencari, mengurutkan, menambah, mengubah, menghapus (satuan/banyak), dan mengekspor data transaksi.
Data yang diedit adalah `data/dataset.csv` (atau `data/demo_dataset.csv` bila memakai data demo). Setelah data berubah, tekan **Latih Ulang Model** agar prediksi memakai data terbaru.
Endpoint: `GET/POST /api/data`, `PUT/DELETE /api/data/<i>`, `POST /api/data/bulk-delete`, `GET /api/data/export`, `POST /api/data/retrain`.

## Struktur
```
app.py              Flask + API (/api/schema, /api/predict, /api/metrics, /api/train)
ml/store.py         CRUD data transaksi (CSV)
ml/pipeline.py      deteksi kolom, preprocessing, training 3 model, evaluasi
ml/demo_data.py     generator data demo
templates/ static/  antarmuka web
data/ models/       dataset & model tersimpan
```
Model dibandingkan: Logistic Regression, Random Forest, Gradient Boosting (dipilih berdasarkan F1 macro).
