import json

from flask import Flask, jsonify, render_template, request, send_file

from ml import insight, pipeline, store
from ml.demo_data import generate

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024
STATE = {"bundle": None, "changes": 0}  # changes = jumlah perubahan data sejak model terakhir dilatih

def load_bundle():
    b = pipeline.load()   # ← harus pipeline.load(), BUKAN load_bundle()
    if "profil" not in b:  # model lama belum menyimpan profil data -> hitung dari dataset aktif
        try:
            b["profil"] = insight.profile_from_csv(b, store.active_path())
        except Exception as e:
            print("[WARN] profil data gagal dihitung:", e)
    return b
def ensure_model():
    if not store.DATA.exists() and not store.DEMO.exists():
        print("[INFO] data/dataset.csv tidak ditemukan -> memakai data demo sintetis.")
        generate().to_csv(store.DEMO, index=False)
    if not pipeline.MODEL_PATH.exists() or not pipeline.METRICS_PATH.exists():
        print("[INFO] model atau metrik belum lengkap -> melatih ulang model.")
        pipeline.train(store.active_path())
    try:
        STATE["bundle"] = load_bundle()
    except (OSError, EOFError, ValueError):
        print("[INFO] model tidak dapat dimuat -> melatih ulang model.")
        pipeline.train(store.active_path())
        STATE["bundle"] = load_bundle()


def mutate(fn):
    try:
        res = fn()
    except store.DataError as e:
        return jsonify({"error": str(e)}), 400
    STATE["changes"] += res["n"]
    return jsonify({"ok": True, "perubahan": STATE["changes"]})


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/schema")
def schema():
    return jsonify({"schema": STATE["bundle"]["schema"], "labels": STATE["bundle"]["labels"],
                    "demo": store.active_path() == store.DEMO})


@app.get("/api/metrics")
def metrics():
    try:
        return jsonify(json.loads(pipeline.METRICS_PATH.read_text(encoding="utf-8")))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return jsonify({"error": "Metrik model belum tersedia. Latih ulang model."}), 404


@app.post("/api/predict")
def predict():
    values = request.get_json(silent=True)
    if not isinstance(values, dict):
        return jsonify({"error": "Payload prediksi harus berupa JSON object."}), 400
    try:
        return jsonify(insight.analyze(STATE["bundle"], values))
    except (TypeError, ValueError, KeyError) as e:
        return jsonify({"error": str(e)}), 400
# ---------- Manajemen Data (CRUD) ----------
@app.get("/api/data")
def data_list():
    a = request.args
    d = store.query(a.get("q", "").strip(), a.get("sort", ""), a.get("dir", "asc"),
                    a.get("page", 1, type=int), a.get("per_page", 15, type=int))
    d["perubahan"] = STATE["changes"]
    return jsonify(d)


@app.post("/api/data")
def data_create():
    return mutate(lambda: store.create(request.get_json(force=True)))


@app.put("/api/data/<int:i>")
def data_update(i):
    return mutate(lambda: store.update(i, request.get_json(force=True)))


@app.delete("/api/data/<int:i>")
def data_delete(i):
    return mutate(lambda: store.delete([i]))


@app.post("/api/data/bulk-delete")
def data_bulk_delete():
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("ids"), list):
        return jsonify({"error": "Payload harus berisi daftar 'ids'."}), 400
    ids = body["ids"]
    if not all(isinstance(i, int) or (isinstance(i, str) and i.isdigit()) for i in ids):
        return jsonify({"error": "Semua id harus berupa angka."}), 400
    return mutate(lambda: store.delete(ids))


@app.get("/api/data/export")
def data_export():
    return send_file(store.active_path(), as_attachment=True, download_name="dataset_transaksi.csv",
                     mimetype="text/csv")


@app.post("/api/data/retrain")
def data_retrain():
    with store.LOCK:
        try:
            m = pipeline.train(store.active_path())
        except Exception as e:
            return jsonify({"error": str(e)}), 400
        STATE["bundle"], STATE["changes"] = load_bundle(), 0
    return jsonify(m)


@app.post("/api/train")
def retrain():
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(".csv"):
        return jsonify({"error": "Unggah file .csv"}), 400
    with store.LOCK:
        backup = store.DATA.read_bytes() if store.DATA.exists() else None
        f.save(store.DATA)
        try:
            m = pipeline.train(store.DATA)
        except Exception as e:
            if backup is not None:
                store.DATA.write_bytes(backup)
            else:
                store.DATA.unlink(missing_ok=True)
            return jsonify({"error": str(e)}), 400
        STATE["bundle"], STATE["changes"] = load_bundle(), 0
    return jsonify(m)


ensure_model()

if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
