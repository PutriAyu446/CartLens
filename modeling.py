"""Pelatihan dan pemakaian model klasifikasi kategori pengeluaran.

Dua mode:
  "cadangan": kategori 'lainnya' TIDAK dilatih. Kalau keyakinan model < ambang,
              hasilnya dialihkan ke 'lainnya'.
  "kelas"   : 'lainnya' dilatih sebagai kategori biasa; ambang hanya dipakai sebagai tanda "kurang yakin".
Model disimpan sebagai dict (bukan objek khusus) bersama versi scikit-learn. Kalau versi berbeda
saat dimuat, model dilatih ulang dari data/labeled_9kat_final.csv (hanya beberapa detik).
"""
import os

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

DATA_PATH = "data/labeled_9kat_final.csv"
MODEL_PATH = "model_9kat.joblib"
KATEGORI_CADANGAN = "lainnya"
AMBANG_DEFAULT = 0.35
MODE_DEFAULT = "cadangan"


def buat_pipeline():
    """Potongan huruf (tahan salah baca OCR) + kata utuh 1-2 kata (kata pendek seperti 'bioskop')."""
    fitur = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True,
                        token_pattern=r"(?u)\b[a-zA-Z&]{2,}\b"),
    )
    return make_pipeline(fitur, LogisticRegression(max_iter=2000, C=10, class_weight="balanced"))


def latih(df: pd.DataFrame, mode: str = MODE_DEFAULT, ambang: float = AMBANG_DEFAULT) -> dict:
    df = df.dropna(subset=["item_name", "label"])
    if mode == "cadangan":
        df = df[df["label"] != KATEGORI_CADANGAN]
    pipe = buat_pipeline().fit(df["item_name"], df["label"])
    kategori = list(pipe.classes_)
    if mode == "cadangan":
        kategori.append(KATEGORI_CADANGAN)
    return {"pipeline": pipe, "mode": mode, "ambang": float(ambang),
            "kategori": sorted(kategori), "versi_sklearn": sklearn.__version__}


def simpan(bundle: dict, path: str = MODEL_PATH) -> None:
    joblib.dump(bundle, path)


def muat_atau_latih(model_path: str = MODEL_PATH, data_path: str = DATA_PATH,
                    mode: str = MODE_DEFAULT, ambang: float = AMBANG_DEFAULT) -> dict:
    """Muat model tersimpan; latih ulang kalau belum ada, rusak, versi beda, atau mode beda."""
    if os.path.exists(model_path):
        try:
            b = joblib.load(model_path)
            if (isinstance(b, dict) and b.get("versi_sklearn") == sklearn.__version__
                    and b.get("mode") == mode):
                b["ambang"] = float(ambang)
                return b
        except Exception:  # noqa: BLE001 - file lama/rusak: latih ulang
            pass
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data latih tidak ditemukan: {data_path}")
    b = latih(pd.read_csv(data_path), mode, ambang)
    try:
        simpan(b, model_path)
    except OSError:
        pass  # folder tidak bisa ditulis (mis. hosting read-only); model tetap dipakai di memori
    return b


def prediksi(bundle: dict, names, ambang: float | None = None) -> pd.DataFrame:
    """Kolom: kategori (hasil akhir), keyakinan, tebakan_model, dialihkan (True bila diganti ke 'lainnya')."""
    names = [str(n).lower() for n in names]
    if not names:
        return pd.DataFrame(columns=["kategori", "keyakinan", "tebakan_model", "dialihkan"])
    ambang = bundle["ambang"] if ambang is None else float(ambang)
    pipe = bundle["pipeline"]
    p = pipe.predict_proba(names)
    mp = p.max(axis=1)
    top = pipe.classes_[p.argmax(axis=1)]
    if bundle["mode"] == "cadangan":
        dialih = mp < ambang
        final = np.where(dialih, KATEGORI_CADANGAN, top)
    else:
        dialih = np.zeros(len(names), dtype=bool)
        final = top
    return pd.DataFrame({"kategori": final, "keyakinan": np.round(mp, 2),
                         "tebakan_model": top, "dialihkan": dialih})
