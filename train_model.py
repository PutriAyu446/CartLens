"""Latih model dari data/labeled_9kat_final.csv dan simpan ke model_9kat.joblib.

  python train_model.py                      # mode cadangan (lainnya tidak dilatih), ambang 0.35
  python train_model.py --mode kelas         # lainnya dilatih sebagai kategori biasa
  python train_model.py --ambang 0.4
"""
import argparse

import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

import modeling

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["cadangan", "kelas"], default=modeling.MODE_DEFAULT)
ap.add_argument("--ambang", type=float, default=modeling.AMBANG_DEFAULT)
ap.add_argument("--data", default=modeling.DATA_PATH)
ap.add_argument("--out", default=modeling.MODEL_PATH)
a = ap.parse_args()

df = pd.read_csv(a.data).dropna(subset=["item_name", "label"])
d = df[df["label"] != "lainnya"] if a.mode == "cadangan" else df
tr, te = train_test_split(d, test_size=0.2, stratify=d["label"], random_state=42)
b = modeling.latih(tr, a.mode, a.ambang)
print(classification_report(te["label"], b["pipeline"].predict(te["item_name"]), zero_division=0))
b = modeling.latih(df, a.mode, a.ambang)       # model final: semua data
modeling.simpan(b, a.out)
print("Tersimpan:", a.out, "| mode:", a.mode, "| ambang:", a.ambang, "| kategori:", b["kategori"])
