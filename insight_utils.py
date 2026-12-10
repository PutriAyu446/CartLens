"""Penghubung antara data aplikasi dan modul rekomendasi kakak kelas (folder recommendation/).

- detect_anomalies  : dipakai apa adanya (Isolation Forest pada nominal, per kategori).
- analyze_budget    : dipakai sebagai pembanding (menghitung per KATEGORI, bukan per item).
Modul recommendation/ tidak diubah sama sekali.
"""
import pandas as pd

from recommendation import analyze_budget, detect_anomalies

# Kategori kita -> kunci kategori yang dikenal analyze_budget (CATEGORY_BUCKET milik kakak kelas)
KE_KATING = {
    "makanan_minuman": "makanan_minuman", "transportasi": "transportasi", "kesehatan": "kesehatan",
    "hiburan": "hiburan", "tagihan": "tagihan", "lainnya": "lainnya",
    "perawatan_diri": "belanja", "rumah_tangga": "belanja", "elektronik_gadget": "belanja",
}


def ke_transaksi(df: pd.DataFrame) -> list[dict]:
    """Ubah tabel riwayat (item, kategori, harga, struk, tanggal) menjadi daftar transaksi."""
    rows = []
    for i, r in enumerate(df.to_dict("records")):
        rows.append({"id": i, "amount": float(pd.to_numeric(r.get("harga"), errors="coerce") or 0),
                     "category": str(r.get("kategori")), "item": r.get("item"),
                     "struk": r.get("struk"), "date": r.get("tanggal")})
    return rows


def cari_anomali(df: pd.DataFrame) -> pd.DataFrame:
    """Item bernominal tidak biasa. Butuh minimal 10 item bernilai > 0 (aturan modul kakak kelas)."""
    hasil = detect_anomalies(ke_transaksi(df))
    kolom = ["item", "kategori", "harga", "alasan"]
    if not hasil:
        return pd.DataFrame(columns=kolom)
    out = pd.DataFrame([{"item": h.get("item"), "kategori": h.get("category"),
                         "harga": int(h["amount"]), "alasan": h.get("anomaly_reason")} for h in hasil])
    return out.sort_values("harga", ascending=False).reset_index(drop=True)[kolom]


def budget_kating(df: pd.DataFrame, penghasilan: float) -> dict:
    """analyze_budget milik kakak kelas. Perawatan diri, rumah tangga, dan elektronik dihitung 'belanja'
    (keinginan), sesuai tabel mereka. Pilihan jenis per item tidak ikut dihitung."""
    tx = ke_transaksi(df)
    for t in tx:
        t["category"] = KE_KATING.get(t["category"], "lainnya")
    return analyze_budget(tx, penghasilan)
