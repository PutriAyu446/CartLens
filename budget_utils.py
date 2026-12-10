"""Aturan jenis (kebutuhan/keinginan) dan hitungan 50/30/20.
Murni pandas/python, tidak butuh streamlit, jadi mudah diuji."""
import pandas as pd

# Pilihan di kolom "jenis" pada tabel koreksi
JENIS_OPTIONS = ["ikut kategori", "kebutuhan", "keinginan"]

# Jenis bawaan tiap kategori. Nama lama (makanan, minuman, belanja) dan baru
# (makan/minuman, perawatan diri, lainnya) sama-sama didukung.
# Kategori yang tidak ada di daftar -> "belum ditentukan".
JENIS_BAWAAN = {
    "makanan": "kebutuhan",
    "minuman": "kebutuhan",
    "makan/minuman": "kebutuhan",
    "kesehatan": "kebutuhan",
    "transportasi": "kebutuhan",
    "perawatan diri": "kebutuhan",
    "hiburan": "keinginan",
    "rumah tangga": "kebutuhan",
    "pendidikan": "kebutuhan",
    "elektronik & gadget": "keinginan",
    "pakaian": "keinginan",
    "barang pribadi": "keinginan",
    "makanan_minuman": "kebutuhan",
    "perawatan_diri": "kebutuhan",
    "rumah_tangga": "kebutuhan",
    "elektronik_gadget": "keinginan",
    "tagihan": "kebutuhan",
    "belanja": "belum ditentukan",
    "lainnya": "belum ditentukan",
}

# Batas aturan 50/30/20 (persen dari penghasilan)
BATAS = {"kebutuhan": 50, "keinginan": 30, "nabung": 20}


def rp(x) -> str:
    return "Rp" + f"{int(round(float(x))):,}".replace(",", ".")


def jenis_bawaan(kategori) -> str:
    return JENIS_BAWAAN.get(str(kategori).strip().lower(), "belum ditentukan")


def jenis_pakai(kategori, jenis) -> str:
    """Jenis yang dipakai di hitungan: pilihan pengguna, atau ikut bawaan kategori."""
    j = str(jenis).strip().lower()
    if j in ("kebutuhan", "keinginan"):
        return j
    return jenis_bawaan(kategori)


def lengkapi_tabel(edited: pd.DataFrame, model) -> pd.DataFrame:
    """Rapikan tabel hasil koreksi: isi kategori yang kosong (baris baru) dengan
    prediksi model, isi jenis yang kosong, dan hitung kolom jenis_pakai."""
    final = edited.dropna(subset=["item"]).copy()
    final = final[final["item"].astype(str).str.strip() != ""]
    if final.empty:
        return final
    miss = final["kategori"].isna() | (final["kategori"].astype(str) == "")
    if miss.any():
        final.loc[miss, "kategori"] = model.predict(final.loc[miss, "item"].astype(str).str.lower())
    if "jenis" not in final:
        final["jenis"] = "ikut kategori"
    final["jenis"] = final["jenis"].fillna("ikut kategori").replace("", "ikut kategori")
    final["harga"] = pd.to_numeric(final["harga"], errors="coerce").fillna(0)
    final["jenis_pakai"] = [jenis_pakai(k, j) for k, j in zip(final["kategori"], final["jenis"])]
    return final


def hitung_ringkasan(df: pd.DataFrame, penghasilan: float) -> dict:
    """df berisi kolom kategori, jenis, harga. Mengembalikan total, persen, dan alert."""
    d = df.copy()
    d["harga"] = pd.to_numeric(d["harga"], errors="coerce").fillna(0)
    d["jenis_pakai"] = [jenis_pakai(k, j) for k, j in zip(d["kategori"], d["jenis"])]
    keb = float(d.loc[d["jenis_pakai"] == "kebutuhan", "harga"].sum())
    kei = float(d.loc[d["jenis_pakai"] == "keinginan", "harga"].sum())
    bel = float(d.loc[d["jenis_pakai"] == "belum ditentukan", "harga"].sum())
    total = keb + kei + bel
    sisa = penghasilan - total
    res = {"kebutuhan": keb, "keinginan": kei, "belum": bel, "total": total,
           "sisa": sisa, "penghasilan": penghasilan, "persen": None, "alerts": []}
    if penghasilan <= 0:
        res["alerts"].append({"level": "info",
                              "text": "Isi penghasilan bulanan dulu supaya persentase dan peringatan bisa dihitung."})
        return res
    p = {"kebutuhan": keb / penghasilan * 100, "keinginan": kei / penghasilan * 100,
         "nabung": sisa / penghasilan * 100}
    res["persen"] = p
    a = res["alerts"]
    if total > penghasilan:
        a.append({"level": "error",
                  "text": f"Pengeluaran ({rp(total)}) sudah melebihi penghasilan ({rp(penghasilan)})."})
    if p["keinginan"] > BATAS["keinginan"]:
        lebih = kei - penghasilan * BATAS["keinginan"] / 100
        a.append({"level": "error",
                  "text": f"Keinginan sudah {p['keinginan']:.0f}% dari penghasilan (batas {BATAS['keinginan']}%). "
                          f"Lebihnya sekitar {rp(lebih)}."})
    if p["kebutuhan"] > BATAS["kebutuhan"]:
        lebih = keb - penghasilan * BATAS["kebutuhan"] / 100
        a.append({"level": "warning",
                  "text": f"Kebutuhan sudah {p['kebutuhan']:.0f}% dari penghasilan (batas {BATAS['kebutuhan']}%). "
                          f"Lebihnya sekitar {rp(lebih)}."})
    if p["nabung"] < BATAS["nabung"] and total <= penghasilan:
        kurang = penghasilan * BATAS["nabung"] / 100 - sisa
        a.append({"level": "warning",
                  "text": f"Sisa uang baru {p['nabung']:.0f}% dari penghasilan (target minimal {BATAS['nabung']}%). "
                          f"Kurang sekitar {rp(kurang)}."})
    if bel > 0:
        a.append({"level": "info",
                  "text": f"{rp(bel)} belum ditentukan jenisnya (kebutuhan atau keinginan). "
                          "Pilih jenisnya di tabel koreksi supaya hitungan lebih tepat."})
    if not any(x["level"] in ("error", "warning") for x in a):
        a.append({"level": "success", "text": "Semua masih dalam batas 50/30/20."})
    return res
