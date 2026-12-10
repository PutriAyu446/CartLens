"""CartLens: foto struk -> OCR -> kategori -> jenis (kebutuhan/keinginan) -> ringkasan 50/30/20 + anomali.
Jalankan:  streamlit run app.py"""
import os
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import modeling
from budget_utils import BATAS, JENIS_OPTIONS, hitung_ringkasan, lengkapi_tabel, rp
from insight_utils import budget_kating, cari_anomali
from receipt_utils import footer_start, group_lines, normalize_lines, parse_items, parse_manual_text

st.set_page_config(page_title="CartLens", page_icon="🧾", layout="wide")
KOLOM = ["item", "kategori", "jenis", "harga", "keyakinan", "cek"]
MODE_AWAL = os.environ.get("CARTLENS_MODE", modeling.MODE_DEFAULT)


class _Prediktor:
    """Pembungkus kecil supaya lengkapi_tabel() bisa memprediksi kategori baris baru."""
    def __init__(self, bundle):
        self.bundle = bundle

    def predict(self, names):
        return modeling.prediksi(self.bundle, list(names))["kategori"].to_numpy()


@st.cache_resource(show_spinner="Menyiapkan model (pertama kali beberapa detik)...")
def load_bundle(mode):
    return modeling.muat_atau_latih(mode=mode)


@st.cache_resource(show_spinner="Menyiapkan OCR (pertama kali agak lama)...")
def load_ocr():
    import easyocr
    return easyocr.Reader(["id", "en"], gpu=False)


def read_receipt(image: Image.Image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    scale = min(1800 / max(w, h), 2.5)  # perbesar foto kecil, kecilkan foto raksasa
    if abs(scale - 1) > 0.05:
        image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    raw = load_ocr().readtext(np.array(image))
    return group_lines(raw), raw


def classify(items, bundle, ambang):
    pr = modeling.prediksi(bundle, [r["item"] for r in items], ambang)
    rows = []
    for r, (kat, yakin, tebak, dialih) in zip(items, pr[["kategori", "keyakinan", "tebakan_model", "dialihkan"]]
                                               .itertuples(index=False)):
        if dialih:
            cek = f"↪ dialihkan ke lainnya (tebakan: {tebak})"
        elif bundle["mode"] == "kelas" and yakin < ambang:
            cek = "⚠️ kurang yakin"
        else:
            cek = "✅"
        rows.append({"item": r["item"], "kategori": kat, "jenis": "ikut kategori",
                     "harga": int(r["harga"]), "keyakinan": float(yakin), "cek": cek})
    return pd.DataFrame(rows, columns=KOLOM)


def show_result(items, bundle, ambang, key):
    if not items:
        st.warning("Tidak ada item yang terdeteksi. Tambahkan item manual di tabel di bawah, "
                   "atau coba foto yang lebih jelas.")
    base_key = f"df_{key}"
    if base_key not in st.session_state:
        st.session_state[base_key] = classify(items, bundle, ambang) if items else pd.DataFrame(columns=KOLOM)
    st.subheader("Hasil (bisa kamu koreksi)")
    st.caption("Ubah kategori atau jenis lewat dropdown, edit nama atau harga, atau tambah dan hapus baris. "
               "Jenis “ikut kategori” artinya jenisnya mengikuti kategori (mis. hiburan = keinginan).")
    edited = st.data_editor(
        st.session_state[base_key], key=f"editor_{key}", num_rows="dynamic", use_container_width=True,
        column_config={
            "item": st.column_config.TextColumn("Item"),
            "kategori": st.column_config.SelectboxColumn("Kategori", options=bundle["kategori"]),
            "jenis": st.column_config.SelectboxColumn("Jenis", options=JENIS_OPTIONS, default="ikut kategori"),
            "harga": st.column_config.NumberColumn("Harga (Rp)", min_value=0, step=500, format="%d"),
            "keyakinan": st.column_config.NumberColumn("Keyakinan", disabled=True),
            "cek": st.column_config.TextColumn("Status", disabled=True),
        },
    )
    final = lengkapi_tabel(edited, _Prediktor(bundle))
    if final.empty:
        return
    use_rp = final["harga"].sum() > 0
    summary = final.groupby("kategori")["harga"].sum() if use_rp else final.groupby("kategori").size()
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Kategori utama struk", summary.idxmax())
        if use_rp:
            st.metric("Total item", rp(final["harga"].sum()))
            pj = final.groupby("jenis_pakai")["harga"].sum()
            st.caption("Kebutuhan " + rp(pj.get("kebutuhan", 0)) + " · Keinginan " + rp(pj.get("keinginan", 0))
                       + " · Belum ditentukan " + rp(pj.get("belum ditentukan", 0)))
    with c2:
        st.caption("Pengeluaran per kategori" + (" (Rp)" if use_rp else " (jumlah item)"))
        st.bar_chart(summary)

    t1, t2, t3 = st.columns(3)
    with t1:
        tgl = st.date_input("Tanggal struk", value=date.today(), key=f"tgl_{key}")
        if st.button("Simpan ke ringkasan bulanan", key=f"save_{key}", type="primary"):
            riw = st.session_state.setdefault("riwayat", {})
            riw[key] = final[["item", "kategori", "jenis", "harga"]].assign(
                struk=str(key)[:40], tanggal=tgl.isoformat())
            st.success("Tersimpan. Lihat di tab “Ringkasan bulanan”. Menyimpan ulang struk yang sama menggantinya.")
    with t2:
        st.download_button(
            "Unduh hasil koreksi (CSV)",
            final[["item", "kategori"]].rename(columns={"item": "item_name", "kategori": "label"})
                .to_csv(index=False).encode("utf-8"),
            file_name="hasil_koreksi.csv", mime="text/csv",
            key=f"dl_{key}",
            help="Format sama dengan data/labeled_9kat_final.csv, bisa ditambahkan ke data latih.")


def _tampil_budget_item(data, penghasilan):
    r = hitung_ringkasan(data, float(penghasilan))
    for a in r["alerts"]:
        getattr(st, a["level"])(a["text"])
    if r["persen"] is not None:
        cols = st.columns(3)
        info = [("Kebutuhan", r["kebutuhan"], r["persen"]["kebutuhan"], f"batas {BATAS['kebutuhan']}%", BATAS["kebutuhan"]),
                ("Keinginan", r["keinginan"], r["persen"]["keinginan"], f"batas {BATAS['keinginan']}%", BATAS["keinginan"]),
                ("Sisa uang", max(r["sisa"], 0), r["persen"]["nabung"], f"target min. {BATAS['nabung']}%", BATAS["nabung"])]
        for col, (nama, nilai, pct, ket, batas) in zip(cols, info):
            with col:
                st.metric(nama, rp(nilai), f"{pct:.0f}% dari penghasilan ({ket})", delta_color="off")
                st.progress(float(min(max(pct / batas, 0.0), 1.0)))
        st.caption("“Sisa uang” = penghasilan dikurangi pengeluaran yang tercatat. Angkanya baru mendekati tabungan "
                   "sungguhan kalau semua pengeluaran bulan itu sudah tersimpan.")
    st.bar_chart(pd.Series({"Kebutuhan": r["kebutuhan"], "Keinginan": r["keinginan"],
                            "Belum ditentukan": r["belum"], "Sisa uang": max(r["sisa"], 0)}))


def _tampil_budget_kating(data, penghasilan):
    r = budget_kating(data, float(penghasilan))
    if not r["bucket_totals"]:
        st.info("Isi penghasilan bulanan dulu.")
        return
    cols = st.columns(3)
    for col, b in zip(cols, ["kebutuhan", "keinginan", "tabungan"]):
        with col:
            nilai = r["tabungan"] if b == "tabungan" else r["bucket_totals"].get(b, 0)
            st.metric(b.capitalize(), rp(nilai), f"{r['actual_ratio'].get(b, 0) * 100:.0f}% dari penghasilan "
                      f"(ideal {r['ideal_ratio'][b] * 100:.0f}%)", delta_color="off")
    for kalimat in r["recommendations"]:
        st.info(kalimat)
    st.caption("Metode ini menghitung per kategori (belanja = keinginan), tanpa pilihan jenis per item.")


def tab_ringkasan():
    st.subheader("Ringkasan bulanan (aturan 50/30/20)")
    with st.expander("Cara membacanya (singkat)", expanded=False):
        st.markdown(
            "- **Kebutuhan** (maks. 50% dari penghasilan), **Keinginan** (maks. 30%), **Nabung** (min. 20%).\n"
            "- Persentase dihitung dari **penghasilan**, bukan dari total pengeluaran.\n"
            "- Ini patokan umum, bukan aturan pasti. Kalau jenis item menurutmu salah, ubah di tabel koreksi sebelum disimpan.")

    up = st.file_uploader("Muat riwayat dari CSV (opsional)", type="csv", key="up_riwayat")
    if up is not None and up.name not in st.session_state.setdefault("riwayat_dimuat", []):
        try:
            d = pd.read_csv(up)
            if {"item", "kategori", "jenis", "harga"} <= set(d.columns):
                if "struk" not in d:
                    d["struk"] = "dimuat"
                if "tanggal" not in d:
                    d["tanggal"] = date.today().isoformat()
                st.session_state.setdefault("riwayat", {})[f"dimuat_{up.name}"] = \
                    d[["item", "kategori", "jenis", "harga", "struk", "tanggal"]]
                st.session_state["riwayat_dimuat"].append(up.name)
            else:
                st.error("Kolom CSV harus: item, kategori, jenis, harga (struk dan tanggal opsional).")
        except Exception as e:  # noqa: BLE001
            st.error(f"CSV tidak bisa dibaca: {e}")

    riw = st.session_state.get("riwayat", {})
    if not riw:
        st.info("Belum ada struk yang disimpan. Proses satu struk di tab “Foto struk” atau “Ketik manual”, "
                "lalu klik “Simpan ke ringkasan bulanan”.")
        return
    semua = pd.concat(riw.values(), ignore_index=True)
    semua["tanggal"] = semua["tanggal"].fillna(date.today().isoformat()).astype(str)
    semua["harga"] = pd.to_numeric(semua["harga"], errors="coerce").fillna(0)

    bulan = sorted(semua["tanggal"].str[:7].unique())
    c1, c2, c3 = st.columns(3)
    with c1:
        pilih = st.selectbox("Bulan", bulan, index=len(bulan) - 1)
    with c2:
        penghasilan = st.number_input("Penghasilan bulanan (Rp)", min_value=0, step=100000, key="penghasilan",
                                      help="Uang yang kamu terima per bulan. Dasar persentase.")
    with c3:
        metode = st.radio("Metode hitung", ["Per item (disarankan)", "Per kategori (modul kakak kelas)"])
    data_bulan = semua[semua["tanggal"].str.startswith(pilih)]

    if metode.startswith("Per item"):
        _tampil_budget_item(data_bulan, penghasilan)
    else:
        _tampil_budget_kating(data_bulan, penghasilan)

    st.subheader("Transaksi tidak biasa")
    n_valid = int((semua["harga"] > 0).sum())
    if n_valid < 10:
        st.info(f"Deteksi anomali butuh minimal 10 item bernominal. Saat ini baru {n_valid} item tersimpan.")
    else:
        an = cari_anomali(semua)
        if an.empty:
            st.success("Tidak ada nominal yang mencolok dibanding pola pengeluaranmu.")
        else:
            st.warning(f"{len(an)} item bernominal jauh di atas biasanya. Periksa apakah benar.")
            st.dataframe(an, use_container_width=True)

    st.caption("Rincian item yang tersimpan (semua bulan)")
    tampil = semua.copy()
    tampil["harga"] = tampil["harga"].astype(int)
    st.dataframe(tampil[["tanggal", "struk", "item", "kategori", "jenis", "harga"]], use_container_width=True)
    d1, d2 = st.columns(2)
    with d1:
        st.download_button("Unduh riwayat (CSV)", tampil.to_csv(index=False).encode("utf-8"),
                           file_name="riwayat_pengeluaran.csv", mime="text/csv",
                           help="Riwayat hilang kalau halaman dimuat ulang. Unduh dulu, muat lagi lewat tombol di atas.")
    with d2:
        if st.button("Kosongkan riwayat"):
            st.session_state["riwayat"] = {}
            st.session_state["riwayat_dimuat"] = []
            st.rerun()


# ------------------------------ UI ------------------------------
st.title("🧾 CartLens")
st.write("Masukkan foto struk. Sistem membaca itemnya, menebak kategori, lalu menghitung kebutuhan, keinginan, dan sisa uang.")

with st.sidebar:
    st.header("Pengaturan")
    mode = st.radio("Mode model", ["cadangan", "kelas"], index=0 if MODE_AWAL == "cadangan" else 1,
                    format_func=lambda m: {"cadangan": "lainnya = cadangan saat ragu",
                                           "kelas": "lainnya dilatih sebagai kategori"}[m])
    ambang = st.slider("Ambang keyakinan", 0.1, 0.9, float(modeling.AMBANG_DEFAULT), 0.05,
                       help="Mode cadangan: di bawah ambang → dialihkan ke lainnya. Mode kelas: di bawah ambang → ⚠️.")
    show_raw = st.checkbox("🐞 Debug OCR (teks lengkap)", value=False,
                           help="Tampilkan semua teks hasil OCR: baris gabungan dan tiap deteksi mentah beserta confidence. Matikan kalau tidak dipakai.")

try:
    bundle = load_bundle(mode)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

tab_foto, tab_manual, tab_ring = st.tabs(["📷 Foto struk", "⌨️ Ketik manual", "📊 Ringkasan bulanan"])

with tab_foto:
    sumber = st.radio("Sumber gambar", ["Upload file", "Kamera", "Contoh struk"], horizontal=True)
    image, key = None, None
    if sumber == "Upload file":
        up = st.file_uploader("Pilih foto struk", type=["png", "jpg", "jpeg", "webp"])
        if up:
            image, key = Image.open(up), f"up_{up.name}_{up.size}"
    elif sumber == "Kamera":
        cam = st.camera_input("Foto struk")
        if cam:
            image, key = Image.open(cam), f"cam_{cam.size}_{hash(cam.getvalue())}"
    else:
        files = sorted(f for f in os.listdir("samples")
                       if f.lower().endswith((".png", ".jpg", ".jpeg"))) if os.path.isdir("samples") else []
        if files:
            pilih = st.selectbox("Pilih contoh", files)
            image, key = Image.open(os.path.join("samples", pilih)), f"sample_{pilih}"
        else:
            st.info("Belum ada contoh. Taruh foto struk di folder 'samples'.")

    if image is not None:
        col_img, col_res = st.columns([1, 2])
        with col_img:
            st.image(image, caption="Struk", use_container_width=True)
        with col_res:
            ocr_key = f"lines_{key}"
            if ocr_key not in st.session_state:
                try:
                    with st.spinner("Membaca struk..."):
                        st.session_state[ocr_key] = read_receipt(image)
                except ImportError:
                    st.error("EasyOCR belum terpasang. Jalankan: pip install easyocr")
                    st.stop()
            lines, raw = st.session_state[ocr_key]
            lines = normalize_lines(lines)  # rapikan salah baca OCR umum sebelum diparse
            items = parse_items(lines)
            if show_raw:
                with st.expander("🐞 Debug OCR", expanded=True):
                    cut = footer_start(lines)
                    st.caption(f"{len(raw)} deteksi → {len(lines)} baris. "
                               + (f"Footer terdeteksi mulai baris #{cut}, baris itu dan setelahnya diabaikan."
                                  if cut is not None else "Footer tidak terdeteksi, semua baris dipakai."))
                    st.text_area("Teks lengkap (baris gabungan, setelah dirapikan)",
                                 "\n".join(f"{i:>3}{' ✂' if i == cut else '  '} {t}" for i, t in enumerate(lines)),
                                 height=260)
                    st.dataframe(pd.DataFrame(
                        [{"teks": t, "conf": round(float(c), 3), "x": int(b[0][0]), "y": int(b[0][1])}
                         for b, t, c in raw]), use_container_width=True)
            elif not items:
                st.text_area("Teks mentah OCR (untuk pengecekan)", "\n".join(lines), height=220)
            show_result(items, bundle, ambang, f"{key}_{mode}")

with tab_manual:
    st.write("Satu baris satu item. Harga di akhir boleh ditulis (contoh: `es teh manis 5.000`).")
    teks = st.text_area("Daftar item", "nasi goreng 25.000\nes teh manis 5.000\nsabun cair 12.000", height=150)
    if st.button("Prediksi", key="btn_manual"):
        st.session_state["manual_items"] = parse_manual_text(teks)
        st.session_state["manual_n"] = st.session_state.get("manual_n", 0) + 1
    if "manual_items" in st.session_state:
        show_result(st.session_state["manual_items"], bundle, ambang,
                    f"manual_{st.session_state['manual_n']}_{mode}")

with tab_ring:
    tab_ringkasan()
