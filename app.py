"""Smart Struk: foto struk -> OCR -> kategori pengeluaran.
Jalankan:  streamlit run app.py"""
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from receipt_utils import group_lines, parse_items, parse_manual_text

st.set_page_config(page_title="Smart Struk", page_icon="🧾", layout="wide")


@st.cache_resource
def load_model(path):
    return joblib.load(path)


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
    results = load_ocr().readtext(np.array(image))
    return group_lines(results)


def classify(items, model, threshold):
    names = [r["item"] for r in items]
    proba = model.predict_proba(names)
    classes = model.classes_
    rows = []
    for r, p in zip(items, proba):
        k = int(np.argmax(p))
        rows.append({
            "item": r["item"],
            "kategori": classes[k],
            "harga": int(r["harga"]),
            "keyakinan": round(float(p[k]), 2),
            "cek": "✅" if p[k] >= threshold else "⚠️ kurang yakin",
        })
    return pd.DataFrame(rows, columns=["item", "kategori", "harga", "keyakinan", "cek"])


def show_result(items, model, threshold, key):
    if not items:
        st.warning("Tidak ada item yang terdeteksi. Tambahkan item manual di tabel di bawah, "
                   "atau coba foto yang lebih jelas.")
        items = []
    base_key = f"df_{key}"
    if base_key not in st.session_state:
        st.session_state[base_key] = classify(items, model, threshold) if items else \
            pd.DataFrame(columns=["item", "kategori", "harga", "keyakinan", "cek"])
    st.subheader("Hasil (bisa kamu koreksi)")
    st.caption("Ubah kategori lewat dropdown, edit nama atau harga, atau tambah dan hapus baris.")
    edited = st.data_editor(
        st.session_state[base_key],
        key=f"editor_{key}",
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "item": st.column_config.TextColumn("Item"),
            "kategori": st.column_config.SelectboxColumn("Kategori", options=list(model.classes_)),
            "harga": st.column_config.NumberColumn("Harga (Rp)", min_value=0, step=500, format="%d"),
            "keyakinan": st.column_config.NumberColumn("Keyakinan", disabled=True),
            "cek": st.column_config.TextColumn("Status", disabled=True),
        },
    )
    final = edited.dropna(subset=["item"]).copy()
    final = final[final["item"].astype(str).str.strip() != ""]
    if final.empty:
        return
    # baris baru tanpa kategori diprediksi otomatis
    miss = final["kategori"].isna() | (final["kategori"] == "")
    if miss.any():
        final.loc[miss, "kategori"] = model.predict(final.loc[miss, "item"].astype(str).str.lower())
    final["harga"] = pd.to_numeric(final["harga"], errors="coerce").fillna(0)

    use_rp = final["harga"].sum() > 0
    summary = (final.groupby("kategori")["harga"].sum() if use_rp
               else final.groupby("kategori").size())
    top = summary.idxmax()
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Kategori utama struk", top)
        if use_rp:
            st.metric("Total item (Rp)", f"{int(final['harga'].sum()):,}".replace(",", "."))
        low = (final["keyakinan"] < threshold).sum() if "keyakinan" in final else 0
        if low:
            st.info(f"{low} item model kurang yakin. Cek kategorinya ya.")
    with c2:
        st.caption("Pengeluaran per kategori" + (" (Rp)" if use_rp else " (jumlah item)"))
        st.bar_chart(summary)
    st.download_button(
        "Unduh hasil koreksi (CSV)",
        final[["item", "kategori"]].rename(columns={"item": "item_name", "kategori": "label"})
            .to_csv(index=False).encode("utf-8"),
        file_name="hasil_koreksi.csv", mime="text/csv",
        help="Format sama dengan set_uji_struk_asli.csv, bisa langsung ditambahkan ke set uji.",
    )


# ------------------------------ UI ------------------------------
st.title("🧾 Smart Struk")
st.write("Masukkan foto struk, sistem membaca itemnya lalu menebak kategori pengeluaran.")

with st.sidebar:
    st.header("Pengaturan")
    model_path = st.text_input("File model", "model_baseline.joblib")
    threshold = st.slider("Batas keyakinan", 0.3, 0.9, 0.5, 0.05,
                          help="Item di bawah angka ini diberi tanda ⚠️")
    show_raw = st.checkbox("Tampilkan teks mentah OCR", value=False)

if not os.path.exists(model_path):
    st.error(f"File model '{model_path}' tidak ditemukan. Taruh model_baseline.joblib "
             "di folder yang sama dengan app.py.")
    st.stop()
model = load_model(model_path)

tab_foto, tab_manual = st.tabs(["📷 Foto struk", "⌨️ Ketik manual"])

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
            st.info("Belum ada contoh. Taruh foto struk di folder 'samples' (di samping app.py).")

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
            lines = st.session_state[ocr_key]
            items = parse_items(lines)
            if show_raw or not items:
                st.text_area("Teks mentah OCR (untuk pengecekan)", "\n".join(lines), height=220)
            show_result(items, model, threshold, key)

with tab_manual:
    st.write("Satu baris satu item. Harga di akhir boleh ditulis (contoh: `es teh manis 5.000`).")
    teks = st.text_area("Daftar item", "nasi goreng 25.000\nes teh manis 5.000\nsabun cair 12.000", height=150)
    if st.button("Prediksi", key="btn_manual"):
        st.session_state["manual_items"] = parse_manual_text(teks)
        st.session_state["manual_n"] = st.session_state.get("manual_n", 0) + 1
        st.session_state.pop(f"df_manual_{st.session_state['manual_n']}", None)
    if "manual_items" in st.session_state:
        show_result(st.session_state["manual_items"], model, threshold,
                    f"manual_{st.session_state['manual_n']}")
