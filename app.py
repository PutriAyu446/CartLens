"""CartLens: foto struk -> OCR -> kategori -> jenis (kebutuhan/keinginan) -> ringkasan 50/30/20 + anomali.
Jalankan:  streamlit run app.py"""
import os
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import modeling
from budget_utils import BATAS, JENIS_OPTIONS, default_jenis, hitung_ringkasan, lengkapi_tabel, rp
from insight_utils import budget_kating, cari_anomali
from receipt_utils import footer_start, group_lines, normalize_lines, parse_items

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
        rows.append({"item": r["item"], "kategori": kat, "jenis": default_jenis(kat),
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
    st.caption("Ubah kategori atau jenis (kebutuhan/keinginan) lewat dropdown, edit nama atau harga, atau tambah dan hapus baris.")
    edited = st.data_editor(
        st.session_state[base_key], key=f"editor_{key}", num_rows="dynamic", use_container_width=True,
        column_config={
            "item": st.column_config.TextColumn("Item"),
            "kategori": st.column_config.SelectboxColumn("Kategori", options=bundle["kategori"]),
            "jenis": st.column_config.SelectboxColumn("Jenis", options=JENIS_OPTIONS,
                                                      help="Pilih kebutuhan atau keinginan."),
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


def _tampil_pola_kebiasaan(data_bulan, bulan_label):
    st.subheader("Deteksi Pola Kebiasaan (Frekuensi vs. Nominal)")
    if data_bulan.empty:
        st.info(f"Belum ada data item untuk bulan {bulan_label}.")
        return
    df = data_bulan.copy()
    df["item_norm"] = df["item"].astype(str).str.strip().str.lower()
    df = df[df["item_norm"] != ""]
    if df.empty:
        st.info(f"Belum ada data item untuk bulan {bulan_label}.")
        return
    pola = (
        df.groupby("item_norm", as_index=False)
        .agg(
            item=("item", "first"),
            kategori=("kategori", "first"),
            frekuensi=("item_norm", "count"),
            total_akumulasi=("harga", "sum"),
            rata_nominal=("harga", "mean"),
        )
        .sort_values(["frekuensi", "total_akumulasi"], ascending=[False, False])
        .reset_index(drop=True)
    )
    top = pola.iloc[0]
    if top["frekuensi"] >= 2:
        st.warning(
            f"Kebiasaan paling sering di **{bulan_label}**: **{top['item']}** "
            f"({int(top['frekuensi'])}x transaksi) dengan total akumulasi **{rp(top['total_akumulasi'])}** "
            f"(rata-rata {rp(top['rata_nominal'])}/item)."
        )
    else:
        st.info(f"Belum ada item berulang di bulan {bulan_label} (frekuensi tertinggi masih 1x).")

    med_frek = max(2.0, float(pola["frekuensi"].median()))
    med_nom = float(pola["rata_nominal"].median())

    def _klasifikasi_pola(row):
        sering = row["frekuensi"] >= med_frek
        besar = row["rata_nominal"] >= med_nom
        if sering and besar:
            return "Sering & Besar"
        if sering and not besar:
            return "Sering tapi Kecil"
        if not sering and besar:
            return "Jarang tapi Besar"
        return "Jarang & Kecil"

    pola["pola"] = pola.apply(_klasifikasi_pola, axis=1)

    try:
        import altair as alt
        scatter = (
            alt.Chart(pola)
            .mark_circle(size=90)
            .encode(
                x=alt.X("frekuensi:Q", title="Frekuensi Pembelian (x)"),
                y=alt.Y("rata_nominal:Q", title="Rata-rata Nominal (Rp)"),
                color=alt.Color("pola:N", title="Pola Kebiasaan"),
                tooltip=[
                    "item",
                    "kategori",
                    "pola",
                    "frekuensi",
                    alt.Tooltip("rata_nominal:Q", format=",.0f", title="Rata-rata (Rp)"),
                    alt.Tooltip("total_akumulasi:Q", format=",.0f", title="Total (Rp)"),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(scatter, use_container_width=True)
    except Exception:  # noqa: BLE001
        st.scatter_chart(pola, x="frekuensi", y="rata_nominal", color="pola")

    tampil = pola.head(10)[["item", "kategori", "pola", "frekuensi", "rata_nominal", "total_akumulasi"]].copy()
    tampil["rata_nominal"] = tampil["rata_nominal"].round(0).astype(int)
    tampil["total_akumulasi"] = tampil["total_akumulasi"].round(0).astype(int)
    tampil.columns = ["Item", "Kategori", "Pola", "Frekuensi", "Rata-rata Nominal (Rp)", "Total Akumulasi (Rp)"]
    st.dataframe(tampil, use_container_width=True, hide_index=True)


def _get_riwayat_df():
    riw = st.session_state.get("riwayat", {})
    if not riw:
        return pd.DataFrame(), []
    semua = pd.concat(riw.values(), ignore_index=True)
    semua["tanggal"] = semua["tanggal"].fillna(date.today().isoformat()).astype(str)
    semua["harga"] = pd.to_numeric(semua["harga"], errors="coerce").fillna(0)
    bulan = sorted(semua["tanggal"].str[:7].unique())
    return semua, bulan


def tab_manual_struk(bundle, ambang):
    st.subheader("Struk Interaktif (Isi Manual)")
    c1, c2 = st.columns(2)
    with c1:
        toko = st.text_input("Nama toko / merchant", value="Minimarket", key="man_toko")
    with c2:
        tgl = st.date_input("Tanggal transaksi", value=date.today(), key="man_tgl")

    st.caption("Tambahkan atau edit item belanja dan harganya di tabel bawah:")
    default_rows = pd.DataFrame([
        {"item": "nasi goreng", "harga": 25000},
        {"item": "es teh manis", "harga": 5000},
        {"item": "sabun cair", "harga": 12000},
    ])
    edited_input = st.data_editor(
        default_rows,
        num_rows="dynamic",
        use_container_width=True,
        key="man_editor",
        column_config={
            "item": st.column_config.TextColumn("Nama Item", required=True),
            "harga": st.column_config.NumberColumn("Harga (Rp)", min_value=0, step=500, format="%d"),
        },
    )

    valid = edited_input.dropna(subset=["item"]).copy()
    valid["item"] = valid["item"].astype(str).str.strip()
    valid = valid[valid["item"] != ""]
    if valid.empty:
        st.info("Masukkan minimal 1 item untuk diprediksi dan disimpan.")
        return

    valid["harga"] = pd.to_numeric(valid["harga"], errors="coerce").fillna(0)
    pred = modeling.predict(valid["item"].tolist(), bundle, ambang=ambang)
    pred["harga"] = valid["harga"].values
    pred["jenis"] = [jenis_pakai(k) for k in pred["kategori"]]

    st.caption("Hasil prediksi kategori (bisa dikoreksi sebelum disimpan):")
    final_man = st.data_editor(
        pred[["item", "kategori", "jenis", "harga"]],
        use_container_width=True,
        hide_index=True,
        key="man_pred_editor",
        column_config={
            "kategori": st.column_config.SelectboxColumn("kategori", options=modeling.KATEGORI),
            "jenis": st.column_config.SelectboxColumn("jenis", options=JENIS_OPTIONS),
            "harga": st.column_config.NumberColumn("harga", min_value=0, step=500, format="%d"),
        },
    )

    if st.button("Simpan ke riwayat bulanan", key="save_manual_struk", type="primary"):
        riw = st.session_state.setdefault("riwayat", {})
        struk_label = f"{toko.strip() or 'Manual'} ({tgl.isoformat()})"
        simpan_key = f"manual_{struk_label}_{len(riw)}"
        riw[simpan_key] = final_man[["item", "kategori", "jenis", "harga"]].assign(
            struk=struk_label[:40], tanggal=tgl.isoformat()
        )
        st.success(f"Struk **{struk_label}** tersimpan ke riwayat! Cek tab **History Bulanan** atau **Insight**.")
def tab_history_bulanan():
    st.subheader("History Bulanan")
    semua, bulan = _get_riwayat_df()
    if semua.empty:
        st.info("Belum ada transaksi tersimpan. Tambahkan struk di tab **Struk Interaktif** atau **Upload Struk**.")
        return

    pilih = st.selectbox("Pilih Bulan", bulan, index=len(bulan) - 1, key="hist_bulan")
    data_bulan = semua[semua["tanggal"].str.startswith(pilih)].copy()
    if data_bulan.empty:
        st.info(f"Tidak ada data untuk bulan {pilih}.")
        return

    total_keluar = float(data_bulan["harga"].sum())
    jml_item = len(data_bulan)
    rata_item = total_keluar / jml_item if jml_item else 0.0
    kat_sum = (
        data_bulan.groupby("kategori", as_index=False)["harga"]
        .sum()
        .sort_values("harga", ascending=False)
        .reset_index(drop=True)
    )
    top_kat = kat_sum.iloc[0]["kategori"] if not kat_sum.empty else "-"
    top_kat_val = float(kat_sum.iloc[0]["harga"]) if not kat_sum.empty else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Pengeluaran", rp(total_keluar))
    m2.metric("Jumlah Item", f"{jml_item} item")
    m3.metric("Rata-rata / Item", rp(rata_item))
    m4.metric("Kategori Terbesar", top_kat, rp(top_kat_val), delta_color="off")

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Proporsi Pengeluaran per Kategori (Pie Chart)")
        try:
            import altair as alt
            pie = (
                alt.Chart(kat_sum)
                .mark_arc(innerRadius=35)
                .encode(
                    theta=alt.Theta(field="harga", type="quantitative"),
                    color=alt.Color(field="kategori", type="nominal", legend=alt.Legend(title="Kategori")),
                    tooltip=["kategori", alt.Tooltip("harga:Q", format=",.0f", title="Total (Rp)")],
                )
                .properties(height=280)
            )
            st.altair_chart(pie, use_container_width=True)
        except Exception:  # noqa: BLE001
            st.dataframe(kat_sum, use_container_width=True, hide_index=True)
    with c2:
        st.caption("Total Pengeluaran per Kategori (Bar Chart)")
        st.bar_chart(kat_sum.set_index("kategori")["harga"])

    st.divider()
    st.caption("Drill-down Rincian Item per Kategori")
    kat_opts = ["Semua kategori"] + kat_sum["kategori"].tolist()
    pilih_kat = st.selectbox("Pilih kategori untuk melihat rincian item", kat_opts, key="hist_kat_filter")
    detail = data_bulan if pilih_kat == "Semua kategori" else data_bulan[data_bulan["kategori"] == pilih_kat]
    tampil = detail[["tanggal", "struk", "item", "kategori", "jenis", "harga"]].copy()
    tampil["harga"] = tampil["harga"].astype(int)
    st.dataframe(tampil, use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Unduh riwayat (CSV)",
            semua.to_csv(index=False).encode("utf-8"),
            file_name="riwayat_pengeluaran.csv",
            mime="text/csv",
            key="dl_hist_csv",
        )
    with d2:
        if st.button("Kosongkan riwayat", key="btn_clear_hist"):
            st.session_state["riwayat"] = {}
            st.rerun()


def tab_insight():
    st.subheader("Insight & Aturan 50/30/20")
    with st.expander("Cara membacanya (singkat)", expanded=False):
        st.markdown(
            "- **Kebutuhan** (maks. 50% dari penghasilan), **Keinginan** (maks. 30%), **Nabung** (min. 20%).\n"
            "- Persentase dihitung dari **penghasilan**, bukan dari total pengeluaran.\n"
            "- Ini patokan umum, bukan aturan pasti. Kalau jenis item menurutmu salah, ubah di tabel koreksi sebelum disimpan."
        )

    semua, bulan = _get_riwayat_df()
    if semua.empty:
        st.info("Belum ada transaksi tersimpan. Tambahkan struk di tab **Struk Interaktif** atau **Upload Struk**.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        pilih = st.selectbox("Bulan", bulan, index=len(bulan) - 1, key="ins_bulan")
    with c2:
        penghasilan = st.number_input(
            "Penghasilan bulanan (Rp)",
            min_value=0,
            step=100000,
            key="penghasilan",
            help="Uang yang kamu terima per bulan. Dasar persentase.",
        )
    with c3:
        metode = st.radio("Metode hitung", ["Per item (disarankan)", "Per kategori (modul kakak kelas)"], key="ins_metode")
    data_bulan = semua[semua["tanggal"].str.startswith(pilih)]

    if metode.startswith("Per item"):
        _tampil_budget_item(data_bulan, penghasilan)
    else:
        _tampil_budget_kating(data_bulan, penghasilan)

    _tampil_pola_kebiasaan(data_bulan, pilih)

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


# ------------------------------ UI ------------------------------
st.title("🧾 CartLens")
st.write("Masukkan foto struk. Sistem membaca itemnya, menebak kategori, lalu menghitung kebutuhan, keinginan, dan sisa uang.")

st.session_state.setdefault("cfg_mode", "cadangan" if MODE_AWAL == "cadangan" else "kelas")
st.session_state.setdefault("cfg_ambang", float(modeling.AMBANG_DEFAULT))
st.session_state.setdefault("cfg_show_raw", False)

with st.sidebar:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] [data-testid="stPopover"] {
            position: fixed;
            bottom: 1rem;
            left: 1rem;
            z-index: 999;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.popover("⚙️", help="Pengaturan"):
        st.caption("Pengaturan")
        st.radio(
            "Mode model",
            ["cadangan", "kelas"],
            key="cfg_mode",
            format_func=lambda m: {
                "cadangan": "lainnya = cadangan saat ragu",
                "kelas": "lainnya dilatih sebagai kategori",
            }[m],
        )
        st.slider(
            "Ambang keyakinan",
            0.1,
            0.9,
            step=0.05,
            key="cfg_ambang",
            help="Mode cadangan: di bawah ambang → dialihkan ke lainnya. Mode kelas: di bawah ambang → ⚠️.",
        )
        st.checkbox(
            "🐞 Debug OCR (teks lengkap)",
            key="cfg_show_raw",
            help="Tampilkan semua teks hasil OCR: baris gabungan dan tiap deteksi mentah beserta confidence. Matikan kalau tidak dipakai.",
        )

mode = st.session_state["cfg_mode"]
ambang = st.session_state["cfg_ambang"]
show_raw = st.session_state["cfg_show_raw"]

try:
    bundle = load_bundle(mode)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

tab_manual, tab_foto, tab_hist, tab_ins = st.tabs([
    "🧾 Struk Interaktif",
    "📷 Upload Struk",
    "📅 History Bulanan",
    "💡 Insight",
])

with tab_manual:
    tab_manual_struk(bundle, ambang)

with tab_foto:
    sumber = st.radio("Sumber gambar", ["Upload file", "Kamera"], horizontal=True)
    image, key = None, None
    if sumber == "Upload file":
        up = st.file_uploader("Pilih foto struk", type=["png", "jpg", "jpeg", "webp"])
        if up:
            image, key = Image.open(up), f"up_{up.name}_{up.size}"
    elif sumber == "Kamera":
        cam = st.camera_input("Foto struk")
        if cam:
            image, key = Image.open(cam), f"cam_{cam.size}_{hash(cam.getvalue())}"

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

with tab_hist:
    tab_history_bulanan()

with tab_ins:
    tab_insight()
