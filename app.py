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
from supabase_utils import clear_riwayat, load_riwayat, save_struk
KOLOM = ["item", "kategori", "jenis", "harga", "keyakinan", "cek"]
MODE_AWAL = os.environ.get("CARTLENS_MODE", modeling.MODE_DEFAULT)
KATEGORI_LABEL = {
    "makanan_minuman": "Makanan & Minuman",
    "transportasi": "Transportasi",
    "tagihan": "Tagihan",
    "hiburan": "Hiburan",
    "perawatan_diri": "Perawatan Diri (Skincare)",
    "kesehatan": "Kesehatan",
    "elektronik_gadget": "Elektronik & Gadget",
    "rumah_tangga": "Rumah Tangga",
    "lainnya": "Lainnya",
}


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
    st.subheader("Hasil Pemindaian dan Klasifikasi Kategori")
    st.caption("Kategori dan jenis dapat dikoreksi jika perlu. Item bisa ditambah atau dihapus.")

    df_src = st.session_state[base_key].copy()
    rows_edited = []
    del_idx = None
    KATEGORI_LABEL = {
        "makanan_minuman": "Makanan & Minuman",
        "transportasi": "Transportasi",
        "tagihan": "Tagihan",
        "hiburan": "Hiburan",
        "perawatan_diri": "Perawatan Diri (Skincare)",
        "kesehatan": "Kesehatan",
        "elektronik_gadget": "Elektronik & Gadget",
        "rumah_tangga": "Rumah Tangga",
        "lainnya": "Lainnya",
    }
    kat_opts = [k for k in KATEGORI_LABEL if k in bundle["kategori"]] + [
        k for k in bundle["kategori"] if k not in KATEGORI_LABEL
    ]

    for idx, row in df_src.iterrows():
        with st.container(border=True):
            r1, r2, r3 = st.columns([2.2, 1.3, 0.45], vertical_alignment="bottom")
            with r1:
                nama_val = st.text_input("Item", value=str(row.get("item", "")), key=f"it_{key}_{idx}")
            with r2:
                harga_val = st.number_input(
                    "Harga (Rp)", min_value=0, step=500, value=int(row.get("harga", 0) or 0), key=f"hg_{key}_{idx}"
                )
            with r3:
                if st.button("🗑️", key=f"del_{key}_{idx}", help="Hapus item"):
                    del_idx = idx

            c_kat, c_jen = st.columns(2)
            with c_kat:
                cur_kat = str(row.get("kategori", kat_opts[0]))
                kat_idx = kat_opts.index(cur_kat) if cur_kat in kat_opts else 0
                kat_val = st.selectbox(
                    "Kategori",
                    options=kat_opts,
                    index=kat_idx,
                    format_func=lambda k: KATEGORI_LABEL.get(k, k),
                    key=f"kt_{key}_{idx}",
                )
            with c_jen:
                cur_jen = str(row.get("jenis", JENIS_OPTIONS[0]))
                jen_idx = JENIS_OPTIONS.index(cur_jen) if cur_jen in JENIS_OPTIONS else 0
                jen_val = st.selectbox(
                    "Jenis",
                    options=JENIS_OPTIONS,
                    index=jen_idx,
                    format_func=lambda j: j.capitalize(),
                    key=f"jn_{key}_{idx}",
                )

        rows_edited.append({
            "item": nama_val,
            "kategori": kat_val,
            "jenis": jen_val,
            "harga": harga_val,
            "keyakinan": float(row.get("keyakinan", 1.0) or 1.0),
            "cek": str(row.get("cek", "✅")),
        })

    if del_idx is not None:
        st.session_state[base_key] = df_src.drop(index=del_idx).reset_index(drop=True)
        st.rerun()

    if st.button("➕ Tambah item", key=f"add_{key}"):
        new_row = pd.DataFrame([{
            "item": "",
            "kategori": kat_opts[0],
            "jenis": JENIS_OPTIONS[0],
            "harga": 0,
            "keyakinan": 1.0,
            "cek": "✅",
        }])
        st.session_state[base_key] = pd.concat([pd.DataFrame(rows_edited), new_row], ignore_index=True)
        st.rerun()

    edited = pd.DataFrame(rows_edited, columns=KOLOM)
    final = lengkapi_tabel(edited, _Prediktor(bundle))
    if final.empty:
        return
    use_rp = final["harga"].sum() > 0
    pj = final.groupby("jenis_pakai")["harga"].sum() if use_rp else final.groupby("jenis_pakai").size()

    m1, m2, m3 = st.columns(3)
    m1.metric("Total belanja", rp(final["harga"].sum()) if use_rp else f"{len(final)} item")
    m2.metric("Kebutuhan", rp(pj.get("kebutuhan", 0)) if use_rp else f"{int(pj.get('kebutuhan', 0))} item")
    m3.metric("Keinginan", rp(pj.get("keinginan", 0)) if use_rp else f"{int(pj.get('keinginan', 0))} item")

    t1, t2 = st.columns([1.2, 1.8], vertical_alignment="bottom")
    with t1:
        tgl = st.date_input("Tanggal struk", value=date.today(), key=f"tgl_{key}")
    with t2:
        simpan_klik = st.button("Simpan ke History", key=f"save_{key}", type="primary", use_container_width=True)

    if simpan_klik:
        riw = st.session_state.setdefault("riwayat", {})
        riw[key] = final[["item", "kategori", "jenis", "harga"]].assign(
            struk=str(key)[:40], tanggal=tgl.isoformat()
        )
        save_struk(key, riw[key])
        st.success("Tersimpan. Lihat di menu **History Bulanan** atau **Insight** di sidebar. Menyimpan ulang struk yang sama menggantinya.")


def _tampil_budget_item(data, penghasilan):
    r = hitung_ringkasan(data, float(penghasilan))
    for a in r["alerts"]:
        getattr(st, a["level"])(a["text"])
    if r["persen"] is not None:
        cols = st.columns(3)
        info = [("Kebutuhan", r["kebutuhan"], r["persen"]["kebutuhan"], f"batas {BATAS['kebutuhan']}%", BATAS["kebutuhan"]),
                ("Keinginan", r["keinginan"], r["persen"]["keinginan"], f"batas {BATAS['keinginan']}%", BATAS["keinginan"]),
                ("Tabungan (Sisa uang)", max(r["sisa"], 0), r["persen"]["nabung"], f"target min. {BATAS['nabung']}%", BATAS["nabung"])]
        for col, (nama, nilai, pct, ket, batas) in zip(cols, info):
            with col:
                st.metric(nama, rp(nilai), f"{pct:.0f}% dari penghasilan ({ket})", delta_color="off")
                st.progress(float(min(max(pct / batas, 0.0), 1.0)))
        st.caption("“Sisa uang” = penghasilan dikurangi pengeluaran yang tercatat. Angkanya baru mendekati tabungan "
                   "sungguhan kalau semua pengeluaran bulan itu sudah tersimpan.")
    st.bar_chart(pd.Series({"Kebutuhan": r["kebutuhan"], "Keinginan": r["keinginan"],
                            "Tabungan (Sisa uang)": max(r["sisa"], 0)}))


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

    pola["kategori"] = pola["kategori"].map(lambda k: KATEGORI_LABEL.get(k, k))
    pola["pola"] = pola.apply(_klasifikasi_pola, axis=1)

    try:
        import altair as alt
        scatter = (
            alt.Chart(pola)
            .mark_circle(size=90)
            .encode(
                x=alt.X(
                    "frekuensi:Q",
                    title="Frekuensi Pembelian (x)",
                    axis=alt.Axis(tickMinStep=1, format="d"),
                ),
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

    for _, r in pola.head(10).iterrows():
        with st.container(border=True):
            c_nama, c_frek, c_rata, c_tot = st.columns([2.2, 0.8, 1.2, 1.2], vertical_alignment="center")
            with c_nama:
                st.markdown(f"**{r['item']}**")
                st.caption(f"{r['kategori']} · {r['pola']}")
            with c_frek:
                st.caption("Frekuensi")
                st.markdown(f"**{int(r['frekuensi'])}x**")
            with c_rata:
                st.caption("Rata-rata")
                st.markdown(f"**{rp(r['rata_nominal'])}**")
            with c_tot:
                st.caption("Total")
                st.markdown(f"**{rp(r['total_akumulasi'])}**")


def _get_riwayat_df():
    riw = st.session_state.get("riwayat", {})
    if not riw:
        return pd.DataFrame(), []
    semua = pd.concat(riw.values(), ignore_index=True)
    semua["tanggal"] = semua["tanggal"].fillna(date.today().isoformat()).astype(str)
    semua["harga"] = pd.to_numeric(semua["harga"], errors="coerce").fillna(0)
    bulan = sorted(semua["tanggal"].str[:7].unique())
    return semua, bulan


def page_history_bulanan():
    st.title("📅 History Bulanan")
    semua, bulan = _get_riwayat_df()
    if semua.empty:
        st.info("Belum ada transaksi tersimpan. Tambahkan struk di menu **Upload Struk** atau **CartLens Struk**.")
        return
    #untuk format lebelnya lebih rapi    
    kategori_label = {
        "makanan_minuman": "Makanan & Minuman",
        "transportasi": "Transportasi",
        "tagihan": "Tagihan",
        "hiburan": "Hiburan",
        "perawatan_diri": "Perawatan Diri (Skincare)",
        "kesehatan": "Kesehatan",
        "elektronik_gadget": "Elektronik & Gadget",
        "rumah_tangga": "Rumah Tangga",
        "lainnya": "Lainnya",
    }

    def _fmt_kat(kat: str) -> str:
        k = str(kat).strip()
        return kategori_label.get(k, k.replace("_", " ").title())

    pilih = st.selectbox("Pilih Bulan", bulan, index=len(bulan) - 1, key="hist_bulan")
    data_bulan = semua[semua["tanggal"].str.startswith(pilih)].copy()
    if data_bulan.empty:
        st.info(f"Tidak ada data untuk bulan {pilih}.")
        return
    
    data_bulan["kategori_label"] = data_bulan["kategori"].apply(_fmt_kat)

    total_keluar = float(data_bulan["harga"].sum())
    jml_item = len(data_bulan)
    rata_item = total_keluar / jml_item if jml_item else 0.0
    kat_sum = (
        data_bulan.groupby(["kategori", "kategori_label"], as_index=False)["harga"]
        .sum()
        .sort_values("harga", ascending=False)
        .reset_index(drop=True)
    )
    top_kat = kat_sum.iloc[0]["kategori_label"] if not kat_sum.empty else "-"
    top_kat_val = float(kat_sum.iloc[0]["harga"]) if not kat_sum.empty else 0.0
    
    # Agar semua nama kategori (termasuk yang panjang) tampil utuh dan turun baris otomatis
    st.markdown(
        """
        <style>
        /* Aturan font: Judul = Syne, Sub-judul = Tenor Sans, Isi = Poppins */
        html, body, p, label, input, textarea, button,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"],
        [data-testid="stWidgetLabel"],
        [data-testid="stDataFrame"] {
            font-family: 'Poppins', sans-serif !important;
        }

        /* Pertahankan font ikon bawaan Streamlit agar tidak berubah jadi teks */
        [data-testid="stIconMaterial"],
        [translate="no"] {
            font-family: 'Material Symbols Rounded', sans-serif !important;
        }

        h1, h1 span, [data-testid="stHeadingWithActionElements"] h1 {
            font-family: 'Syne', sans-serif !important;
            font-weight: 700 !important;
        }

        h2, h2 span, h3, h3 span,
        [data-testid="stHeadingWithActionElements"] h2,
        [data-testid="stHeadingWithActionElements"] h3,
        .cl-sub {
            font-family: 'Tenor Sans', sans-serif !important;
            letter-spacing: 0.02em !important;
        }
        
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div {
            font-size: 1.45rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: break-word !important;
            line-height: 1.25 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4 = st.columns([1, 0.8, 1, 1.5])
    m1.metric("Total Pengeluaran", rp(total_keluar))
    m2.metric("Jumlah Item", f"{jml_item} item")
    m3.metric("Rata-rata / Item", rp(rata_item))
    m4.metric("Kategori Terbesar", top_kat, rp(top_kat_val), delta_color="off")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<p class="cl-sub" style="font-size:1.15rem; margin-bottom:0.25rem;">Proporsi Pengeluaran per Kategori</p>', unsafe_allow_html=True)
        try:
            import altair as alt
            pie = (
                alt.Chart(kat_sum)
                .mark_arc(innerRadius=35)
                .encode(
                    theta=alt.Theta(field="harga", type="quantitative"),
                    color=alt.Color(field="kategori_label", type="nominal", legend=alt.Legend(title="Kategori", labelLimit=0)),
                    tooltip=["kategori_label:N", alt.Tooltip("harga:Q", format=",.0f", title="Total (Rp)")],
                )
                .properties(height=290)
                .configure_legend(labelFont="Poppins", titleFont="Poppins")
            )
            st.altair_chart(pie, use_container_width=True)
        except Exception:  # noqa: BLE001
            st.dataframe(kat_sum[["kategori_label", "harga"]], use_container_width=True, hide_index=True)
    with c2:
        st.markdown('<p class="cl-sub" style="font-size:1.15rem; margin-bottom:0.25rem;">Total Pengeluaran per Kategori</p>', unsafe_allow_html=True)
        try:
            import altair as alt
            bar = (
                alt.Chart(kat_sum)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48)
                .encode(
                    x=alt.X(
                        "kategori_label:N",
                        sort="-y",
                        title="Kategori",
                        axis=alt.Axis(labelAngle=0, labelLimit=0),
                    ),
                    y=alt.Y("harga:Q", title="Total (Rp)"),
                    color=alt.Color("kategori_label:N", legend=None),
                    tooltip=[
                        alt.Tooltip("kategori_label:N", title="Kategori"),
                        alt.Tooltip("harga:Q", format=",.0f", title="Total (Rp)"),
                    ],
                )
                .properties(height=290)
                .configure_axis(labelFont="Poppins", titleFont="Poppins")
            )
            st.altair_chart(bar, use_container_width=True)
        except Exception:  # noqa: BLE001
            st.bar_chart(kat_sum.set_index("kategori_label")["harga"])

    st.divider()
    st.subheader("Drill-down Rincian Item per Kategori")
    kat_opts = ["Semua kategori"] + kat_sum["kategori"].tolist()
    pilih_kat = st.selectbox(
        "Pilih kategori untuk melihat rincian item",
        kat_opts,
        format_func=lambda k: k if k == "Semua kategori" else _fmt_kat(k),
        key="hist_kat_filter",
    )
    detail = data_bulan if pilih_kat == "Semua kategori" else data_bulan[data_bulan["kategori"] == pilih_kat]
    tampil = detail[["tanggal", "struk", "item", "kategori_label", "jenis", "harga"]].copy()
    tampil["harga"] = tampil["harga"].astype(int)
    tampil.columns = ["Tanggal", "Struk", "Item", "Kategori", "Jenis", "Harga (Rp)"]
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
            clear_riwayat()
            st.rerun()


def page_insight():
    st.title("💡 Insight Keuangan & Pola Belanja")
    with st.expander("Cara membacanya (singkat)", expanded=False):
        st.markdown(
            "- **Kebutuhan** (maks. 50% dari penghasilan), **Keinginan** (maks. 30%), **Nabung** (min. 20%).\n"
            "- Persentase dihitung dari **penghasilan**, bukan dari total pengeluaran."
        )

    semua, bulan = _get_riwayat_df()
    if semua.empty:
        st.info("Belum ada transaksi tersimpan. Tambahkan struk di menu **Upload Struk** atau **CartLens Struk**.")
        return

    c1, c2 = st.columns(2)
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
    data_bulan = semua[semua["tanggal"].str.startswith(pilih)]

    _tampil_budget_item(data_bulan, penghasilan)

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


def page_upload_struk():
    st.markdown(
        """
        <style>
        /* Header Upload Struk */
        .cl-upload-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.5rem;
            padding: 1.25rem 1.75rem;
            margin-bottom: 1.25rem;
            background: linear-gradient(135deg, #f8fbff 0%, #eef5ff 100%);
            border: 1px solid #e2ecfb;
            border-radius: 20px;
            box-shadow: 0 4px 20px rgba(37, 99, 235, 0.05);
        }
        .cl-upload-header-left {
            display: flex;
            align-items: center;
            gap: 1.25rem;
            flex: 1;
            min-width: 0;
        }
        .cl-upload-icon-box {
            flex-shrink: 0;
            width: 72px;
            height: 72px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .cl-upload-title {
            font-family: 'Syne', sans-serif !important;
            font-size: clamp(1.45rem, 2.5vw, 2rem);
            font-weight: 800;
            line-height: 1.2;
            color: #0f172a;
            margin: 0 0 0.35rem 0;
        }
        .cl-upload-title span {
            color: #2563eb;
        }
        .cl-upload-desc {
            font-family: 'Poppins', sans-serif;
            font-size: 0.92rem;
            color: #64748b;
            margin: 0;
            line-height: 1.5;
        }
        .cl-upload-header-right {
            flex-shrink: 0;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        @media (max-width: 768px) {
            .cl-upload-header {
                flex-direction: column;
                align-items: flex-start;
                padding: 1.1rem 1.2rem;
            }
            .cl-upload-header-right {
                display: none;
            }
        }

        /* Card utama & tab */
        .cl-section-title {
            font-family: 'Syne', sans-serif !important;
            font-size: 1.15rem;
            font-weight: 700;
            color: #0f172a;
            margin: 0 0 0.75rem 0;
        }
        .cl-info-bar {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-family: 'Poppins', sans-serif;
            font-size: 0.82rem;
            color: #64748b;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.6rem 0.9rem;
            margin-top: 0.75rem;
        }
        .cl-cam-prompt {
            text-align: center;
            padding: 0.85rem 1rem 0.4rem 1rem;
            background: #f0f6ff;
            border-radius: 14px 14px 0 0;
            border: 1px solid #dbeafe;
            border-bottom: none;
        }
        .cl-cam-prompt-title {
            font-family: 'Poppins', sans-serif;
            font-weight: 600;
            font-size: 0.98rem;
            color: #0f172a;
            margin: 0;
        }
        .cl-cam-prompt-sub {
            font-family: 'Poppins', sans-serif;
            font-size: 0.82rem;
            color: #64748b;
            margin: 0.15rem 0 0 0;
        }

        /* Tab pill buttons */
        div[data-testid="stHorizontalBlock"]:has(button[kind="primary"]),
        div[data-testid="stHorizontalBlock"]:has(button[kind="secondary"]) {
            gap: 0.6rem !important;
        }
        button[kind="primary"] {
            background-color: #eff6ff !important;
            color: #2563eb !important;
            border: 1.5px solid #bfdbfe !important;
            border-radius: 999px !important;
            font-family: 'Poppins', sans-serif !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            padding: 0.4rem 1.1rem !important;
            box-shadow: none !important;
            transition: all 0.2s ease !important;
        }
        button[kind="primary"]:hover,
        button[kind="primary"]:focus,
        button[kind="primary"]:active {
            background-color: #dbeafe !important;
            color: #1d4ed8 !important;
            border-color: #93c5fd !important;
            box-shadow: none !important;
        }
        button[kind="secondary"] {
            background-color: #f1f5f9 !important;
            color: #475569 !important;
            border: 1.5px solid transparent !important;
            border-radius: 999px !important;
            font-family: 'Poppins', sans-serif !important;
            font-weight: 500 !important;
            font-size: 0.88rem !important;
            padding: 0.4rem 1.1rem !important;
            box-shadow: none !important;
            transition: all 0.2s ease !important;
        }
        button[kind="secondary"]:hover,
        button[kind="secondary"]:focus,
        button[kind="secondary"]:active {
            background-color: #e2e8f0 !important;
            color: #1e293b !important;
            border-color: #cbd5e1 !important;
            box-shadow: none !important;
        }

        /* Styling File Uploader Dropzone - Vertical Centered */
        [data-testid="stFileUploaderDropzone"] {
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            min-height: 200px !important;
            border: 2px dashed #93c5fd !important;
            border-radius: 18px !important;
            background-color: #f8fbff !important;
            padding: 2rem 1.5rem !important;
            gap: 0.75rem !important;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #2563eb !important;
            background-color: #eff6ff !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] {
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            margin: 0 !important;
            gap: 0.4rem !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] svg {
            width: 56px !important;
            height: 56px !important;
            color: #2563eb !important;
            fill: #2563eb !important;
            margin: 0 auto 0.25rem auto !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] > div {
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] span:first-child {
            font-size: 0 !important;
            line-height: 0 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] span:first-child::after {
            content: "Drag & drop struk di sini";
            font-family: 'Poppins', sans-serif !important;
            font-size: 1rem !important;
            font-weight: 600 !important;
            color: #0f172a !important;
            line-height: 1.4 !important;
            display: block;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] small {
            font-size: 0 !important;
            line-height: 0 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] small::after {
            content: "atau klik untuk memilih file";
            font-family: 'Poppins', sans-serif !important;
            font-size: 0.85rem !important;
            font-weight: 400 !important;
            color: #64748b !important;
            line-height: 1.4 !important;
            display: block;
            margin-top: 0.15rem;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #2563eb !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 999px !important;
            padding: 0.55rem 1.5rem !important;
            margin-top: 0.35rem !important;
            font-size: 0 !important;
            line-height: 0 !important;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.25) !important;
            transition: background-color 0.2s ease, transform 0.1s ease !important;
        }
        [data-testid="stFileUploaderDropzone"] button::after {
            content: "↑  Pilih File";
            font-family: 'Poppins', sans-serif !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            color: #ffffff !important;
            line-height: 1.4 !important;
        }
        [data-testid="stFileUploaderDropzone"]:has([data-testid="stFileUploaderFile"]) > button {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background-color: #1d4ed8 !important;
        }

        /* Styling Camera Input */
        [data-testid="stCameraInput"] > div {
            border-radius: 0 0 14px 14px !important;
            border: 1px solid #dbeafe !important;
            border-top: none !important;
            background-color: #f0f6ff !important;
            padding: 0.75rem !important;
        }
        [data-testid="stCameraInput"] button {
            background-color: #2563eb !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 999px !important;
            font-family: 'Poppins', sans-serif !important;
            font-weight: 500 !important;
        }
        [data-testid="stCameraInput"] button:hover {
            background-color: #1d4ed8 !important;
        }
        </style>

        <div class="cl-upload-header">
            <div class="cl-upload-header-left">
                <div class="cl-upload-icon-box">
                    <svg width="68" height="68" viewBox="0 0 72 72" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M12 20V14C12 12.8954 12.8954 12 14 12H20" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>
                        <path d="M52 12H58C59.1046 12 60 12.8954 60 14V20" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>
                        <path d="M12 52V58C12 59.1046 12.8954 60 14 60H20" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>
                        <path d="M52 60H58C59.1046 60 60 59.1046 60 58V52" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>
                        <rect x="22" y="18" width="28" height="36" rx="4" fill="#3B82F6"/>
                        <rect x="27" y="25" width="18" height="3" rx="1.5" fill="#DBEAFE"/>
                        <rect x="27" y="32" width="14" height="3" rx="1.5" fill="#DBEAFE"/>
                        <rect x="27" y="39" width="16" height="3" rx="1.5" fill="#DBEAFE"/>
                        <rect x="27" y="46" width="10" height="3" rx="1.5" fill="#93C5FD"/>
                    </svg>
                </div>
                <div>
                    <h1 class="cl-upload-title">Upload Struk <span>Belanjamu</span></h1>
                    <p class="cl-upload-desc">Yuk, unggah struk belanja untuk melihat ringkasan pengeluaranmu dengan lebih mudah!</p>
                </div>
            </div>
            <div class="cl-upload-header-right">
                <svg width="132" height="96" viewBox="0 0 132 96" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <rect x="30" y="8" width="66" height="80" rx="6" transform="rotate(5 30 8)" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>
                    <text x="41" y="26" transform="rotate(5 41 26)" fill="#334155" font-family="Poppins, sans-serif" font-size="7.5" font-weight="700" letter-spacing="0.5">SUPERMARKET</text>
                    <rect x="38" y="34" width="30" height="3.5" rx="1.75" transform="rotate(5 38 34)" fill="#CBD5E1"/>
                    <rect x="76" y="37" width="12" height="3.5" rx="1.75" transform="rotate(5 76 37)" fill="#CBD5E1"/>
                    <rect x="37" y="43" width="24" height="3.5" rx="1.75" transform="rotate(5 37 43)" fill="#CBD5E1"/>
                    <rect x="75" y="46" width="12" height="3.5" rx="1.75" transform="rotate(5 75 46)" fill="#CBD5E1"/>
                    <rect x="36" y="52" width="28" height="3.5" rx="1.75" transform="rotate(5 36 52)" fill="#CBD5E1"/>
                    <rect x="74" y="55" width="12" height="3.5" rx="1.75" transform="rotate(5 74 55)" fill="#CBD5E1"/>
                    <rect x="35" y="61" width="20" height="3.5" rx="1.75" transform="rotate(5 35 61)" fill="#94A3B8"/>
                    <rect x="73" y="64" width="12" height="3.5" rx="1.75" transform="rotate(5 73 64)" fill="#94A3B8"/>
                    <path d="M18 22V14C18 12.8954 18.8954 12 20 12H28" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M18 72V80C18 81.1046 18.8954 82 20 82H28" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M100 82H108C109.105 82 110 81.1046 110 80V72" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M114 26L121 20" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M117 34L126 33" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M115 42L123 46" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>
                </svg>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mode = st.session_state["cfg_mode"]
    ambang = st.session_state["cfg_ambang"]
    show_raw = st.session_state["cfg_show_raw"]

    try:
        bundle = load_bundle(mode)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    st.session_state.setdefault("upload_tab", "upload")

    with st.container(border=True):
        st.markdown('<p class="cl-section-title">Pilih Foto Struk</p>', unsafe_allow_html=True)

        tab_col1, tab_col2, _ = st.columns([1.35, 1.2, 4.5])
        with tab_col1:
            if st.button(
                "☁️ Upload File",
                key="tab_btn_upload",
                type="primary" if st.session_state["upload_tab"] == "upload" else "secondary",
                use_container_width=True,
            ):
                st.session_state["upload_tab"] = "upload"
                st.rerun()
        with tab_col2:
            if st.button(
                "📷 Kamera",
                key="tab_btn_kamera",
                type="primary" if st.session_state["upload_tab"] == "kamera" else "secondary",
                use_container_width=True,
            ):
                st.session_state["upload_tab"] = "kamera"
                st.rerun()

        image, key = None, None
        max_bytes = 20 * 1024 * 1024

        if st.session_state["upload_tab"] == "upload":
            up = st.file_uploader(
                "Drag & drop struk di sini atau klik untuk memilih file",
                type=["png", "jpg", "jpeg", "webp"],
                key="struk_file_uploader",
                label_visibility="collapsed",
            )
            st.markdown(
                '<div class="cl-info-bar">ℹ️ <span>Format yang didukung: <b>PNG, JPG, WEBP</b> • Ukuran maksimal: <b>20MB</b></span></div>',
                unsafe_allow_html=True,
            )
            if up is not None:
                ext = up.name.rsplit(".", 1)[-1].lower() if "." in up.name else ""
                if ext not in {"png", "jpg", "jpeg", "webp"}:
                    st.error("Format file tidak didukung. Gunakan PNG, JPG, JPEG, atau WEBP.")
                elif up.size > max_bytes:
                    st.error(f"Ukuran file ({up.size / (1024 * 1024):.1f} MB) melebihi batas maksimal 20MB.")
                else:
                    try:
                        image = Image.open(up)
                        key = f"up_{up.name}_{up.size}"
                    except Exception:
                        st.error("File gambar tidak dapat dibaca. Pastikan file tidak rusak.")

        elif st.session_state["upload_tab"] == "kamera":
            st.markdown(
                """
                <div class="cl-cam-prompt">
                    <p class="cl-cam-prompt-title">Arahkan kamera ke struk belanja</p>
                    <p class="cl-cam-prompt-sub">Pastikan seluruh struk terlihat dengan jelas</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            cam = st.camera_input(
                "Foto struk",
                key="struk_camera_input",
                label_visibility="collapsed",
            )
            st.markdown(
                '<div class="cl-info-bar">ℹ️ <span>Pastikan pencahayaan cukup dan gambar tidak blur untuk hasil terbaik.</span></div>',
                unsafe_allow_html=True,
            )
            if cam is not None:
                try:
                    image = Image.open(cam)
                    key = f"cam_{cam.size}_{hash(cam.getvalue())}"
                except Exception:
                    st.error("Hasil foto kamera tidak dapat dibaca. Silakan ambil ulang.")

    if image is not None:
        st.divider()
        col_img, col_res = st.columns([1, 2.3])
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


# ------------------------------ UI ------------------------------
st.session_state.setdefault("cfg_mode", "cadangan" if MODE_AWAL == "cadangan" else "kelas")
st.session_state.setdefault("cfg_ambang", float(modeling.AMBANG_DEFAULT))
st.session_state.setdefault("cfg_show_raw", False)
if "riwayat_synced" not in st.session_state:
    st.session_state.setdefault("riwayat", {}).update(load_riwayat())
    st.session_state["riwayat_synced"] = True

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Syne:wght@600;700;800&family=Tenor+Sans&display=swap');
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    h1, .cl-judul {
        font-family: 'Syne', sans-serif !important;
    }
    h2, h3, .cl-sub {
        font-family: 'Tenor Sans', sans-serif !important;
    }
    [data-testid="stSidebarNav"] a span {
        font-family: 'Poppins', sans-serif;
        font-size: 0.95rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.01em;
    }
    .st-key-settings_popover {
        position: fixed;
        bottom: 1rem;
        left: 1rem;
        width: fit-content !important;
        z-index: 999999;
    }
    .st-key-settings_popover > div {
        width: fit-content !important;
    }
    .st-key-settings_popover button {
        width: auto !important;
        min-width: 0 !important;
        padding: 0.35rem 0.55rem !important;
        border-radius: 0.5rem !important;
    }
    .st-key-settings_popover button svg {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.popover("⚙️", help="Pengaturan", key="settings_popover"):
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

pg = st.navigation([
    st.Page("pages/1_CartLens_Struk.py", title="CartLens Struk", icon="🧾", default=True),
    st.Page(page_upload_struk, title="Upload Struk", icon="📷"),
    st.Page(page_insight, title="Insight", icon="💡"),
    st.Page(page_history_bulanan, title="History Bulanan", icon="📅"),
])
pg.run()
