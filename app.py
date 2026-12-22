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
from supabase_utils import clear_riwayat, load_penghasilan, load_riwayat, save_penghasilan, save_struk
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
    import gc
    image = ImageOps.exif_transpose(image).convert("RGB")
    w, h = image.size
    scale = min(1280 / max(w, h), 2.0)  # hemat RAM di cloud sambil menjaga teks terbaca
    if abs(scale - 1) > 0.05:
        image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    raw = load_ocr().readtext(np.array(image), detail=1, paragraph=False)
    gc.collect()
    return ocr_utils.group_lines(raw), raw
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
    if st.session_state.get("upload_stage") != "result":
        st.subheader("Hasil Pemindaian dan Klasifikasi Kategori", anchor=False)
        st.caption("Kategori dan jenis dapat dikoreksi jika perlu. Item bisa ditambah atau dihapus.")

    df_src = st.session_state[base_key].copy()
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; justify-content:space-between; background:#fdf8ee; border:1px solid #e6d8c3; border-radius:12px 12px 0 0; padding:0.65rem 1rem; margin-bottom:0.5rem;">
            <span style="font-family:'Syne',sans-serif; font-weight:700; font-size:1rem; color:#642c33;">Item Belanja</span>
            <span style="background:#f6ecdb; color:#642c33; font-family:'Poppins',sans-serif; font-size:0.78rem; font-weight:600; padding:0.2rem 0.65rem; border-radius:999px;">{len(df_src)} item</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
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

    st.markdown('<p style="font-family:\'Syne\',sans-serif; font-weight:700; font-size:1rem; color:#642c33; margin:1rem 0 0.5rem 0;">Ringkasan Pengeluaran</p>', unsafe_allow_html=True)
    tot_str = rp(final["harga"].sum()) if use_rp else f"{len(final)} item"
    keb_str = rp(pj.get("kebutuhan", 0)) if use_rp else f"{int(pj.get('kebutuhan', 0))} item"
    kei_str = rp(pj.get("keinginan", 0)) if use_rp else f"{int(pj.get('keinginan', 0))} item"

    st.markdown(
        f"""
        <div style="display:flex; flex-wrap:wrap; gap:0.75rem; width:100%;">
            <div style="flex:1 1 auto; min-width:fit-content; background:#fdf8ee; border:1px solid #e6d8c3; border-radius:14px; padding:0.9rem 1rem;">
                <div style="font-family:'Poppins',sans-serif; font-size:0.8rem; color:#6b574b; margin-bottom:0.25rem; white-space:nowrap;">💳 Total Belanja</div>
                <div style="font-family:'Syne',sans-serif; font-size:1.35rem; font-weight:800; color:#642c33; white-space:nowrap;">{tot_str}</div>
            </div>
            <div style="flex:1 1 auto; min-width:fit-content; background:#DCFCE7; border:1px solid #BBF7D0; border-radius:14px; padding:0.9rem 1rem;">
                <div style="font-family:'Poppins',sans-serif; font-size:0.8rem; color:#166534; margin-bottom:0.25rem; white-space:nowrap;">✅ Kebutuhan</div>
                <div style="font-family:'Syne',sans-serif; font-size:1.35rem; font-weight:800; color:#166534; white-space:nowrap;">{keb_str}</div>
            </div>
            <div style="flex:1 1 auto; min-width:fit-content; background:#fdf8ee; border:1px solid #e6d8c3; border-radius:14px; padding:0.9rem 1rem;">
                <div style="font-family:'Poppins',sans-serif; font-size:0.8rem; color:#6b574b; margin-bottom:0.25rem; white-space:nowrap;">⭐ Keinginan</div>
                <div style="font-family:'Syne',sans-serif; font-size:1.35rem; font-weight:800; color:#9f6569; white-space:nowrap;">{kei_str}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<hr style="border:none; border-top:1px solid #e6d8c3; margin:1rem 0 0.75rem 0;">', unsafe_allow_html=True)
    t1, t2 = st.columns([1.15, 1.85], vertical_alignment="bottom")
    with t1:
        tgl = st.date_input("Tanggal Struk", value=date.today(), key=f"tgl_{key}")
    with t2:
        st.markdown(
            """
            <style>
            div[data-testid="stButton"] button[kind="primary"]:has(p:contains("Simpan ke History")),
            div[data-testid="stColumn"]:last-child button[kind="primary"] {
                background-color: #642c33 !important;
                color: #ffffff !important;
                border: none !important;
                border-radius: 12px !important;
                font-weight: 600 !important;
            }
            div[data-testid="stColumn"]:last-child button[kind="primary"]:hover {
                background-color: #4d2026 !important;
                color: #ffffff !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        simpan_klik = st.button("💾 Simpan ke History", key=f"save_{key}", type="primary", use_container_width=True)

    if simpan_klik:
        riw = st.session_state.setdefault("riwayat", {})
        riw[key] = final[["item", "kategori", "jenis", "harga"]].assign(
            struk=str(key)[:40], tanggal=tgl.isoformat()
        )
        save_struk(key, riw[key])
        st.session_state["upload_flash_msg"] = "✅ Tersimpan di histori. Lihat di menu **History Bulanan** atau **Insight** di sidebar."
        u_key = st.session_state.pop("upload_key", None)
        if u_key:
            st.session_state.pop(f"lines_{u_key}", None)
        for k in ("upload_image", "upload_raw_bytes", "upload_filename", "upload_error"):
            st.session_state.pop(k, None)
        st.session_state["upload_stage"] = "initial"
        st.session_state["upload_reset_counter"] = st.session_state.get("upload_reset_counter", 0) + 1
        st.rerun()


def _tampil_budget_item(data, penghasilan):
    r = hitung_ringkasan(data, float(penghasilan))
    if r["alerts"]:
        with st.expander(f"🔔 Ringkasan Peringatan ({len(r['alerts'])})", expanded=False):
            st.markdown("\n".join(f"- {a['text']}" for a in r["alerts"]))
    if r["persen"] is not None:
        cols = st.columns(3)
        info = [("Kebutuhan", r["kebutuhan"], r["persen"]["kebutuhan"], "batas", BATAS["kebutuhan"]),
                ("Keinginan", r["keinginan"], r["persen"]["keinginan"], "batas", BATAS["keinginan"]),
                ("Tabungan (Sisa uang)", max(r["sisa"], 0), r["persen"]["nabung"], "target", BATAS["nabung"])]
        for col, (nama, nilai, pct, ket, batas) in zip(cols, info):
            with col:
                with st.container(border=True):
                    st.metric(nama, rp(nilai), f"{pct:.0f}% / {batas}% {ket}", delta_color="off")
                    fill_pct = float(min(max(pct / batas, 0.0), 1.0)) * 100.0
                    st.markdown(
                        f'<div style="margin-top:6px;margin-bottom:14px;">'
                        f'<div style="display:flex;justify-content:space-between;align-items:baseline;font-size:12px;margin-bottom:4px;">'
                        f'<span style="color:#666;">Sekarang: <b>{pct:.0f}%</b></span>'
                        f'<span style="color:#dfb85c;font-weight:700;font-size:14px;">{batas}%</span>'
                        f'</div>'
                        f'<div style="width:100%;height:8px;background-color:#e5e7eb;border-radius:999px;overflow:hidden;">'
                        f'<div style="width:{fill_pct:.1f}%;height:100%;background-color:#dfb85c;border-radius:999px;"></div>'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )
        st.caption("“Sisa uang” = penghasilan dikurangi pengeluaran yang tercatat. Angkanya baru mendekati tabungan "
                   "sungguhan kalau semua pengeluaran bulan itu sudah tersimpan.")
    with st.container(border=True, key="chart_budget_card"):
        try:
            import altair as alt
            df_bar = pd.DataFrame({
                "Kategori": ["Kebutuhan", "Keinginan", "Tabungan"],
                "Jumlah": [r["kebutuhan"], r["keinginan"], max(r["sisa"], 0)],
            })
            bar = (
                alt.Chart(df_bar)
                .mark_bar()
                .encode(
                    x=alt.X("Kategori:N", title=None, sort=None, axis=alt.Axis(labelFontWeight="bold")),
                    y=alt.Y("Jumlah:Q", title="Jumlah (Rp)", axis=alt.Axis(titleFontWeight="bold")),
                    color=alt.Color(
                        "Kategori:N",
                        scale=alt.Scale(
                            domain=["Kebutuhan", "Keinginan", "Tabungan"],
                            range=["#642c33", "#c98376", "#dfb85c"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Kategori", alt.Tooltip("Jumlah:Q", format=",.0f", title="Jumlah (Rp)")],
                )
                .properties(height=280)
            )
            st.altair_chart(bar, use_container_width=True)
        except Exception:  # noqa: BLE001
            st.bar_chart(
                pd.Series({"Kebutuhan": r["kebutuhan"], "Keinginan": r["keinginan"],
                           "Tabungan": max(r["sisa"], 0)}),
                y_label="Jumlah (Rp)",
            )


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
    st.subheader("Deteksi Pola Kebiasaan", anchor=False)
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
        with st.expander("🔁 Ringkasan Kebiasaan Terbanyak", expanded=False):
            st.markdown(
                f"- Kebiasaan paling sering di **{bulan_label}**: **{top['item']}** "
                f"({int(top['frekuensi'])}x transaksi) dengan total akumulasi **{rp(top['total_akumulasi'])}**."
            )
    else:
        with st.expander("🔁 Ringkasan Kebiasaan Terbanyak", expanded=False):
            st.markdown(f"- Belum ada item berulang di bulan **{bulan_label}** (frekuensi tertinggi masih 1x).")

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

    def _render_kartu_pola(r):
        st.markdown(
            f'<div style="background-color:#ffffff;border:1px solid rgba(100,44,51,0.18);border-radius:0.5rem;'
            f'padding:14px 18px;margin-bottom:10px;display:flex;align-items:center;justify-content:space-between;gap:12px;">'
            f'<div style="flex:2.2;min-width:0;display:flex;flex-direction:column;gap:2px;line-height:1.25;">'
            f'<div style="font-weight:700;color:#642c33;margin:0;padding:0;">{r["item"]}</div>'
            f'<div style="font-size:12px;color:#7a6a63;margin:0;padding:0;">{r["kategori"]}</div>'
            f'</div>'
            f'<div style="flex:0.8;display:flex;flex-direction:column;gap:2px;line-height:1.25;">'
            f'<div style="font-size:12px;color:#7a6a63;margin:0;padding:0;">Frekuensi</div>'
            f'<div style="font-weight:700;color:#642c33;margin:0;padding:0;">{int(r["frekuensi"])}x</div>'
            f'</div>'
            f'<div style="flex:1.2;display:flex;flex-direction:column;gap:2px;line-height:1.25;">'
            f'<div style="font-size:12px;color:#7a6a63;margin:0;padding:0;">Rata-rata</div>'
            f'<div style="font-weight:700;color:#642c33;margin:0;padding:0;">{rp(r["rata_nominal"])}</div>'
            f'</div>'
            f'<div style="flex:1.2;display:flex;flex-direction:column;gap:2px;line-height:1.25;">'
            f'<div style="font-size:12px;color:#7a6a63;margin:0;padding:0;">Total</div>'
            f'<div style="font-weight:700;color:#642c33;margin:0;padding:0;">{rp(r["total_akumulasi"])}</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    col_chart, col_cards = st.columns([1.15, 1.35], gap="medium")
    with col_chart:
        st.markdown(
            '<div style="font-family:\'Tenor Sans\',sans-serif;font-size:1.2rem;font-weight:700;color:#642c33;margin-bottom:6px;">'
            'Rata-rata Pengeluaran</div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            try:
                import altair as alt
                scatter = (
                    alt.Chart(pola)
                    .mark_circle(size=100)
                    .encode(
                        x=alt.X(
                            "frekuensi:Q",
                            title="Frekuensi Pembelian (x)",
                            axis=alt.Axis(tickMinStep=1, format="d", titleFontWeight="bold"),
                        ),
                        y=alt.Y(
                            "rata_nominal:Q",
                            title="Rata-rata Nominal (Rp)",
                            axis=alt.Axis(titleFontWeight="bold"),
                        ),
                        color=alt.Color(
                            "rata_nominal:Q",
                            scale=alt.Scale(scheme="blues"),
                            legend=None,
                        ),
                        tooltip=[
                            "item",
                            "kategori",
                            "pola",
                            "frekuensi",
                            alt.Tooltip("rata_nominal:Q", format=",.0f", title="Rata-rata (Rp)"),
                            alt.Tooltip("total_akumulasi:Q", format=",.0f", title="Total (Rp)"),
                        ],
                    )
                    .properties(height=310)
                )
                st.altair_chart(scatter, use_container_width=True)
            except Exception:  # noqa: BLE001
                st.scatter_chart(pola, x="frekuensi", y="rata_nominal")

    with col_cards:
        st.markdown(
            '<div style="font-family:\'Tenor Sans\',sans-serif;font-size:1.2rem;font-weight:700;color:#642c33;margin-bottom:6px;">'
            'Top 3 Pengeluaran Terbesar</div>',
            unsafe_allow_html=True,
        )
        for _, r in pola.head(3).iterrows():
            _render_kartu_pola(r)

    if len(pola) > 3:
        with st.expander(f"Lihat item lainnya ({len(pola) - 3})"):
            for _, r in pola.iloc[3:].iterrows():
                _render_kartu_pola(r)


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
    st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #fdf8ee 0%, #f6ecdb 100%);
            border: 1px solid #e6d8c3;
            border-left: 6px solid #642c33;
            border-radius: 14px;
            padding: 1.25rem 1.6rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 2px 8px rgba(100, 44, 51, 0.06);
        ">
            <div style="
                margin: 0;
                font-family: 'Syne', sans-serif;
                font-size: 2rem;
                font-weight: 700;
                color: #642c33;
                line-height: 1.2;
            ">📅 History Bulanan</div>
            <p style="
                margin: 0.4rem 0 0 0;
                font-family: 'Poppins', sans-serif;
                font-size: 0.95rem;
                color: #6b574b;
            ">Penasaran pengeluaran bulan ini apa aja? Cek rincian &amp; ringkasannya di sini!</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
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
        html, body, p, span, label, input, textarea, button,
        [class*="css"],
        [data-testid="stMarkdownContainer"],
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"],
        [data-testid="stWidgetLabel"],
        [data-testid="stDataFrame"] {
            font-family: 'Poppins', sans-serif !important;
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

        /* Rapikan padding teks di dalam kartu metric tanpa membuat kotak ganda */
        [data-testid="stMetric"] {
            background-color: transparent !important;
            padding: 1rem 1.25rem !important;
            border: none !important;
            box-shadow: none !important;
        }
        [data-testid="stColumn"]:has([data-testid="stMetric"]),
        [data-testid="column"]:has([data-testid="stMetric"]) {
            background-color: #ffffff !important;
            border: 1px solid #e6d8c3 !important;
            border-radius: 12px !important;
            overflow: hidden !important;
            box-sizing: border-box !important;
        }

        /* Agar semua nama kategori tampil utuh dan turun baris otomatis */
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div {
            font-size: 1.45rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: break-word !important;
            line-height: 1.25 !important;
        }

        /* Ubah background kotak selectbox (dropdown) jadi putih */
        div[data-baseweb="select"] > div {
            background-color: #ffffff !important;
            border-color: #e6d8c3 !important;
            border-radius: 10px !important;
        }
        /* Ubah background opsi di dalam menu dropdown */
        ul[data-baseweb="menu"] {
            background-color: #ffffff !important;
        }

        /* Styling tabel HTML putih bersih */
        .cl-table-wrap {
            background-color: #ffffff;
            border: 1px solid #e6d8c3;
            border-radius: 12px;
            overflow-x: auto;
            margin-bottom: 1rem;
        }
        .cl-table {
            width: 100%;
            border-collapse: collapse;
            background-color: #ffffff;
            font-family: 'Poppins', sans-serif;
            font-size: 0.9rem;
        }
        .cl-table th {
            background-color: #ffffff;
            color: #642c33;
            font-weight: 600;
            text-align: left;
            padding: 12px 14px;
            border-bottom: 2px solid #e6d8c3;
        }
        .cl-table td {
            background-color: #ffffff;
            color: #2b211c;
            padding: 10px 14px;
            border-bottom: 1px solid #f0e8dc;
        }
        .cl-table tr:last-child td {
            border-bottom: none;
        }
        .cl-table th.num, .cl-table td.num {
            text-align: right;
        }

        /* Paksa seluruh lapisan kotak selectbox menjadi putih bersih */
        [data-testid="stSelectbox"] div[data-baseweb="select"],
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
        [data-testid="stSelectbox"] div[data-baseweb="select"] input {
            background-color: #ffffff !important;
            color: #2b211c !important;
        }

        /* Atur warna bingkai normal & saat diklik (fokus) */
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            border: 1px solid #e6d8c3 !important;
            border-radius: 10px !important;
            box-shadow: none !important;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
            border-color: #642c33 !important;
            box-shadow: 0 0 0 1px #642c33 !important;
        }

        /* Ubah warna menu dropdown saat dibuka dan opsi yang disorot */
        div[data-baseweb="popover"],
        ul[data-baseweb="menu"],
        ul[data-baseweb="menu"] li {
            background-color: #ffffff !important;
            color: #2b211c !important;
        }
        ul[data-baseweb="menu"] li:hover,
        ul[data-baseweb="menu"] li[aria-selected="true"] {
            background-color: #f7f1e6 !important;
            color: #642c33 !important;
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

    CATEGORY_COLOR_MAP = {
        "Makanan & Minuman": "#642c33",    # Dusty Merlot
        "Transportasi": "#8c9dad",         # Smoky Blue
        "Tagihan": "#dfb85c",              # Butter Gold
        "Hiburan": "#9f6569",              # Dusty Mauve
        "Perawatan Diri": "#eab6aa",       # Blush Coral
        "Kesehatan": "#7b9c87",            # Coastal Sage
        "Elektronik & Gadget": "#536b82",  # Denim Slate
        "Rumah Tangga": "#c98376",         # Terracotta Clay
        "Lainnya": "#a89a8e",              # Warm Taupe
    }

    active_cats = kat_sum["kategori_label"].tolist()
    active_colors = [CATEGORY_COLOR_MAP.get(k, "#a89a8e") for k in active_cats]

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown('<p class="cl-sub" style="font-size:1.15rem; margin-bottom:0.25rem;">Proporsi Pengeluaran per Kategori</p>', unsafe_allow_html=True)
            try:
                import altair as alt
                kat_sum_pie = kat_sum.copy()
                kat_sum_pie["persen"] = (kat_sum_pie["harga"] / total_keluar * 100).round(1) if total_keluar else 0.0
                kat_sum_pie["persen_label"] = kat_sum_pie["persen"].apply(lambda p: f"{p:.1f}%" if p >= 4 else "")
                kat_color_scale = alt.Scale(domain=active_cats, range=active_colors)
                base_pie = alt.Chart(kat_sum_pie).encode(
                    theta=alt.Theta(field="harga", type="quantitative", stack=True),
                    order=alt.Order(field="harga", type="quantitative", sort="descending"),
                )
                pie_arc = base_pie.mark_arc(innerRadius=52, outerRadius=105, cornerRadius=4, padAngle=0.02).encode(
                    color=alt.Color(
                        field="kategori_label",
                        type="nominal",
                        scale=kat_color_scale,
                        sort=alt.EncodingSortField(field="harga", order="descending"),
                        legend=alt.Legend(
                            title="Kategori",
                            orient="right",
                            labelLimit=0,
                            symbolType="circle",
                            symbolSize=110,
                            labelPadding=8,
                            titlePadding=8,
                        ),
                    ),
                    tooltip=[
                        alt.Tooltip("kategori_label:N", title="Kategori"),
                        alt.Tooltip("harga:Q", format=",.0f", title="Total (Rp)"),
                        alt.Tooltip("persen:Q", format=".1f", title="Porsi (%)"),
                    ],
                )
                pie_text = base_pie.mark_text(
                    radius=79,
                    font="Poppins",
                    fontSize=11,
                    fontWeight="bold",
                    color="#ffffff",
                    align="center",
                    baseline="middle",
                ).encode(
                    text=alt.Text("persen_label:N"),
                    detail="kategori_label:N",
                )
                pie = (
                    alt.layer(pie_arc, pie_text)
                    .properties(height=300, background="transparent")
                    .configure_view(strokeWidth=0)
                    .configure_legend(
                        labelFont="Poppins",
                        titleFont="Poppins",
                        labelColor="#4a3b32",
                        titleColor="#642c33",
                    )
                )
                st.altair_chart(pie, use_container_width=True)
            except Exception:  # noqa: BLE001
                st.dataframe(kat_sum[["kategori_label", "harga"]], use_container_width=True, hide_index=True)
    with c2:
        with st.container(border=True):
            st.markdown('<p class="cl-sub" style="font-size:1.15rem; margin-bottom:0.25rem;">Total Pengeluaran per Kategori</p>', unsafe_allow_html=True)
            try:
                import altair as alt
                kat_color_scale = alt.Scale(domain=active_cats, range=active_colors)
                base_bar = alt.Chart(kat_sum).encode(
                    x=alt.X(
                        "kategori_label:N",
                        sort="-y",
                        title=None,
                        axis=alt.Axis(labelAngle=-12, labelLimit=140, labelPadding=8, tickSize=0, domainColor="#e5dccb"),
                    ),
                    y=alt.Y(
                        "harga:Q",
                        title="Total (Rp)",
                        axis=alt.Axis(format="~s", gridColor="#efe8da", domain=False, tickSize=0),
                    ),
                )
                bars = base_bar.mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=45).encode(
                    color=alt.Color("kategori_label:N", scale=kat_color_scale, legend=None),
                    tooltip=[
                        alt.Tooltip("kategori_label:N", title="Kategori"),
                        alt.Tooltip("harga:Q", format=",.0f", title="Total (Rp)"),
                    ],
                )
                labels = base_bar.mark_text(
                    align="center",
                    baseline="bottom",
                    dy=-6,
                    font="Poppins",
                    fontSize=11,
                    fontWeight="bold",
                    color="#4a3b32",
                ).encode(
                    text=alt.Text("harga:Q", format=",.0f"),
                )
                bar = (
                    alt.layer(bars, labels)
                    .properties(height=300, background="transparent")
                    .configure_view(strokeWidth=0)
                    .configure_axis(
                        labelFont="Poppins",
                        titleFont="Poppins",
                        labelColor="#4a3b32",
                        titleColor="#642c33",
                    )
                )
                st.altair_chart(bar, use_container_width=True)
            except Exception:  # noqa: BLE001
                st.bar_chart(kat_sum.set_index("kategori_label")["harga"])

    st.divider()
    st.subheader("Drill-down Rincian Item per Kategori", anchor=False)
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

    rows_html = ""
    for _, row in tampil.iterrows():
        rows_html += (
            f"<tr>"
            f"<td>{row['Tanggal']}</td>"
            f"<td>{row['Struk']}</td>"
            f"<td>{row['Item']}</td>"
            f"<td>{row['Kategori']}</td>"
            f"<td>{row['Jenis']}</td>"
            f"<td class='num'>{int(row['Harga (Rp)']):,}".replace(",", ".") + "</td>"
            f"</tr>"
        )

    st.markdown(
        f"""
        <div class="cl-table-wrap">
            <table class="cl-table">
                <thead>
                    <tr>
                        <th>Tanggal</th>
                        <th>Struk</th>
                        <th>Item</th>
                        <th>Kategori</th>
                        <th>Jenis</th>
                        <th class="num">Harga (Rp)</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
    st.title("💡 Insight Keuangan & Pola Belanja", anchor=False)
    with st.expander("Cara membacanya (singkat)", expanded=False):
        st.markdown(
            "- **Kebutuhan** (maks. 50% dari penghasilan), **Keinginan** (maks. 30%), **Nabung** (min. 20%).\n"
            "- Persentase dihitung dari **penghasilan**, bukan dari total pengeluaran."
        )

    semua, bulan = _get_riwayat_df()
    if semua.empty:
        st.info("Belum ada transaksi tersimpan. Tambahkan struk di menu **Upload Struk** atau **CartLens Struk**.")
        return

    saved_map = st.session_state.setdefault("penghasilan_per_bulan", {})
    c1, c2, c3 = st.columns([1.1, 1.5, 0.7], vertical_alignment="bottom")
    with c1:
        pilih = st.selectbox("Bulan", bulan, index=len(bulan) - 1, key="ins_bulan")
    saved_val = int(saved_map.get(pilih, 0))
    with c2:
        penghasilan_input = st.number_input(
            "Penghasilan bulanan (Rp)",
            min_value=0,
            step=100000,
            value=saved_val,
            key=f"penghasilan_input_{pilih}",
            help="Uang yang kamu terima per bulan. Dasar persentase.",
        )
    with c3:
        simpan_gaji = st.button("Simpan", key=f"save_gaji_{pilih}", type="primary", use_container_width=True)

    if simpan_gaji:
        saved_map[pilih] = int(penghasilan_input)
        save_penghasilan(pilih, int(penghasilan_input))
        st.success(f"Penghasilan bulan **{pilih}** tersimpan ({rp(penghasilan_input)}).")

    penghasilan = int(saved_map.get(pilih, penghasilan_input))
    data_bulan = semua[semua["tanggal"].str.startswith(pilih)]

    _tampil_budget_item(data_bulan, penghasilan)

    _tampil_pola_kebiasaan(data_bulan, pilih)

    st.subheader("Transaksi yang Perlu Dicek", anchor=False)
    n_valid = int((semua["harga"] > 0).sum())
    if n_valid < 10:
        st.info(f"Deteksi anomali butuh minimal 10 item bernominal. Saat ini baru {n_valid} item tersimpan.")
    else:
        an = cari_anomali(semua)
        if an.empty:
            st.success("Tidak ada nominal yang mencolok dibanding pola pengeluaranmu.")
        else:
            st.warning("Transaksi yang nominalnya terlihat tidak biasa")
            for _, row_an in an.iterrows():
                kat_an = KATEGORI_LABEL.get(str(row_an["kategori"]), str(row_an["kategori"]).replace("_", " ").title())
                st.markdown(
                    f'<div style="background-color:#ffffff;border:1px solid rgba(100,44,51,0.18);border-radius:16px;'
                    f'padding:14px 18px;margin-bottom:10px;display:flex;align-items:center;justify-content:space-between;'
                    f'flex-wrap:wrap;gap:12px;">'
                    f'<div style="min-width:0;display:flex;flex-direction:column;gap:2px;line-height:1.25;">'
                    f'<div style="font-weight:700;color:#642c33;margin:0;padding:0;">{row_an["item"]}</div>'
                    f'<div style="font-size:12px;color:#7a6a63;margin:0;padding:0;">{kat_an}</div>'
                    f'</div>'
                    f'<div style="display:flex;flex-direction:column;align-items:flex-end;gap:2px;line-height:1.25;">'
                    f'<div style="font-size:12px;color:#7a6a63;margin:0;padding:0;">Harga</div>'
                    f'<div style="font-weight:700;color:#642c33;margin:0;padding:0;">{rp(row_an["harga"])}</div>'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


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
            background: linear-gradient(135deg, #fdf8ee 0%, #f6ecdb 100%);
            border: 1px solid #e6d8c3;
            border-left: 6px solid #642c33;
            border-radius: 14px;
            box-shadow: 0 2px 8px rgba(100, 44, 51, 0.06);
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
            color: #642c33;
            margin: 0 0 0.35rem 0;
        }
        .cl-upload-title span {
            color: #642c33;
        }
        .cl-upload-desc {
            font-family: 'Poppins', sans-serif;
            font-size: 0.92rem;
            color: #6b574b;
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
            color: #642c33;
            margin: 0 0 0.75rem 0;
        }
        .cl-info-bar {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-family: 'Poppins', sans-serif;
            font-size: 0.82rem;
            color: #6b574b;
            background: #fdf8ee;
            border: 1px solid #e6d8c3;
            border-radius: 10px;
            padding: 0.6rem 0.9rem;
            margin-top: 0.75rem;
        }
        .cl-cam-prompt {
            text-align: center;
            padding: 0.55rem 1rem 0.25rem 1rem;
            background: #fdf8ee;
            border-radius: 14px 14px 0 0;
            border: 1px solid #e6d8c3;
            border-bottom: none;
        }
        .cl-cam-prompt-title {
            font-family: 'Poppins', sans-serif;
            font-weight: 600;
            font-size: 0.94rem;
            color: #642c33;
            margin: 0;
        }
        .cl-cam-prompt-sub {
            font-family: 'Poppins', sans-serif;
            font-size: 0.8rem;
            color: #6b574b;
            margin: 0.1rem 0 0 0;
        }

        /* Tab pill buttons */
        div[data-testid="stHorizontalBlock"]:has(button[kind="primary"]),
        div[data-testid="stHorizontalBlock"]:has(button[kind="secondary"]) {
            gap: 0.6rem !important;
        }
        button[kind="primary"] {
            background-color: #642c33 !important;
            color: #ffffff !important;
            border: 1.5px solid #642c33 !important;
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
        button[kind="primary"]:focus-visible,
        button[kind="primary"]:active {
            background-color: #4d2026 !important;
            color: #ffffff !important;
            border-color: #4d2026 !important;
            box-shadow: none !important;
            outline: none !important;
        }
        button[kind="secondary"] {
            background-color: #f6ecdb !important;
            color: #6b574b !important;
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
        button[kind="secondary"]:focus-visible,
        button[kind="secondary"]:active {
            background-color: #e6d8c3 !important;
            color: #642c33 !important;
            border-color: #d5c3a8 !important;
            box-shadow: none !important;
            outline: none !important;
        }

        /* Styling File Uploader Dropzone - Vertical Centered */
        [data-testid="stFileUploaderDropzone"] {
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
            min-height: 200px !important;
            border: 2px dashed #9f6569 !important;
            border-radius: 18px !important;
            background-color: #fdf8ee !important;
            padding: 2rem 1.5rem !important;
            gap: 0.75rem !important;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: #642c33 !important;
            background-color: #f6ecdb !important;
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
            color: #642c33 !important;
            fill: #642c33 !important;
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
            color: #642c33 !important;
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
            color: #6b574b !important;
            line-height: 1.4 !important;
            display: block;
            margin-top: 0.15rem;
        }
        [data-testid="stFileUploaderDropzone"] > button {
            background-color: #642c33 !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 999px !important;
            padding: 0.55rem 1.5rem !important;
            margin-top: 0.35rem !important;
            font-size: 0 !important;
            line-height: 0 !important;
            box-shadow: 0 2px 8px rgba(100, 44, 51, 0.25) !important;
            transition: background-color 0.2s ease, transform 0.1s ease !important;
        }
        [data-testid="stFileUploaderDropzone"] > button > * {
            display: none !important;
        }
        [data-testid="stFileUploaderDropzone"] > button::after {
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
        [data-testid="stFileUploaderDropzone"] > button:hover {
            background-color: #4d2026 !important;
        }
        [data-testid="stFileUploaderFile"],
        [data-testid="stFileUploaderFileData"],
        [data-testid="stFileUploaderDeleteBtn"],
        [data-testid="stFileUploader"]:has([data-testid="stFileUploaderFile"]) {
            display: none !important;
        }

        /* Styling Camera Input - Portrait 3:4 Left Column */
        [data-testid="stCameraInput"] {
            max-width: 100% !important;
            overflow-x: hidden !important;
        }
        [data-testid="stCameraInput"] > div {
            border-radius: 16px !important;
            border: none !important;
            background-color: transparent !important;
            padding: 0 !important;
            gap: 0.5rem !important;
        }
        [data-testid="stCameraInput"] > div > div:first-child {
            aspect-ratio: 3 / 4 !important;
            max-height: 360px !important;
            min-height: 220px !important;
            width: 100% !important;
            border-radius: 16px !important;
            overflow: hidden !important;
            border: 2px solid #e6d8c3 !important;
            background: #2b1619 !important;
            display: flex !important;
            flex-direction: column !important;
            align-items: center !important;
            justify-content: center !important;
        }
        [data-testid="stCameraInput"] video {
            transform: scaleX(-1) !important;
        }
        [data-testid="stCameraInput"] video,
        [data-testid="stCameraInput"] img,
        [data-testid="stCameraInputWebcamStyledBox"] {
            width: 100% !important;
            height: 100% !important;
            object-fit: cover !important;
            border-radius: 14px !important;
        }
        [data-testid="stCameraInput"] button {
            display: none !important;
        }
        .cl-cam-status {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: #ecfdf5;
            color: #059669;
            font-family: 'Poppins', sans-serif;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            margin: 0.5rem auto 0 auto;
        }
        .cl-cam-status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10b981;
            display: inline-block;
        }
        .cl-cam-inst-title {
            font-family: 'Syne', sans-serif !important;
            font-size: 1.35rem;
            font-weight: 700;
            color: #642c33;
            margin: 0.5rem 0 0.3rem 0;
        }
        .cl-cam-inst-sub {
            font-family: 'Poppins', sans-serif;
            font-size: 0.9rem;
            color: #6b574b;
            margin: 0 0 1.25rem 0;
        }
        .cl-cam-tips {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.75rem;
            background: #fdf8ee;
            border: 1px solid #e6d8c3;
            border-radius: 16px;
            padding: 1.1rem 0.9rem;
            text-align: center;
        }
        @media (max-width: 640px) {
            .cl-cam-tips {
                grid-template-columns: 1fr;
            }
        }
        .cl-cam-tip-item {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.4rem;
        }
        .cl-cam-tip-text {
            font-family: 'Poppins', sans-serif;
            font-size: 0.8rem;
            color: #6b574b;
            line-height: 1.35;
            margin: 0;
        }
        .cl-cam-divider {
            border: none;
            border-top: 1px solid #e6d8c3;
            margin: 1rem 0 0.75rem 0;
        }
        /* Loading card & progress bar */
        .cl-loading-card {
            background: #ffffff;
            border: 1px solid #e6d8c3;
            border-radius: 20px;
            padding: 2.75rem 2rem;
            text-align: center;
            box-shadow: 0 4px 20px rgba(100, 44, 51, 0.06);
            animation: clFadeIn 0.25s ease-out;
        }
        @keyframes clFadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .cl-loading-title {
            font-family: 'Syne', sans-serif !important;
            font-size: 1.2rem;
            font-weight: 700;
            color: #642c33;
            margin: 0 0 0.35rem 0;
        }
        .cl-loading-file {
            font-family: 'Poppins', sans-serif;
            font-size: 0.88rem;
            color: #6b574b;
            margin: 0 0 1.25rem 0;
            word-break: break-all;
        }
        .cl-progress-track {
            width: 100%;
            max-width: 460px;
            height: 10px;
            background: #f6ecdb;
            border-radius: 999px;
            overflow: hidden;
            margin: 0 auto 0.6rem auto;
        }
        .cl-progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #642c33 0%, #9f6569 100%);
            border-radius: 999px;
            transition: width 0.15s ease;
        }
        .cl-progress-pct {
            font-family: 'Poppins', sans-serif;
            font-size: 0.85rem;
            font-weight: 600;
            color: #642c33;
            margin: 0;
        }
        </style>

        <div class="cl-upload-header">
            <div class="cl-upload-header-left">
                <div class="cl-upload-icon-box">
                    <svg width="68" height="68" viewBox="0 0 72 72" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path d="M12 20V14C12 12.8954 12.8954 12 14 12H20" stroke="#642c33" stroke-width="2.5" stroke-linecap="round"/>
                        <path d="M52 12H58C59.1046 12 60 12.8954 60 14V20" stroke="#642c33" stroke-width="2.5" stroke-linecap="round"/>
                        <path d="M12 52V58C12 59.1046 12.8954 60 14 60H20" stroke="#642c33" stroke-width="2.5" stroke-linecap="round"/>
                        <path d="M52 60H58C59.1046 60 60 59.1046 60 58V52" stroke="#642c33" stroke-width="2.5" stroke-linecap="round"/>
                        <rect x="22" y="18" width="28" height="36" rx="4" fill="#642c33"/>
                        <rect x="27" y="25" width="18" height="3" rx="1.5" fill="#f6ecdb"/>
                        <rect x="27" y="32" width="14" height="3" rx="1.5" fill="#f6ecdb"/>
                        <rect x="27" y="39" width="16" height="3" rx="1.5" fill="#f6ecdb"/>
                        <rect x="27" y="46" width="10" height="3" rx="1.5" fill="#e6d8c3"/>
                    </svg>
                </div>
                <div>
                    <h1 class="cl-upload-title">Upload Struk <span>Belanjamu</span></h1>
                    <p class="cl-upload-desc">Yuk, unggah struk belanja untuk melihat ringkasan pengeluaranmu dengan lebih mudah!</p>
                </div>
            </div>
            <div class="cl-upload-header-right">
                <svg width="132" height="96" viewBox="0 0 132 96" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <rect x="30" y="8" width="66" height="80" rx="6" transform="rotate(5 30 8)" fill="#FFFFFF" stroke="#e6d8c3" stroke-width="1.5"/>
                    <text x="41" y="26" transform="rotate(5 41 26)" fill="#642c33" font-family="Poppins, sans-serif" font-size="7.5" font-weight="700" letter-spacing="0.5">SUPERMARKET</text>
                    <rect x="38" y="34" width="30" height="3.5" rx="1.75" transform="rotate(5 38 34)" fill="#e6d8c3"/>
                    <rect x="76" y="37" width="12" height="3.5" rx="1.75" transform="rotate(5 76 37)" fill="#e6d8c3"/>
                    <rect x="37" y="43" width="24" height="3.5" rx="1.75" transform="rotate(5 37 43)" fill="#e6d8c3"/>
                    <rect x="75" y="46" width="12" height="3.5" rx="1.75" transform="rotate(5 75 46)" fill="#e6d8c3"/>
                    <rect x="36" y="52" width="28" height="3.5" rx="1.75" transform="rotate(5 36 52)" fill="#e6d8c3"/>
                    <rect x="74" y="55" width="12" height="3.5" rx="1.75" transform="rotate(5 74 55)" fill="#e6d8c3"/>
                    <rect x="35" y="61" width="20" height="3.5" rx="1.75" transform="rotate(5 35 61)" fill="#9f6569"/>
                    <rect x="73" y="64" width="12" height="3.5" rx="1.75" transform="rotate(5 73 64)" fill="#9f6569"/>
                    <path d="M18 22V14C18 12.8954 18.8954 12 20 12H28" stroke="#642c33" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M18 72V80C18 81.1046 18.8954 82 20 82H28" stroke="#642c33" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M100 82H108C109.105 82 110 81.1046 110 80V72" stroke="#642c33" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M114 26L121 20" stroke="#642c33" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M117 34L126 33" stroke="#642c33" stroke-width="2.5" stroke-linecap="round"/>
                    <path d="M115 42L123 46" stroke="#642c33" stroke-width="2.5" stroke-linecap="round"/>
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
    st.session_state.setdefault("upload_stage", "initial")
    st.session_state.setdefault("upload_reset_counter", 0)

    def _reset_upload():
        old_key = st.session_state.pop("upload_key", None)
        if old_key:
            st.session_state.pop(f"lines_{old_key}", None)
        st.session_state.pop("upload_image", None)
        st.session_state.pop("upload_raw_bytes", None)
        st.session_state.pop("upload_filename", None)
        st.session_state.pop("upload_error", None)
        st.session_state["upload_stage"] = "initial"
        st.session_state["upload_reset_counter"] += 1

    stage = st.session_state["upload_stage"]
    rc = st.session_state["upload_reset_counter"]
    max_bytes = 20 * 1024 * 1024

    if stage == "initial":
        if st.session_state.get("upload_flash_msg"):
            st.success(st.session_state.pop("upload_flash_msg"))
        upload_area = st.empty()
        with upload_area.container(border=True):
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

            if st.session_state["upload_tab"] == "upload":
                up = st.file_uploader(
                    "Drag & drop struk di sini atau klik untuk memilih file",
                    type=["png", "jpg", "jpeg", "webp"],
                    key=f"struk_file_uploader_{rc}",
                    label_visibility="collapsed",
                )
                st.markdown(
                    '<div class="cl-info-bar">ℹ️ <span>Format yang didukung: <b>PNG, JPG, WEBP</b> • Ukuran maksimal: <b>20MB</b></span></div>',
                    unsafe_allow_html=True,
                )
                if up is not None:
                    ext = up.name.rsplit(".", 1)[-1].lower() if "." in up.name else ""
                    if ext not in {"png", "jpg", "jpeg", "webp"}:
                        st.session_state["upload_error"] = "Format file tidak didukung. Gunakan PNG, JPG, JPEG, atau WEBP."
                        st.session_state["upload_stage"] = "error"
                        st.rerun()
                    elif up.size > max_bytes:
                        st.session_state["upload_error"] = f"Ukuran file ({up.size / (1024 * 1024):.1f} MB) melebihi batas maksimal 20MB."
                        st.session_state["upload_stage"] = "error"
                        st.rerun()
                    else:
                        upload_area.empty()
                        st.session_state["upload_raw_bytes"] = up.getvalue()
                        st.session_state["upload_filename"] = up.name
                        st.session_state["upload_key"] = f"up_{up.name}_{up.size}"
                        st.session_state["upload_stage"] = "processing"
                        st.rerun()

            elif st.session_state["upload_tab"] == "kamera":
                cam_col_left, cam_col_right = st.columns([4, 6], gap="large")
                with cam_col_left:
                    cam = st.camera_input(
                        "Foto struk",
                        key=f"struk_camera_input_{rc}",
                        label_visibility="collapsed",
                    )
                with cam_col_right:
                    st.markdown(
                        """
                        <div style="padding-top: 0.75rem;">
                            <div style="margin-bottom: 0.6rem;">
                                <span id="cl-cam-status-badge" class="cl-cam-status" style="margin:0; background:#fef3c7; color:#d97706;">
                                    <span id="cl-cam-status-dot" class="cl-cam-status-dot" style="background:#f59e0b;"></span>
                                    <span id="cl-cam-status-text">Menunggu izin kamera...</span>
                                </span>
                            </div>
                            <p class="cl-cam-inst-title">Arahkan kamera ke struk belanja</p>
                            <p class="cl-cam-inst-sub">Pastikan seluruh struk terlihat dengan jelas</p>
                            <div class="cl-cam-tips">
                                <div class="cl-cam-tip-item">
                                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#642c33" stroke-width="2" stroke-linecap="round">
                                        <path d="M4 8V6a2 2 0 0 1 2-2h2M4 16v2a2 2 0 0 0 2 2h2m8-16h2a2 2 0 0 1 2 2v2m-4 12h2a2 2 0 0 0 2-2v-2"/>
                                        <line x1="9" y1="12" x2="15" y2="12"/>
                                    </svg>
                                    <p class="cl-cam-tip-text">Posisikan struk di tengah</p>
                                </div>
                                <div class="cl-cam-tip-item">
                                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#642c33" stroke-width="2" stroke-linecap="round">
                                        <circle cx="12" cy="12" r="4"/>
                                        <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>
                                    </svg>
                                    <p class="cl-cam-tip-text">Pastikan pencahayaan cukup</p>
                                </div>
                                <div class="cl-cam-tip-item">
                                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#642c33" stroke-width="2" stroke-linecap="round">
                                        <circle cx="12" cy="12" r="9"/>
                                        <line x1="5.6" y1="5.6" x2="18.4" y2="18.4"/>
                                    </svg>
                                    <p class="cl-cam-tip-text">Hindari bayangan dan blur</p>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        """
                        <style>
                        div[data-testid="stColumn"]:nth-of-type(2) button[kind="primary"] {
                            background-color: #642c33 !important;
                            color: #ffffff !important;
                            border: none !important;
                            border-radius: 999px !important;
                            padding: 0.65rem 1.75rem !important;
                            font-weight: 600 !important;
                            box-shadow: 0 4px 12px rgba(100, 44, 51, 0.2) !important;
                            outline: none !important;
                        }
                        div[data-testid="stColumn"]:nth-of-type(2) button[kind="primary"]:hover {
                            background-color: #4d2026 !important;
                            color: #ffffff !important;
                        }
                        </style>
                        """,
                        unsafe_allow_html=True,
                    )
                    import streamlit.components.v1 as components
                    components.html(
                        """
                        <script>
                        (function() {
                            const doc = window.parent.document;
                            function updateCamStatus() {
                                const badge = doc.getElementById('cl-cam-status-badge');
                                const dot = doc.getElementById('cl-cam-status-dot');
                                const txt = doc.getElementById('cl-cam-status-text');
                                if (!badge || !dot || !txt) return;
                                const vid = doc.querySelector('[data-testid="stCameraInput"] video');
                                const ready = vid && vid.srcObject && vid.readyState >= 2;
                                if (ready) {
                                    badge.style.background = '#ecfdf5';
                                    badge.style.color = '#059669';
                                    dot.style.background = '#10b981';
                                    txt.textContent = 'Kamera siap';
                                } else {
                                    badge.style.background = '#fef3c7';
                                    badge.style.color = '#d97706';
                                    dot.style.background = '#f59e0b';
                                    txt.textContent = 'Menunggu izin kamera...';
                                }
                            }
                            updateCamStatus();
                            setInterval(updateCamStatus, 400);
                        })();
                        </script>
                        """,
                        height=0,
                    )
                    st.markdown('<div style="height: 1rem;"></div>', unsafe_allow_html=True)
                    _, btn_mid, _ = st.columns([1.2, 2, 1.2])
                    with btn_mid:
                        if st.button("📷 Ambil Foto", key=f"btn_ambil_foto_{rc}", type="primary", use_container_width=True):
                            import streamlit.components.v1 as components
                            components.html(
                                """
                                <script>
                                (function() {
                                    const doc = window.parent.document;
                                    const frame = doc.querySelector('[data-testid="stCameraInput"] > div > div:first-child');
                                    let overlay = doc.getElementById('cl-cam-countdown');
                                    if (frame && !overlay) {
                                        frame.style.position = 'relative';
                                        overlay = doc.createElement('div');
                                        overlay.id = 'cl-cam-countdown';
                                        overlay.style.cssText = 'position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:rgba(15,23,42,0.45);color:#ffffff;font-family:Syne,sans-serif;font-size:4.5rem;font-weight:800;z-index:20;pointer-events:none;border-radius:14px;';
                                        frame.appendChild(overlay);
                                    }
                                    let sec = 3;
                                    if (overlay) overlay.textContent = sec;
                                    const timer = setInterval(function() {
                                        sec -= 1;
                                        if (sec > 0) {
                                            if (overlay) overlay.textContent = sec;
                                        } else {
                                            clearInterval(timer);
                                            if (overlay) overlay.remove();
                                            doc.querySelector('[data-testid="stCameraInput"] button')?.click();
                                        }
                                    }, 1000);
                                })();
                                </script>
                                """,
                                height=0,
                            )
                    st.markdown(
                        """
                        <style>
                        div[data-testid="stColumn"]:nth-of-type(2) button[kind="primary"] {
                            background-color: #642c33 !important;
                            color: #ffffff !important;
                            border: none !important;
                            border-radius: 999px !important;
                            padding: 0.65rem 1.75rem !important;
                            font-weight: 600 !important;
                            box-shadow: 0 4px 12px rgba(100, 44, 51, 0.2) !important;
                            outline: none !important;
                        }
                        div[data-testid="stColumn"]:nth-of-type(2) button[kind="primary"]:hover {
                            background-color: #4d2026 !important;
                            color: #ffffff !important;
                        }
                        </style>
                        """,
                        unsafe_allow_html=True,
                    )
                st.markdown('<hr class="cl-cam-divider">', unsafe_allow_html=True)
                st.markdown(
                    '<div class="cl-info-bar" style="margin-top:0;">ℹ️ <span>Format yang didukung: <b>PNG, JPG, WEBP</b> • Ukuran maksimal: <b>20MB</b></span></div>',
                    unsafe_allow_html=True,
                )
                if cam is not None:
                    upload_area.empty()
                    raw_bytes = cam.getvalue()
                    st.session_state["upload_raw_bytes"] = raw_bytes
                    st.session_state["upload_filename"] = "foto_kamera.jpg"
                    st.session_state["upload_key"] = f"cam_{cam.size}_{hash(raw_bytes)}"
                    st.session_state["upload_stage"] = "processing"
                    st.rerun()

    elif stage == "processing":
        import io
        import time
        raw_bytes = st.session_state.get("upload_raw_bytes", b"")
        filename = st.session_state.get("upload_filename", "struk")
        key = st.session_state.get("upload_key", "")
        loading_slot = st.empty()

        def _render_loading(title_text, pct):
            loading_slot.markdown(
                f"""
                <div class="cl-loading-card">
                    <p class="cl-loading-title">{title_text}</p>
                    <p class="cl-loading-file">📄 {filename}</p>
                    <div class="cl-progress-track">
                        <div class="cl-progress-fill" style="width: {pct}%;"></div>
                    </div>
                    <p class="cl-progress-pct">{pct}%</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        total = max(len(raw_bytes), 1)
        chunk_size = max(total // 20, 4096)
        buf = io.BytesIO()
        offset = 0
        _render_loading("Mengunggah foto struk...", 0)
        while offset < len(raw_bytes):
            chunk = raw_bytes[offset : offset + chunk_size]
            buf.write(chunk)
            offset += len(chunk)
            pct = min(int(offset * 100 / total), 100)
            _render_loading("Mengunggah foto struk...", pct)
            time.sleep(0.03)
        _render_loading("Mengunggah foto struk...", 100)

        _render_loading("Memindai dan mengklasifikasikan struk...", 100)
        try:
            buf.seek(0)
            image = Image.open(buf)
            ocr_key = f"lines_{key}"
            if ocr_key not in st.session_state:
                st.session_state[ocr_key] = read_receipt(image)
            st.session_state["upload_image"] = image
            st.session_state["upload_stage"] = "result"
            st.rerun()
        except ImportError:
            st.session_state["upload_error"] = "EasyOCR belum terpasang. Jalankan: pip install easyocr"
            st.session_state["upload_stage"] = "error"
            st.rerun()
        except Exception:
            st.session_state["upload_error"] = "File gambar tidak dapat dibaca atau dipindai. Pastikan gambar struk jelas dan tidak rusak."
            st.session_state["upload_stage"] = "error"
            st.rerun()

    elif stage == "error":
        st.error(st.session_state.get("upload_error", "Terjadi kesalahan saat mengunggah atau memindai struk."))
        if st.button("🔄 Coba Lagi", key="btn_retry_upload", type="primary"):
            _reset_upload()
            st.rerun()

    elif stage == "result":
        image = st.session_state.get("upload_image")
        key = st.session_state.get("upload_key")
        if image is None or not key:
            _reset_upload()
            st.rerun()

        @st.dialog("⚠️ Simpan struk ke histori?")
        def _confirm_reupload():
            st.markdown(
                '<div style="background:#fdf8ee; border:1px solid #e6d8c3; border-left:5px solid #642c33; border-radius:12px; padding:0.9rem 1.1rem; margin-bottom:1rem; font-family:\'Poppins\',sans-serif; font-size:0.92rem; color:#642c33;">Apakah Anda ingin menyimpan struk ini ke histori sebelum mengunggah struk baru?</div>',
                unsafe_allow_html=True,
            )
            c_ya, c_tidak = st.columns(2)
            with c_ya:
                if st.button("Ya", key="dlg_save_yes", type="primary", use_container_width=True):
                    res_key = f"{key}_{mode}"
                    df_cur = st.session_state.get(f"df_{res_key}")
                    tgl_cur = st.session_state.get(f"tgl_{res_key}")
                    if df_cur is not None and not df_cur.empty:
                        riw = st.session_state.setdefault("riwayat", {})
                        tgl_str = tgl_cur.isoformat() if tgl_cur else date.today().isoformat()
                        riw[res_key] = df_cur[["item", "kategori", "jenis", "harga"]].assign(
                            struk=str(res_key)[:40], tanggal=tgl_str
                        )
                        save_struk(res_key, riw[res_key])
                    st.session_state["upload_flash_msg"] = "✅ Struk tersimpan di histori."
                    _reset_upload()
                    st.rerun()
            with c_tidak:
                if st.button("Tidak", key="dlg_save_no", type="secondary", use_container_width=True):
                    _reset_upload()
                    st.rerun()

        @st.dialog("Preview Foto Struk", width="large")
        def _zoom_struk():
            st.image(image, use_container_width=True)

        with st.container(border=True):
            h_left, h_right = st.columns([3.5, 1.3], vertical_alignment="center")
            with h_left:
                st.markdown(
                    '<h3 style="font-family:\'Syne\',sans-serif; font-weight:700; font-size:1.3rem; color:#642c33; margin:0;">Hasil Pemindaian dan Klasifikasi Kategori</h3>',
                    unsafe_allow_html=True,
                )
            with h_right:
                reupload_label = "📷 Foto Ulang" if str(key).startswith("cam_") else "🔄 Upload Ulang Struk"
                if st.button(reupload_label, key="btn_reupload_top", type="primary", use_container_width=True):
                    _res_key = f"{key}_{mode}"
                    _df_cur = st.session_state.get(f"df_{_res_key}")
                    if _res_key in st.session_state.get("riwayat", {}) or _df_cur is None or _df_cur.empty:
                        _reset_upload()
                        st.rerun()
                    else:
                        _confirm_reupload()

            st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)
            col_img, col_res = st.columns([0.35, 0.65], gap="large")
            with col_img:
                st.image(image, use_container_width=True)
                if st.button("🔍 Perbesar Foto", key="btn_zoom_struk", type="secondary", use_container_width=True):
                    _zoom_struk()
                st.markdown(
                    '<p style="text-align:center; font-family:\'Poppins\',sans-serif; font-size:0.78rem; color:#6b574b; margin:0.25rem 0 0 0;">Preview struk</p>',
                    unsafe_allow_html=True,
                )
            with col_res:
                st.markdown(
                    '<div style="margin-bottom:0.75rem;"><span style="display:inline-flex; align-items:center; gap:0.4rem; background:#DCFCE7; color:#166534; font-family:\'Poppins\',sans-serif; font-size:0.82rem; font-weight:600; padding:0.3rem 0.85rem; border-radius:999px;">✅ Berhasil dipindai</span></div>',
                    unsafe_allow_html=True,
                )
                ocr_key = f"lines_{key}"
                lines, raw = st.session_state[ocr_key]
                lines = normalize_lines(lines)  # rapikan salah baca OCR umum sebelum diparse
                items = parse_items(lines)

                # Bedakan foto bukan struk vs struk buram/tidak terbaca vs berhasil sebagian
                receipt_kw = ("total", "subtotal", "tunai", "kembalian", "kasir", "struk", "rp", "qty", "harga", "diskon")
                joined_lower = " ".join(lines).lower()
                has_receipt_signal = (
                    len(lines) >= 3
                    or any(k in joined_lower for k in receipt_kw)
                    or any(c.isdigit() for c in joined_lower)
                )
                manual_mode = st.session_state.get(f"manual_{key}", False)

                if len(items) == 0 and not manual_mode:
                    if len(raw) == 0 or not has_receipt_signal:
                        # 1. Foto bukan struk (Invalid Receipt)
                        st.markdown(
                            """
                            <div style="background:#fef2f2; border:1px solid #fecaca; border-radius:16px; padding:1.5rem; margin-bottom:1rem;">
                                <div style="font-size:1.75rem; margin-bottom:0.4rem;">🖼️</div>
                                <h3 style="font-family:'Syne',sans-serif; color:#991b1b; margin:0 0 0.4rem 0; font-size:1.15rem;">
                                    Foto tidak dikenali sebagai struk
                                </h3>
                                <p style="font-family:'Poppins',sans-serif; color:#7f1d1d; font-size:0.9rem; margin:0; line-height:1.5;">
                                    CartLens hanya dapat memindai foto struk belanja. Silakan unggah foto struk yang ingin dicatat.
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        b1, b2, _ = st.columns([1.4, 1.4, 2])
                        with b1:
                            if st.button("📤 Upload Ulang", key=f"inv_reup_{key}", type="primary", use_container_width=True):
                                _reset_upload()
                                st.session_state["upload_tab"] = "upload"
                                st.rerun()
                        with b2:
                            if st.button("📷 Ambil Foto", key=f"inv_cam_{key}", type="secondary", use_container_width=True):
                                _reset_upload()
                                st.session_state["upload_tab"] = "kamera"
                                st.rerun()
                    else:
                        # 2. Foto struk buram atau tidak terbaca (OCR Failed)
                        st.markdown(
                            """
                            <div style="background:#fffbeb; border:1px solid #fde68a; border-radius:16px; padding:1.5rem; margin-bottom:1rem;">
                                <div style="font-size:1.75rem; margin-bottom:0.4rem;">⚠️</div>
                                <h3 style="font-family:'Syne',sans-serif; color:#92400e; margin:0 0 0.4rem 0; font-size:1.15rem;">
                                    Struk belum terbaca dengan jelas
                                </h3>
                                <p style="font-family:'Poppins',sans-serif; color:#78350f; font-size:0.9rem; margin:0 0 0.65rem 0; line-height:1.5;">
                                    Foto struk berhasil diterima, namun teks belum bisa dikenali. Coba perbaiki:
                                </p>
                                <ul style="font-family:'Poppins',sans-serif; color:#78350f; font-size:0.85rem; margin:0; padding-left:1.2rem; line-height:1.6;">
                                    <li>Pastikan pencahayaan cukup dan merata</li>
                                    <li>Fokuskan kamera agar teks struk tidak blur</li>
                                    <li>Posisikan struk lurus di tengah frame</li>
                                </ul>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        b1, b2, _ = st.columns([1.4, 1.4, 2])
                        with b1:
                            if st.button("📷 Foto Ulang", key=f"blur_cam_{key}", type="primary", use_container_width=True):
                                _reset_upload()
                                st.session_state["upload_tab"] = "kamera"
                                st.rerun()
                        with b2:
                            if st.button("✏️ Input Manual", key=f"blur_manual_{key}", type="secondary", use_container_width=True):
                                st.session_state[f"manual_{key}"] = True
                                st.rerun()
                        if lines:
                            pass
                else:
                    # 3. Sebagian item berhasil terbaca (Partial OCR) atau 4. OCR berhasil
                    avg_conf = sum(float(c) for _, _, c in raw) / len(raw) if raw else 1.0
                    if len(items) > 0 and avg_conf < 0.65 and len(lines) > len(items) * 4:
                        st.info(
                            f"ℹ️ **Pemindaian berhasil sebagian** — {len(items)} item berhasil dikenali. "
                            "Kamu dapat menambah atau mengoreksi item secara manual di bawah."
                        )
                    show_result(items, bundle, ambang, f"{key}_{mode}")


# ------------------------------ UI ------------------------------
st.session_state.setdefault("cfg_mode", "cadangan" if MODE_AWAL == "cadangan" else "kelas")
st.session_state.setdefault("cfg_ambang", float(modeling.AMBANG_DEFAULT))
st.session_state.setdefault("cfg_show_raw", False)
if "riwayat_synced" not in st.session_state:
    st.session_state.setdefault("riwayat", {}).update(load_riwayat())
    st.session_state.setdefault("penghasilan_per_bulan", {}).update(load_penghasilan())
    st.session_state["riwayat_synced"] = True

import base64

_sidebar_logo_path = os.path.join(os.path.dirname(__file__), "assets", "cartlens_pixel_lace_light.png")
_sidebar_logo_b64 = base64.b64encode(open(_sidebar_logo_path, "rb").read()).decode("ascii") if os.path.exists(_sidebar_logo_path) else ""

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Syne:wght@600;700;800&family=Tenor+Sans&display=swap');
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    [data-testid="stIconMaterial"],
    [translate="no"] {
        font-family: 'Material Symbols Rounded', sans-serif !important;
    }
    h1, .cl-judul {
        font-family: 'Syne', sans-serif !important;
        color: #642c33 !important;
    }
    h2, h3, .cl-sub,
    [data-testid="stHeadingWithActionElements"] h2,
    [data-testid="stHeadingWithActionElements"] h3 {
        font-family: 'Tenor Sans', sans-serif !important;
        color: #642c33 !important;
    }
    [data-testid="stMainBlockContainer"] {
        padding-top: 2.2rem !important;
    }
    [data-baseweb="input"],
    [data-baseweb="base-input"],
    [data-baseweb="input"] input,
    [data-baseweb="base-input"] input,
    [data-testid="stNumberInputStepUp"],
    [data-testid="stNumberInputStepDown"],
    button[kind="secondary"],
    button[kind="secondaryFormSubmit"] {
        background-color: #ffffff !important;
    }
    [data-baseweb="input"] {
        border: 1px solid rgba(100, 44, 51, 0.2) !important;
    }
    [data-testid="stForm"] {
        background-color: #ffffff !important;
        border: 1px solid rgba(100, 44, 51, 0.22) !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 14px rgba(100, 44, 51, 0.05) !important;
    }
    [data-testid="stAppViewContainer"] {
        background-color: #fbf7e8;
        color: #642c33;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background-color: #642c33;
        border-right: 1px solid rgba(100, 44, 51, 0.35);
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        padding-top: 0.75rem !important;
        padding-bottom: 0.75rem !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] {
        margin-bottom: 0 !important;
    }
    [data-testid="stSidebarNav"] a {
        border-radius: 10px;
        margin: 6px 14px;
        padding: 0.52rem 1.15rem;
        transition: background 0.15s ease;
    }
    [data-testid="stSidebarNav"] a:hover {
        background-color: rgba(251, 247, 232, 0.14);
    }
    [data-testid="stSidebarNav"] a span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] [data-testid="stIconMaterial"] {
        color: #fbf7e8 !important;
    }
    [data-testid="stSidebarNav"] a[aria-current="page"] {
        background-color: #fbf7e8;
        border: 1px solid #9f6569;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.18);
    }
    [data-testid="stSidebarNav"] a[aria-current="page"],
    [data-testid="stSidebarNav"] a[aria-current="page"] span,
    [data-testid="stSidebarNav"] a[aria-current="page"] p,
    [data-testid="stSidebarNav"] a[aria-current="page"] div {
        color: #642c33 !important;
        font-weight: 700 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(251, 247, 232, 0.22);
    }
    [data-testid="stSidebarNav"] a span {
        font-family: 'Poppins', sans-serif;
        font-size: 0.95rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.01em;
    }
    [data-testid="stSelectbox"] [data-baseweb="select"],
    [data-testid="stSelectbox"] [data-baseweb="select"] *,
    [data-testid="stNumberInput"] div[data-baseweb="input"],
    [data-testid="stNumberInput"] div[data-baseweb="base-input"],
    [data-testid="stNumberInput"] input {
        background-color: #ffffff !important;
    }
    [data-testid="stExpander"] details,
    [data-testid="stExpanderDetails"],
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stVerticalBlockBorderWrapper"] > div,
    [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"],
    [data-testid="stHorizontalBlock"] [data-testid="stMetric"],
    .st-key-chart_budget_card,
    .st-key-chart_budget_card > div,
    .st-key-chart_budget_card [data-testid="stVerticalBlock"],
    [data-testid="stColumn"] [data-testid="stVerticalBlock"]:has([data-testid="stMetric"]),
    [data-testid="stColumn"] [data-testid="stVerticalBlock"] [data-testid="stVerticalBlock"]:has([data-testid="stVegaLiteChart"]),
    [data-testid="stLayoutWrapper"]:has(> [data-testid="stVegaLiteChart"]) > div,
    div:has(> [data-testid="stElementToolbar"] + [data-testid="stVegaLiteChart"]) {
        background-color: #ffffff !important;
        border-radius: 0.5rem;
        overflow: hidden !important;
    }
    [data-testid="stProgress"] [role="progressbar"] > div,
    [data-testid="stProgress"] [role="progressbar"] > div > div,
    [data-testid="stProgress"] [data-baseweb="progress-bar"] > div > div > div,
    [data-testid="stProgress"] > div > div > div > div {
        background-color: #dfb85c !important;
    }
    [data-testid="stMetricDelta"] {
        background-color: #dfb85c !important;
        color: #ffffff !important;
    }
    [data-testid="stMetricDelta"] svg {
        color: #ffffff !important;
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
        background-color: #ffffff !important;
        color: #642c33 !important;
        border: 1px solid #9f6569 !important;
    }
    .st-key-settings_popover button svg {
        display: none !important;
    }
    [data-testid="stSidebarNav"]::before {
        content: "";
        display: block;
        height: 44px;
        margin: 0.9rem 1.1rem 1.35rem;
        background: url("data:image/png;base64,__SIDEBAR_LOGO_B64__") center center / contain no-repeat;
        image-rendering: pixelated;
    }
    </style>
    """.replace("__SIDEBAR_LOGO_B64__", _sidebar_logo_b64),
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

prev_page = st.session_state.get("last_page_title")
if (
    prev_page == "Upload Struk"
    and pg.title != "Upload Struk"
    and st.session_state.get("upload_stage") == "result"
):
    _leave_u_key = st.session_state.get("upload_key")
    _leave_u_mode = st.session_state.get("cfg_mode", "cadangan")
    _leave_res_key = f"{_leave_u_key}_{_leave_u_mode}"
    _leave_df_cur = st.session_state.get(f"df_{_leave_res_key}")
    if _leave_res_key in st.session_state.get("riwayat", {}) or _leave_df_cur is None or _leave_df_cur.empty:
        if _leave_u_key:
            st.session_state.pop(f"lines_{_leave_u_key}", None)
        for k in ("upload_key", "upload_image", "upload_raw_bytes", "upload_filename", "upload_error"):
            st.session_state.pop(k, None)
        st.session_state["upload_stage"] = "initial"
        st.session_state["upload_reset_counter"] = st.session_state.get("upload_reset_counter", 0) + 1
    else:
        @st.dialog("⚠️ Simpan struk ke histori?")
        def _confirm_leave_upload():
            st.markdown(
                """
                <style>
                [data-testid="stDialog"] button[kind="primary"] {
                    background-color: #642c33 !important;
                    color: #ffffff !important;
                    border: 1.5px solid #642c33 !important;
                    border-radius: 999px !important;
                }
                [data-testid="stDialog"] button[kind="primary"]:hover {
                    background-color: #4d2026 !important;
                    border-color: #4d2026 !important;
                }
                [data-testid="stDialog"] button[kind="secondary"] {
                    background-color: #f6ecdb !important;
                    color: #6b574b !important;
                    border: 1.5px solid transparent !important;
                    border-radius: 999px !important;
                }
                [data-testid="stDialog"] button[kind="secondary"]:hover {
                    background-color: #e6d8c3 !important;
                    color: #642c33 !important;
                }
                </style>
                <div style="background:#fdf8ee; border:1px solid #e6d8c3; border-left:5px solid #642c33; border-radius:12px; padding:0.9rem 1.1rem; margin-bottom:1rem; font-family:'Poppins',sans-serif; font-size:0.92rem; color:#642c33;">
                    Apakah Anda ingin menyimpan struk ini ke histori sebelum berpindah halaman?
                </div>
                """,
                unsafe_allow_html=True,
            )
            c_ya, c_tidak = st.columns(2)
            with c_ya:
                if st.button("Ya", key="nav_dlg_yes", type="primary", use_container_width=True):
                    u_key = st.session_state.get("upload_key")
                    u_mode = st.session_state.get("cfg_mode", "cadangan")
                    res_key = f"{u_key}_{u_mode}"
                    df_cur = st.session_state.get(f"df_{res_key}")
                    tgl_cur = st.session_state.get(f"tgl_{res_key}")
                    if df_cur is not None and not df_cur.empty:
                        riw = st.session_state.setdefault("riwayat", {})
                        tgl_str = tgl_cur.isoformat() if tgl_cur else date.today().isoformat()
                        riw[res_key] = df_cur[["item", "kategori", "jenis", "harga"]].assign(
                            struk=str(res_key)[:40], tanggal=tgl_str
                        )
                        save_struk(res_key, riw[res_key])
                    if u_key:
                        st.session_state.pop(f"lines_{u_key}", None)
                    for k in ("upload_key", "upload_image", "upload_raw_bytes", "upload_filename", "upload_error"):
                        st.session_state.pop(k, None)
                    st.session_state["upload_stage"] = "initial"
                    st.session_state["upload_reset_counter"] = st.session_state.get("upload_reset_counter", 0) + 1
                    st.toast("✅ Struk tersimpan di histori.")
                    st.rerun()
            with c_tidak:
                if st.button("Tidak", key="nav_dlg_no", type="secondary", use_container_width=True):
                    u_key = st.session_state.get("upload_key")
                    if u_key:
                        st.session_state.pop(f"lines_{u_key}", None)
                    for k in ("upload_key", "upload_image", "upload_raw_bytes", "upload_filename", "upload_error"):
                        st.session_state.pop(k, None)
                    st.session_state["upload_stage"] = "initial"
                    st.session_state["upload_reset_counter"] = st.session_state.get("upload_reset_counter", 0) + 1
                    st.rerun()

        _confirm_leave_upload()

st.session_state["last_page_title"] = pg.title
pg.run()
