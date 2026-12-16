"""CartLens Struk: halaman interaktif untuk demo.

Pengunjung mengetik belanjaannya satu per satu, struk lucu tercetak langsung di layar, lalu
barang-barangnya diklasifikasikan seperti biasa (kategori + kebutuhan/keinginan) dan bisa disimpan
ke "Ringkasan bulanan" di halaman utama.

Cara pasang: taruh file ini di folder `pages/` di samping app.py. Streamlit otomatis memunculkannya
di menu kiri. Tidak perlu mengubah app.py.
Butuh modul repo: modeling.py, budget_utils.py (dan data/labeled_9kat_final.csv untuk melatih model).
"""
import base64
import html
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # supaya modul di folder utama bisa diimpor
import modeling  # noqa: E402
from supabase_utils import save_struk  # noqa: E402
from budget_utils import JENIS_OPTIONS, default_jenis, jenis_pakai, rp  # noqa: E402

KUNCI = "cl_"                      # awalan semua kunci session_state halaman ini
MODE_AWAL = os.environ.get("CARTLENS_MODE", modeling.MODE_DEFAULT)

PAKET = {
    "Makan siang": [("nasi goreng spesial", 1, 25000), ("es teh manis", 1, 5000)],
    "Mampir minimarket": [("aqua 600ml", 2, 4000), ("tisu paseo", 1, 15000), ("paracetamol", 1, 5000)],
    "Akhir pekan": [("tiket bioskop xxi", 2, 50000), ("gojek ride", 2, 18000), ("popcorn caramel", 1, 40000)],
    "Tagihan bulanan": [("token pln 100.000", 1, 102000), ("pulsa telkomsel 50rb", 1, 51000)],
    "Belanja online": [("charger type c", 1, 85000), ("kaos polos hitam", 2, 60000), ("serum niacinamide", 1, 75000)],
}
PAKET_INFO = {
    "Makan siang": ("🍜 Makan siang", "makan_siang"),
    "Mampir minimarket": ("🏪 Minimarket", "minimarket"),
    "Akhir pekan": ("🎬 Nonton bioskop", "akhir_pekan"),
    "Tagihan bulanan": ("💡 Bayar tagihan", "tagihan"),
    "Belanja online": ("🛍️ Belanja online", "belanja_online"),
}
EMOJI = {"makanan_minuman": "🍜", "transportasi": "🚗", "kesehatan": "💊", "hiburan": "🎮", "tagihan": "💡",
         "perawatan_diri": "🧴", "elektronik_gadget": "📱", "rumah_tangga": "🏠", "lainnya": "📦"}
WARNA = {"makanan_minuman": "#FFE0B2", "transportasi": "#BBDEFB", "kesehatan": "#C8E6C9", "hiburan": "#E1BEE7",
         "tagihan": "#FFF9C4", "perawatan_diri": "#F8BBD0", "elektronik_gadget": "#B2EBF2",
         "rumah_tangga": "#D7CCC8", "lainnya": "#E0E0E0"}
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
KATEGORI_KEY = {v: k for k, v in KATEGORI_LABEL.items()}
PESAN = ["Terima kasih sudah belanja! (◕‿◕)", "Dompetmu aman bersama CartLens ✨", "Struk ini bukan untuk dibuang~ 🧾",
         "Belanja pintar, catat pintar! 🛒", "Sampai jumpa lagi, kasir kangen! 💖"]

CSS = """
<style>
.cl-ringkas{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:8px 0 12px}
.cl-kartu{border-radius:10px;padding:10px 12px;border:1px solid rgba(0,0,0,.06)}
.cl-kartu-label{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:#555;margin-bottom:2px}
.cl-kartu-nilai{font-size:16px;font-weight:700;color:#1f2937}
.cl-item-head{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:6px}
.cl-item-nama{font-size:15px;font-weight:700;color:#1f2937}
.cl-item-meta{font-size:14px;font-weight:600;color:#374151;white-space:nowrap}
.cl-yakin{display:inline-block;font-size:11px;font-weight:600;background:#eef2ff;color:#4338ca;
  padding:2px 8px;border-radius:999px;margin-left:6px}
.st-key-cl_paket_makan_siang button,
.st-key-cl_paket_minimarket button,
.st-key-cl_paket_akhir_pekan button,
.st-key-cl_paket_tagihan button,
.st-key-cl_paket_belanja_online button{min-height:44px;padding:.35rem .5rem !important;white-space:nowrap;font-size:.86rem !important;transition:background-color .15s ease,border-color .15s ease,color .15s ease}
.st-key-cl_paket_makan_siang button:hover{background:#FFF3E0 !important;border-color:#FB8C00 !important;color:#E65100 !important}
.st-key-cl_paket_minimarket button:hover{background:#E3F2FD !important;border-color:#1E88E5 !important;color:#1565C0 !important}
.st-key-cl_paket_akhir_pekan button:hover{background:#F3E5F5 !important;border-color:#8E24AA !important;color:#6A1B9A !important}
.st-key-cl_paket_tagihan button:hover{background:#FFFDE7 !important;border-color:#FBC02D !important;color:#F57F17 !important}
.st-key-cl_paket_belanja_online button:hover{background:#FCE4EC !important;border-color:#D81B60 !important;color:#AD1457 !important}
.cl-struk{background:#fffdf7;color:#2b2b2b;font-family:'Courier New',ui-monospace,monospace;font-size:12.5px;
  line-height:1.4;padding:14px 16px 24px;max-width:320px;margin:0 auto;border-radius:5px 5px 0 0;
  box-shadow:0 8px 22px rgba(0,0,0,.2);position:relative;border-top:5px solid #9f6569}
.cl-logo{text-align:center;font-size:21px;font-weight:800;letter-spacing:1.5px;color:#d6336c}
.cl-tag{text-align:center;font-size:12px;color:#777;margin-bottom:6px}
.cl-garis{border:none;border-top:2px dashed #b9b4a6;margin:8px 0}
.cl-meta{display:flex;justify-content:space-between;font-size:12px;color:#555}
.cl-baris{display:flex;justify-content:space-between;gap:10px}
.cl-nama{font-weight:700;word-break:break-word}
.cl-detail{font-size:12px;color:#777}
.cl-total{font-size:15px;font-weight:800}
.cl-pil{display:inline-block;font-size:11px;padding:1px 8px;border-radius:999px;margin-top:2px;color:#333}
.cl-barcode{height:28px;margin:8px auto 2px;width:70%;
  background:repeating-linear-gradient(90deg,#2b2b2b 0 2px,transparent 2px 4px,#2b2b2b 4px 5px,transparent 5px 9px,#2b2b2b 9px 12px,transparent 12px 14px)}
.cl-no{text-align:center;font-size:11px;color:#777;letter-spacing:3px}
.cl-pesan{text-align:center;margin-top:8px;font-size:12px}
.cl-cap{position:absolute;right:14px;top:62px;transform:rotate(-12deg);border:3px solid #2f9e44;color:#2f9e44;
  font-weight:800;font-size:12px;padding:2px 8px;border-radius:6px;opacity:.85}
.cl-kosong{text-align:center;color:#999;padding:18px 0}
.cl-mat{background-size:100% 100%;background-repeat:no-repeat;background-position:center;padding:72px 44px 76px;max-width:440px;margin:0 auto;border-radius:6px;box-shadow:0 10px 28px rgba(0,0,0,.14)}
.cl-judul-logo{height:76px;width:auto;display:block;margin:-10px 0 8px;image-rendering:pixelated}
[data-testid="stMainBlockContainer"]{padding-top:2.2rem !important}
[data-testid="stAppViewContainer"]{background-color:#fbf7e8;color:#642c33}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background-color:#642c33;border-right:1px solid rgba(100,44,51,.35)}
[data-testid="stSidebarNav"] a{border-radius:10px;margin:2px 8px;transition:background .15s ease}
[data-testid="stSidebarNav"] a:hover{background-color:rgba(251,247,232,.14)}
[data-testid="stSidebarNav"] a span,[data-testid="stSidebar"] label,[data-testid="stSidebar"] p,[data-testid="stSidebar"] [data-testid="stIconMaterial"]{color:#fbf7e8 !important}
[data-testid="stSidebarNav"] a[aria-current="page"]{background-color:#fbf7e8;border:1px solid #9f6569;box-shadow:0 2px 8px rgba(0,0,0,.18)}
[data-testid="stSidebarNav"] a[aria-current="page"],[data-testid="stSidebarNav"] a[aria-current="page"] span,[data-testid="stSidebarNav"] a[aria-current="page"] p,[data-testid="stSidebarNav"] a[aria-current="page"] div{color:#642c33 !important;font-weight:700 !important}
[data-testid="stSidebar"] hr{border-color:rgba(251,247,232,.22)}
h2,h3,[data-testid="stHeadingWithActionElements"] h2,[data-testid="stHeadingWithActionElements"] h3{color:#642c33 !important}
.cl-struk-logo{height:38px;width:auto;display:inline-block;vertical-align:middle;margin-bottom:2px;image-rendering:pixelated}
</style>
"""


_ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
_MAT_PATH = _ASSETS_DIR / "gingham_receipt_mat.jpg"
_LOGO_PATH = _ASSETS_DIR / "cartlens_pixel_lace.png"


@st.cache_data
def _asset_data_uri(path_str: str, mime: str, mtime: float) -> str:
    return f"data:{mime};base64," + base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def _asset_uri(p: Path, mime: str) -> str:
    return _asset_data_uri(str(p), mime, p.stat().st_mtime) if p.exists() else ""


def _zigzag(gigi: int = 22) -> str:
    """clip-path dengan tepi bawah bergerigi seperti sobekan kertas struk."""
    titik = ["0 0", "100% 0"]
    for i in range(gigi, -1, -1):
        x = i * 100 / gigi
        titik.append(f"{x:.2f}% {'100%' if i % 2 == 0 else '96%'}")
    return "polygon(" + ",".join(titik) + ")"


def nama_kategori(k: str) -> str:
    s = str(k).strip()
    return KATEGORI_LABEL.get(s, s.replace("_", " ").title())


def struk_html(items, no, tanggal, kategori=None, selesai=False) -> str:
    """items: list of dict(nama, qty, harga). kategori: list nama kategori sejajar dengan items (opsional)."""
    if not items:
        isi = '<div class="cl-kosong">Struk masih kosong.<br>Pilih contoh di kiri atau tambah barang sendiri 🛒</div>'
        total = 0
    else:
        baris = []
        total = 0
        for i, it in enumerate(items):
            jumlah = int(it["qty"]) * int(it["harga"])
            total += jumlah
            pil = ""
            if kategori is not None:
                k = kategori[i]
                pil = (f'<div><span class="cl-pil" style="background:{WARNA.get(k, "#E0E0E0")}">'
                       f'{EMOJI.get(k, "📦")} {html.escape(nama_kategori(k))}</span></div>')
            baris.append(
                f'<div class="cl-baris"><div><div class="cl-nama">{html.escape(str(it["nama"]).upper())}</div>'
                f'<div class="cl-detail">{int(it["qty"])} x {rp(it["harga"])}</div>{pil}</div>'
                f'<div>{rp(jumlah)}</div></div>')
        isi = "".join(baris)
    cap = '<div class="cl-cap">TERANALISIS ✓</div>' if selesai and items else ""
    n = sum(int(i["qty"]) for i in items)
    logo_uri = _asset_uri(_LOGO_PATH, "image/png")
    logo_html = f'<img class="cl-struk-logo" src="{logo_uri}" alt="CartLens">' if logo_uri else "🛒 CartLens"
    struk = (
        f'<div class="cl-struk" style="clip-path:{_zigzag()}">{cap}'
        f'<div class="cl-logo">{logo_html}</div><div class="cl-tag">buat struk secara interaktif</div>'
        '<hr class="cl-garis">'
        f'<div class="cl-meta"><span>No. {no:04d}</span><span>{html.escape(str(tanggal))}</span></div>'
        '<div class="cl-meta"><span>Kasir: Caren Cat-Lens</span><span>Meja: 15</span></div>'
        f'<hr class="cl-garis">{isi}<hr class="cl-garis">'
        f'<div class="cl-baris"><span>{len(items)} jenis · {n} pcs</span></div>'
        f'<div class="cl-baris cl-total"><span>TOTAL</span><span>{rp(total)}</span></div>'
        '<hr class="cl-garis"><div class="cl-barcode"></div>'
        f'<div class="cl-no">{no:07d}</div>'
        f'<div class="cl-pesan">{PESAN[(no + len(items)) % len(PESAN)]}</div></div>'
    )
    mat = _asset_uri(_MAT_PATH, "image/jpeg")
    if mat:
        return f'<div class="cl-mat" style="background-image:url(\'{mat}\')">{struk}</div>'
    return struk


def klasifikasi(items, bundle, ambang) -> pd.DataFrame:
    pr = modeling.prediksi(bundle, [i["nama"] for i in items], ambang)
    rows = []
    for it, (kat, yakin) in zip(items, pr[["kategori", "keyakinan"]].itertuples(index=False)):
        rows.append({"item": it["nama"], "kategori": nama_kategori(kat), "jenis": default_jenis(kat),
                     "harga": int(it["qty"]) * int(it["harga"]), "keyakinan": float(yakin)})
    return pd.DataFrame(rows, columns=["item", "kategori", "jenis", "harga", "keyakinan"])


def _ss(nama, default):
    return st.session_state.setdefault(KUNCI + nama, default)


@st.cache_resource(show_spinner="Menyiapkan model (pertama kali beberapa detik)...")
def muat_model(mode):
    return modeling.muat_atau_latih(mode=mode)


def main():
    try:
        st.set_page_config(page_title="CartLens Struk", page_icon="🧾", layout="wide")
    except st.errors.StreamlitAPIException:
        pass
    st.markdown(CSS, unsafe_allow_html=True)
    logo_uri = _asset_uri(_LOGO_PATH, "image/png")
    if logo_uri:
        st.markdown(f'<img class="cl-judul-logo" src="{logo_uri}" alt="CartLens">', unsafe_allow_html=True)
    else:
        st.title("🛒 CartLens", anchor=False)
    st.caption("Catat belanjaanmu, biar CartLens yang pilah kategori dan kebutuhannya.")

    st.session_state.setdefault("cfg_mode", "cadangan" if MODE_AWAL == "cadangan" else "kelas")
    st.session_state.setdefault("cfg_ambang", float(modeling.AMBANG_DEFAULT))

    mode = st.session_state["cfg_mode"]
    ambang = st.session_state["cfg_ambang"]
    try:
        bundle = muat_model(mode)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    keranjang = _ss("keranjang", [])
    no = _ss("no", 1)
    tanggal = _ss("tanggal", date.today())
    hasil = _ss("hasil", None)

    kiri, kanan = st.columns([1, 1.15])

    # ---------------- Tahap 1: isi struk ----------------
    if hasil is None:
        with kiri:
            st.subheader("Selamat datang di kasir kami!", anchor=False)
            st.caption("Klik salah satu contoh untuk langsung coba:")
            paket_keys = list(PAKET)
            for row_keys in (paket_keys[:3], paket_keys[3:]):
                cols = st.columns(len(row_keys))
                for col, nama_paket in zip(cols, row_keys):
                    label, slug = PAKET_INFO.get(nama_paket, (nama_paket, nama_paket.lower().replace(" ", "_")))
                    if col.button(label, key=f"{KUNCI}paket_{slug}", use_container_width=True):
                        keranjang.extend({"nama": n, "qty": q, "harga": h} for n, q, h in PAKET[nama_paket])
                        st.rerun()

            with st.form(KUNCI + "form", clear_on_submit=True):
                nama = st.text_input("Nama barang", placeholder="Contoh: kopi susu, nasi goreng")
                c1, c2 = st.columns(2)
                with c1:
                    qty = st.number_input("Jumlah", min_value=1, max_value=99, value=1, step=1)
                with c2:
                    harga = st.number_input("Harga satuan (Rp)", min_value=0, value=10000, step=500)
                tambah = st.form_submit_button("➕ Tambah ke struk", type="secondary", use_container_width=True)
            if tambah:
                if nama.strip():
                    keranjang.append({"nama": nama.strip(), "qty": int(qty), "harga": int(harga)})
                    st.rerun()
                else:
                    st.warning("Isi nama barang dulu ya.")

            a, b = st.columns(2)
            with a:
                if st.button("↩ Hapus terakhir", disabled=not keranjang, key=KUNCI + "undo",
                             use_container_width=True):
                    keranjang.pop()
                    st.rerun()
            with b:
                if st.button("🗑️ Kosongkan", disabled=not keranjang, key=KUNCI + "kosong",
                             use_container_width=True):
                    keranjang.clear()
                    st.rerun()

            st.date_input("🗓️ Tanggal struk", value=tanggal, key=KUNCI + "tanggal_input")

            label_cetak = f"🧾 Analisis Struk ({len(keranjang)} item)" if keranjang else "🧾 Analisis Struk"
            if st.button(label_cetak, type="primary", disabled=not keranjang,
                         key=KUNCI + "cetak", use_container_width=True):
                st.session_state[KUNCI + "tanggal"] = st.session_state.get(KUNCI + "tanggal_input", tanggal)
                st.session_state[KUNCI + "hasil"] = klasifikasi(keranjang, bundle, ambang)
                st.session_state[KUNCI + "snapshot"] = [dict(i) for i in keranjang]
                st.rerun()
        with kanan:
            st.markdown(struk_html(keranjang, no, st.session_state.get(KUNCI + "tanggal_input", tanggal)),
                        unsafe_allow_html=True)
        return

    # ---------------- Tahap 2: hasil klasifikasi ----------------
    items = st.session_state[KUNCI + "snapshot"]
    with kiri:
        st.subheader("Hasil Analisis", anchor=False)
        st.caption("Kurang pas? Langsung ubah kategori atau jenis di tiap item, struk ikut berubah.")
        kat_keys = [k for k in KATEGORI_LABEL if k in bundle["kategori"]] + [
            k for k in bundle["kategori"] if k not in KATEGORI_LABEL
        ]
        kat_options = [nama_kategori(k) for k in kat_keys]
        rows_final = []
        for idx, row in hasil.iterrows():
            with st.container(border=True):
                st.markdown(
                    f'<div class="cl-item-head">'
                    f'<span class="cl-item-nama">{html.escape(str(row["item"]))}</span>'
                    f'<span class="cl-item-meta">{rp(row["harga"])}'
                    f'<span class="cl-yakin">{int(round(float(row["keyakinan"]) * 100))}% yakin</span></span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                c_kat, c_jen = st.columns([1.15, 1])
                with c_kat:
                    kat_label = st.selectbox(
                        "Kategori",
                        options=kat_options,
                        index=kat_options.index(row["kategori"]) if row["kategori"] in kat_options else 0,
                        key=f"{KUNCI}kat_{no}_{idx}",
                        label_visibility="collapsed",
                    )
                with c_jen:
                    jen_val = st.segmented_control(
                        "Jenis",
                        options=JENIS_OPTIONS,
                        default=row["jenis"] if row["jenis"] in JENIS_OPTIONS else None,
                        format_func=lambda x: "Kebutuhan" if x == "kebutuhan" else "Keinginan",
                        key=f"{KUNCI}jen_{no}_{idx}",
                        label_visibility="collapsed",
                        width="stretch",
                    )
            raw_k = KATEGORI_KEY.get(kat_label, kat_label)
            rows_final.append({
                "item": row["item"],
                "kategori": raw_k,
                "jenis": jen_val,
                "jenis_pakai": jenis_pakai(raw_k, jen_val),
                "harga": float(row["harga"]),
            })
        final = pd.DataFrame(rows_final)
        per_jenis = final.groupby("jenis_pakai")["harga"].sum()
        st.markdown(
            '<div class="cl-ringkas">'
            f'<div class="cl-kartu" style="background:#ebfbee">'
            f'<div class="cl-kartu-label">Kebutuhan</div>'
            f'<div class="cl-kartu-nilai">{rp(per_jenis.get("kebutuhan", 0))}</div></div>'
            f'<div class="cl-kartu" style="background:#fff0f6">'
            f'<div class="cl-kartu-label">Keinginan</div>'
            f'<div class="cl-kartu-nilai">{rp(per_jenis.get("keinginan", 0))}</div></div>'
            f'<div class="cl-kartu" style="background:#f1f3f5">'
            f'<div class="cl-kartu-label">Belum ditentukan</div>'
            f'<div class="cl-kartu-nilai">{rp(per_jenis.get("belum ditentukan", 0))}</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        kat_sum = final.groupby("kategori", as_index=False)["harga"].sum()
        kat_sum["label"] = kat_sum["kategori"].map(nama_kategori)
        kat_sum["warna"] = kat_sum["kategori"].map(lambda k: WARNA.get(k, "#E0E0E0"))
        try:
            import altair as alt
            chart = (
                alt.Chart(kat_sum)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("harga:Q", title="Total (Rp)"),
                    y=alt.Y("label:N", sort="-x", title=None),
                    color=alt.Color(
                        "kategori:N",
                        scale=alt.Scale(domain=kat_sum["kategori"].tolist(), range=kat_sum["warna"].tolist()),
                        legend=None,
                    ),
                    tooltip=["label:N", alt.Tooltip("harga:Q", format=",.0f", title="Total (Rp)")],
                )
                .properties(height=max(140, 36 * len(kat_sum)))
                .configure_axis(labelFont="Poppins", titleFont="Poppins")
            )
            st.altair_chart(chart, use_container_width=True)
        except Exception:  # noqa: BLE001
            st.bar_chart(kat_sum.set_index("label")["harga"])

        s1, s2 = st.columns(2)
        with s1:
            if st.button("💾 Simpan ke Riwayat", type="primary", key=KUNCI + "simpan",
                         use_container_width=True):
                riw = st.session_state.setdefault("riwayat", {})
                riw[f"cartlens_{no}"] = final[["item", "kategori", "jenis", "harga"]].assign(
                    struk=f"CartLens #{no:04d}", tanggal=st.session_state[KUNCI + "tanggal"].isoformat())
                save_struk(f"cartlens_{no}", riw[f"cartlens_{no}"])
                st.success("Tersimpan! Cek hasilnya di menu **History Bulanan** atau **Insight**.")
        with s2:
            if st.button("🔄 Coba Struk Baru", key=KUNCI + "baru", use_container_width=True):
                st.session_state[KUNCI + "keranjang"] = []
                st.session_state[KUNCI + "hasil"] = None
                st.session_state[KUNCI + "no"] = no + 1
                st.rerun()
    with kanan:
        st.markdown(struk_html(items, no, st.session_state[KUNCI + "tanggal"],
                               kategori=list(final["kategori"]), selesai=True), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
