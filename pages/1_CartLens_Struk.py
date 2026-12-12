"""CartLens Struk: halaman interaktif untuk demo.

Pengunjung mengetik belanjaannya satu per satu, struk lucu tercetak langsung di layar, lalu
barang-barangnya diklasifikasikan seperti biasa (kategori + kebutuhan/keinginan) dan bisa disimpan
ke "Ringkasan bulanan" di halaman utama.

Cara pasang: taruh file ini di folder `pages/` di samping app.py. Streamlit otomatis memunculkannya
di menu kiri. Tidak perlu mengubah app.py.
Butuh modul repo: modeling.py, budget_utils.py (dan data/labeled_9kat_final.csv untuk melatih model).
"""
import html
import os
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # supaya modul di folder utama bisa diimpor
import modeling  # noqa: E402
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
EMOJI = {"makanan_minuman": "🍜", "transportasi": "🚗", "kesehatan": "💊", "hiburan": "🎮", "tagihan": "💡",
         "perawatan_diri": "🧴", "elektronik_gadget": "📱", "rumah_tangga": "🏠", "lainnya": "📦"}
WARNA = {"makanan_minuman": "#FFE0B2", "transportasi": "#BBDEFB", "kesehatan": "#C8E6C9", "hiburan": "#E1BEE7",
         "tagihan": "#FFF9C4", "perawatan_diri": "#F8BBD0", "elektronik_gadget": "#B2EBF2",
         "rumah_tangga": "#D7CCC8", "lainnya": "#E0E0E0"}
PESAN = ["Terima kasih sudah belanja! (◕‿◕)", "Dompetmu aman bersama CartLens ✨", "Struk ini bukan untuk dibuang~ 🧾",
         "Belanja pintar, catat pintar! 🛒", "Sampai jumpa lagi, kasir kangen! 💖"]

CSS = """
<style>
.cl-judul{font-family:'Courier New',ui-monospace,monospace;font-size:34px;font-weight:800;color:#d6336c;margin:0}
.cl-sub{font-family:'Courier New',ui-monospace,monospace;color:#868e96;margin-bottom:10px}
.cl-struk{background:#fffdf7;color:#2b2b2b;font-family:'Courier New',ui-monospace,monospace;font-size:14px;
  line-height:1.45;padding:18px 20px 30px;max-width:430px;margin:6px auto;border-radius:6px 6px 0 0;
  box-shadow:0 8px 22px rgba(0,0,0,.18);position:relative;border-top:6px solid #ff8fab}
.cl-logo{text-align:center;font-size:26px;font-weight:800;letter-spacing:2px;color:#d6336c}
.cl-tag{text-align:center;font-size:12px;color:#777;margin-bottom:6px}
.cl-garis{border:none;border-top:2px dashed #b9b4a6;margin:8px 0}
.cl-meta{display:flex;justify-content:space-between;font-size:12px;color:#555}
.cl-baris{display:flex;justify-content:space-between;gap:10px}
.cl-nama{font-weight:700;word-break:break-word}
.cl-detail{font-size:12px;color:#777}
.cl-total{font-size:18px;font-weight:800}
.cl-pil{display:inline-block;font-size:11px;padding:1px 8px;border-radius:999px;margin-top:2px;color:#333}
.cl-barcode{height:34px;margin:10px auto 2px;width:70%;
  background:repeating-linear-gradient(90deg,#2b2b2b 0 2px,transparent 2px 4px,#2b2b2b 4px 5px,transparent 5px 9px,#2b2b2b 9px 12px,transparent 12px 14px)}
.cl-no{text-align:center;font-size:11px;color:#777;letter-spacing:3px}
.cl-pesan{text-align:center;margin-top:8px;font-size:13px}
.cl-cap{position:absolute;right:14px;top:70px;transform:rotate(-12deg);border:3px solid #2f9e44;color:#2f9e44;
  font-weight:800;font-size:13px;padding:2px 8px;border-radius:6px;opacity:.85}
.cl-kosong{text-align:center;color:#999;padding:26px 0}
</style>
"""


def _zigzag(gigi: int = 22) -> str:
    """clip-path dengan tepi bawah bergerigi seperti sobekan kertas struk."""
    titik = ["0 0", "100% 0"]
    for i in range(gigi, -1, -1):
        x = i * 100 / gigi
        titik.append(f"{x:.2f}% {'100%' if i % 2 == 0 else '96%'}")
    return "polygon(" + ",".join(titik) + ")"


def nama_kategori(k: str) -> str:
    return str(k).replace("_", " ")


def struk_html(items, no, tanggal, kategori=None, selesai=False) -> str:
    """items: list of dict(nama, qty, harga). kategori: list nama kategori sejajar dengan items (opsional)."""
    if not items:
        isi = '<div class="cl-kosong">Keranjang masih kosong.<br>Ketik belanjaanmu di sebelah kiri 🛒</div>'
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
    cap = '<div class="cl-cap">DIKLASIFIKASI ✓</div>' if selesai and items else ""
    n = sum(int(i["qty"]) for i in items)
    return (
        f'<div class="cl-struk" style="clip-path:{_zigzag()}">{cap}'
        '<div class="cl-logo">🛒 CartLens</div><div class="cl-tag">struk belanja interaktif</div>'
        '<hr class="cl-garis">'
        f'<div class="cl-meta"><span>No. {no:04d}</span><span>{html.escape(str(tanggal))}</span></div>'
        '<div class="cl-meta"><span>Kasir: Lens-chan</span><span>Meja: demo</span></div>'
        f'<hr class="cl-garis">{isi}<hr class="cl-garis">'
        f'<div class="cl-baris"><span>{len(items)} jenis · {n} pcs</span></div>'
        f'<div class="cl-baris cl-total"><span>TOTAL</span><span>{rp(total)}</span></div>'
        '<hr class="cl-garis"><div class="cl-barcode"></div>'
        f'<div class="cl-no">{no:07d}</div>'
        f'<div class="cl-pesan">{PESAN[(no + len(items)) % len(PESAN)]}</div></div>'
    )


def klasifikasi(items, bundle, ambang) -> pd.DataFrame:
    pr = modeling.prediksi(bundle, [i["nama"] for i in items], ambang)
    rows = []
    for it, (kat, yakin, tebak, dialih) in zip(items, pr[["kategori", "keyakinan", "tebakan_model", "dialihkan"]]
                                                .itertuples(index=False)):
        if dialih:
            cek = f"↪ dialihkan ke lainnya (tebakan: {tebak})"
        elif bundle["mode"] == "kelas" and yakin < ambang:
            cek = "⚠️ kurang yakin"
        else:
            cek = "✅"
        rows.append({"item": it["nama"], "kategori": kat, "jenis": default_jenis(kat),
                     "harga": int(it["qty"]) * int(it["harga"]), "keyakinan": float(yakin), "cek": cek})
    return pd.DataFrame(rows, columns=["item", "kategori", "jenis", "harga", "keyakinan", "cek"])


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
    st.markdown('<p class="cl-judul">🛒 CartLens</p><p class="cl-sub">Isi struk belanjamu, lalu lihat '
                'CartLens menebak kategorinya.</p>', unsafe_allow_html=True)

    st.session_state.setdefault("cfg_mode", "cadangan" if MODE_AWAL == "cadangan" else "kelas")
    st.session_state.setdefault("cfg_ambang", float(modeling.AMBANG_DEFAULT))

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
            [data-testid="stSidebar"][aria-expanded="false"] [data-testid="stPopover"] {
                display: none;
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
            st.slider("Ambang keyakinan", 0.1, 0.9, step=0.05, key="cfg_ambang")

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
            st.subheader("1. Kasir: ketik belanjaanmu")
            with st.form(KUNCI + "form", clear_on_submit=True):
                nama = st.text_input("Nama barang", placeholder="mis. es teh manis")
                c1, c2 = st.columns(2)
                with c1:
                    qty = st.number_input("Jumlah", min_value=1, max_value=99, value=1, step=1)
                with c2:
                    harga = st.number_input("Harga satuan (Rp)", min_value=0, value=0, step=500)
                tambah = st.form_submit_button("➕ Masukkan ke keranjang", type="primary")
            if tambah:
                if nama.strip():
                    keranjang.append({"nama": nama.strip(), "qty": int(qty), "harga": int(harga)})
                    st.rerun()
                else:
                    st.warning("Nama barangnya diisi dulu ya.")

            st.caption("Atau tambah paket contoh:")
            pk1, pk2 = st.columns([2, 1])
            with pk1:
                paket = st.selectbox("Paket contoh", list(PAKET), label_visibility="collapsed")
            with pk2:
                if st.button("Tambahkan paket", key=KUNCI + "paket"):
                    keranjang.extend({"nama": n, "qty": q, "harga": h} for n, q, h in PAKET[paket])
                    st.rerun()

            a, b = st.columns(2)
            with a:
                if st.button("↩ Hapus barang terakhir", disabled=not keranjang, key=KUNCI + "undo"):
                    keranjang.pop()
                    st.rerun()
            with b:
                if st.button("🗑️ Kosongkan", disabled=not keranjang, key=KUNCI + "kosong"):
                    keranjang.clear()
                    st.rerun()
            st.date_input("Tanggal struk", value=tanggal, key=KUNCI + "tanggal_input")
            if st.button("🧾 Cetak struk & klasifikasikan", type="primary", disabled=not keranjang,
                         key=KUNCI + "cetak"):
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
        st.subheader("2. Hasil klasifikasi")
        st.caption("Ubah kategori atau jenis kalau tebakannya kurang pas. Struk di sebelah kanan ikut berubah.")
        edited = st.data_editor(
            hasil, key=f"{KUNCI}editor_{no}", num_rows="fixed", use_container_width=True,
            column_config={
                "item": st.column_config.TextColumn("Item", disabled=True),
                "kategori": st.column_config.SelectboxColumn("Kategori", options=bundle["kategori"]),
                "jenis": st.column_config.SelectboxColumn("Jenis", options=JENIS_OPTIONS,
                                                          help="Pilih kebutuhan atau keinginan."),
                "harga": st.column_config.NumberColumn("Total (Rp)", min_value=0, step=500, format="%d"),
                "keyakinan": st.column_config.NumberColumn("Keyakinan", disabled=True),
                "cek": st.column_config.TextColumn("Status", disabled=True),
            })
        final = edited.copy()
        final["jenis_pakai"] = [jenis_pakai(k, j) for k, j in zip(final["kategori"], final["jenis"])]
        final["harga"] = pd.to_numeric(final["harga"], errors="coerce").fillna(0)
        per_jenis = final.groupby("jenis_pakai")["harga"].sum()
        st.caption("Kebutuhan " + rp(per_jenis.get("kebutuhan", 0)) + " · Keinginan " + rp(per_jenis.get("keinginan", 0))
                   + " · Belum ditentukan " + rp(per_jenis.get("belum ditentukan", 0)))
        st.bar_chart(final.groupby("kategori")["harga"].sum())
        s1, s2 = st.columns(2)
        with s1:
            if st.button("💾 Simpan ke ringkasan bulanan", type="primary", key=KUNCI + "simpan"):
                riw = st.session_state.setdefault("riwayat", {})
                riw[f"cartlens_{no}"] = final[["item", "kategori", "jenis", "harga"]].assign(
                    struk=f"CartLens #{no:04d}", tanggal=st.session_state[KUNCI + "tanggal"].isoformat())
                st.success("Tersimpan! Buka menu **History Bulanan** atau **Insight** di sidebar.")
        with s2:
            if st.button("🆕 Struk baru", key=KUNCI + "baru"):
                st.session_state[KUNCI + "keranjang"] = []
                st.session_state[KUNCI + "hasil"] = None
                st.session_state[KUNCI + "no"] = no + 1
                st.rerun()
    with kanan:
        st.markdown(struk_html(items, no, st.session_state[KUNCI + "tanggal"],
                               kategori=list(final["kategori"]), selesai=True), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
