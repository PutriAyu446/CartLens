"""Helper opsional untuk menyimpan dan memuat riwayat belanja dari Supabase."""
import os

import pandas as pd
import streamlit as st

TABLE_NAME = "riwayat_belanja"


def _get_client():
    """Buat client Supabase jika package dan credentials tersedia; jika tidak, kembalikan None."""
    try:
        from supabase import create_client
    except ImportError:
        return None

    url = os.environ.get("SUPABASE_URL") or st.secrets.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY") or st.secrets.get("SUPABASE_KEY")
    if not url or not key:
        return None
    return create_client(url, key)


def load_riwayat() -> dict[str, pd.DataFrame]:
    """Muat semua riwayat dari Supabase, dikelompokkan per struk_key."""
    client = _get_client()
    if client is None:
        return {}
    try:
        res = client.table(TABLE_NAME).select("struk_key, item, kategori, jenis, harga, struk, tanggal").execute()
        rows = res.data or []
        if not rows:
            return {}
        df = pd.DataFrame(rows)
        riwayat = {}
        for k, grp in df.groupby("struk_key", sort=False):
            riwayat[str(k)] = grp[["item", "kategori", "jenis", "harga", "struk", "tanggal"]].reset_index(drop=True)
        return riwayat
    except Exception as e:  # noqa: BLE001
        st.warning(f"Gagal memuat riwayat dari Supabase: {e}")
        return {}


def save_struk(struk_key: str, df: pd.DataFrame) -> bool:
    """Simpan (atau ganti) satu struk ke Supabase. Mengembalikan True jika berhasil."""
    client = _get_client()
    if client is None or df.empty:
        return False
    try:
        key_str = str(struk_key)
        client.table(TABLE_NAME).delete().eq("struk_key", key_str).execute()
        records = []
        for _, row in df.iterrows():
            records.append({
                "struk_key": key_str,
                "item": str(row["item"]),
                "kategori": str(row["kategori"]),
                "jenis": str(row["jenis"]),
                "harga": float(pd.to_numeric(row["harga"], errors="coerce") or 0),
                "struk": str(row.get("struk", key_str))[:40],
                "tanggal": str(row.get("tanggal", "")),
            })
        client.table(TABLE_NAME).insert(records).execute()
        return True
    except Exception as e:  # noqa: BLE001
        st.warning(f"Gagal menyimpan ke Supabase: {e}")
        return False


def load_penghasilan() -> dict[str, int]:
    """Muat penghasilan bulanan per bulan (YYYY-MM) dari Supabase."""
    client = _get_client()
    if client is None:
        return {}
    try:
        res = client.table("penghasilan_bulanan").select("bulan, jumlah").execute()
        return {str(r["bulan"]): int(r["jumlah"]) for r in (res.data or [])}
    except Exception:  # noqa: BLE001
        return {}


def save_penghasilan(bulan: str, jumlah: int) -> bool:
    """Simpan atau perbarui penghasilan untuk bulan tertentu (YYYY-MM) di Supabase."""
    client = _get_client()
    if client is None:
        return False
    try:
        client.table("penghasilan_bulanan").delete().eq("bulan", str(bulan)).execute()
        client.table("penghasilan_bulanan").insert({"bulan": str(bulan), "jumlah": int(jumlah)}).execute()
        return True
    except Exception:  # noqa: BLE001
        return False


def clear_riwayat() -> bool:
    """Hapus semua riwayat di Supabase."""
    client = _get_client()
    if client is None:
        return False
    try:
        client.table(TABLE_NAME).delete().neq("struk_key", "").execute()
        return True
    except Exception as e:  # noqa: BLE001
        st.warning(f"Gagal menyimpan ke Supabase: {e}")
        return False


def load_penghasilan() -> dict[str, int]:
    """Muat penghasilan bulanan per bulan (YYYY-MM) dari Supabase."""
    client = _get_client()
    if client is None:
        return {}
    try:
        res = client.table("penghasilan_bulanan").select("bulan, jumlah").execute()
        return {str(r["bulan"]): int(r["jumlah"]) for r in (res.data or [])}
    except Exception:  # noqa: BLE001
        return {}


def save_penghasilan(bulan: str, jumlah: int) -> bool:
    """Simpan atau perbarui penghasilan untuk bulan tertentu (YYYY-MM) di Supabase."""
    client = _get_client()
    if client is None:
        return False
    try:
        client.table("penghasilan_bulanan").delete().eq("bulan", str(bulan)).execute()
        client.table("penghasilan_bulanan").insert({"bulan": str(bulan), "jumlah": int(jumlah)}).execute()
        return True
    except Exception:  # noqa: BLE001
        return False
