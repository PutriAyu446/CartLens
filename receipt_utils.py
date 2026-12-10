"""Fungsi bantu: rapikan hasil OCR menjadi baris, lalu ambil item belanja saja.
Tidak butuh streamlit/easyocr, jadi mudah diuji sendiri."""
import re

# Baris yang BUKAN item (total, pajak, kasir, alamat, dll.)
NOISE_WORDS = [
    "total", "subtotal", "sub total", "grand", "service", "servis", "pb1", "ppn",
    "pajak", "tax", "rounding", "pembulatan", "diskon", "discount", "potongan",
    "tunai", "cash", "kembali", "kembalian", "change", "bayar", "pembayaran",
    "payment", "metode", "qris", "debit", "kredit", "transfer", "kasir", "cashier",
    "tanggal", "date", "waktu", "time", "jam", "meja", "table", "pax", "telp",
    "telepon", "phone", "jl", "jalan", "alamat", "nomor", "info", "purpose",
    "tipe", "pelanggan", "customer", "terima kasih", "thank", "lunas", "paid",
    "items", "item", "struk", "invoice", "npwp", "wifi", "password", "poin",
    "point", "voucher", "download", "collect", "inclusive", "dine", "takeaway",
    "take away", "order", "pesanan", "transaksi", "pembelian", "no", "qty",
    "received", "receive", "tendered", "pbi", "pbl", "pb 1", "grand total",
]
NOISE_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in NOISE_WORDS) + r")\b", re.I)

# Harga: "Rp14.000", "69.000", "1,250,000" (wajib ada Rp atau pemisah ribuan)
PRICE_RE = re.compile(r"(?:rp\.?\s*(\d+(?:[.,]\d{3})*))|(\d{1,3}(?:[.,]\d{3})+)", re.I)
# Baris jumlah: "2x @30.000", "2 x @Rp7.000", "1X"
QTY_RE = re.compile(r"^\s*[\dIl|O]{1,3}\s*[xX×]\s*(?=[@#\d]|rp\b)", re.I)  # "1x", "2 x", "Ix" (OCR salah baca 1)


def is_qty_line(line: str) -> bool:
    """Baris jumlah/harga: diawali "2x" dan memuat harga atau tanda @ / #."""
    return bool(QTY_RE.match(line)) and bool(PRICE_RE.search(line) or re.search(r"[@#]", line))


def _to_int(s: str) -> int:
    return int(re.sub(r"[.,]", "", s))


def last_price(text: str):
    """Harga terakhir di sebuah baris (biasanya total per item)."""
    found = PRICE_RE.findall(text)
    if not found:
        return None
    a, b = found[-1]
    return _to_int(a or b)


def group_lines(results, y_tol=0.6):
    """results: keluaran easyocr.readtext -> [(bbox, teks, confidence), ...].
    Teks yang sebaris (posisi y mirip) digabung jadi satu baris, urut kiri ke kanan."""
    boxes = []
    for bbox, text, conf in results:
        ys = [p[1] for p in bbox]
        xs = [p[0] for p in bbox]
        boxes.append({"x": min(xs), "cy": sum(ys) / len(ys),
                      "h": max(ys) - min(ys), "t": str(text).strip()})
    boxes.sort(key=lambda b: b["cy"])
    lines, cur = [], []
    for b in boxes:
        if cur:
            ref_cy = sum(c["cy"] for c in cur) / len(cur)
            ref_h = sum(c["h"] for c in cur) / len(cur)
            if abs(b["cy"] - ref_cy) > y_tol * max(ref_h, 1):
                lines.append(cur)
                cur = []
        cur.append(b)
    if cur:
        lines.append(cur)
    return [" ".join(c["t"] for c in sorted(l, key=lambda b: b["x"])) for l in lines]


def normalize_lines(lines):
    """Rapikan kesalahan umum EasyOCR sebelum diparse (tidak mengubah jumlah baris).
    - spasi sebelum pemisah ribuan: "69 .000" -> "69.000"
    - tanda @ salah baca jadi 0 di depan harga satuan: "1x 069.000" -> "1x @69.000"
    - kurung/pipa di tengah kata salah baca huruf l: "Tota]" -> "Total"
    - huruf o/O di antara angka salah baca nol: "190.0oo" -> "190.000"
    - "1x" salah baca "Ix"/"lx" di awal baris"""
    out = []
    for raw in lines:
        t = raw
        t = re.sub(r"(?<=[A-Za-z])[\]|](?=\s|$|[A-Za-z])", "l", t)       # Tota] -> Total
        t = re.sub(r"(?<=\d)\s+(?=[.,]\d{3}\b)", "", t)                   # 69 .000 -> 69.000
        t = re.sub(r"(?<=[.,0-9])[oO](?=[oO0-9]|\b)", "0", t)               # 190.0oo -> 190.000
        t = re.sub(r"^\s*[Il|]\s*[xX×]\s*0(?=\d{2}[.,]\d{3})", "1x @", t)  # Ix 069.000 -> 1x @69.000
        t = re.sub(r"^\s*[Il|]\s*[xX×]\b", "1x", t)
        out.append(t)
    return out


def clean_name(text: str) -> str:
    s = PRICE_RE.sub(" ", text)
    s = re.sub(r"\brp\b\.?", " ", s, flags=re.I)
    s = re.sub(r"@\s*", " ", s)
    s = re.sub(r"^\s*\d+\s*[x×]?\s+", "", s, flags=re.I)  # "2x " / "1 " di depan
    s = re.sub(r"[^A-Za-z0-9 '&+\-/().]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return re.sub(r"(\s+\d{1,2})+$", "", s)  # buang angka qty di ujung ("aqua 600ml 1")


def _letters(s: str) -> int:
    return sum(ch.isalpha() for ch in s)


# Penanda awal bagian bawah struk (rincian total & pembayaran). Dicocokkan di AWAL baris saja,
# supaya item bernama mirip ("Total Energy Drink") tidak ikut terpotong.
# OCR sering salah baca "PB1" jadi "PBI"/"PBl", jadi semua varian dimasukkan.
FOOTER_RE = re.compile(
    r"^\W*(?:sub\s*total|grand\s*total|total|ppn|pb\s*[1il]|pajak|tax|"
    r"received|receive|tendered|tunai|cash|bayar|pembayaran|payment|kembali|kembalian|change)\b", re.I)


def footer_start(lines):
    """Indeks baris pertama bagian bawah struk (subtotal/total/ppn/received/dst.), atau None.
    Syarat: baris penanda memuat harga, atau baris sesudahnya hanya angka harga.
    Syarat harga ini mencegah nama toko seperti "Total Buah Segar" dianggap bagian bawah."""
    for i, raw in enumerate(lines):
        if not FOOTER_RE.match(raw.strip()):
            continue
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if last_price(raw) is not None or (last_price(nxt) is not None and _letters(clean_name(nxt)) < 3):
            return i
    return None


def parse_items(lines, potong_footer: bool = True):
    """Ambil item dari baris-baris struk. Mengembalikan list dict {item, harga}.

    potong_footer=True: semua baris mulai dari penanda total pertama (subtotal, total, ppn, pb1,
    received, tunai, dst.) dibuang, jadi sisa pembayaran/promo di bawahnya tidak ikut terbaca,
    berapa pun jumlah item di struk (1 item pun aman). Kalau pemotongan menghasilkan 0 item,
    dipakai seluruh baris (perilaku lama)."""
    if potong_footer:
        cut = footer_start(lines)
        if cut is not None:
            hasil = _parse_block(lines[:cut])
            if hasil:
                return hasil
    return _parse_block(lines)


def _parse_block(lines):
    items = []
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line or line.startswith(">>") or is_qty_line(line):
            continue
        if NOISE_RE.search(line):
            continue
        name = clean_name(line)
        if _letters(name) < 3:
            continue
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        price_here = last_price(line)
        nxt_price = last_price(nxt)
        if is_qty_line(nxt):
            # gaya: nama di satu baris, "2x @30.000   60.000" di baris berikutnya
            items.append({"item": name, "harga": last_price(nxt) or 0})
        elif price_here is not None:
            # gaya: nama dan harga di baris yang sama
            items.append({"item": name, "harga": price_here})
        elif nxt_price is not None and _letters(clean_name(nxt)) < 3:
            # gaya: nama di satu baris, baris berikutnya hanya angka harga
            items.append({"item": name, "harga": nxt_price})
    return items


def parse_manual_text(text: str):
    """Mode ketik manual: satu baris = satu item, harga di akhir boleh ditulis."""
    items = []
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        name = clean_name(raw) or raw.lower()
        items.append({"item": name, "harga": last_price(raw) or 0})
    return items
