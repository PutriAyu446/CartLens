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
