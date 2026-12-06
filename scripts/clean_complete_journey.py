"""Clean dunnhumby The Complete Journey into a receipt table.

The cleaned table is written to data/processed/ and the summaries to results/.
The working calendar is built from the day index, because the source file
has only DAY 1-711 and no store date.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
DAY_ONE = pd.Timestamp("2022-01-01")

# Departments that are not merchandise for a display list.
NON_MERCH = {
    "KIOSK-GAS",
    "MISC SALES TRAN",
    "MISC. TRANS.",
    "TRAVEL & LEISUR",
    "COUP/STR & MFG",
    "AUTOMOTIVE",
    "GM MERCH EXP",
    "CNTRL/STORE SUP",
    "POSTAL CENTER",
    "PHOTO",
    "RX",
    "MEAT-WHSE",
    "PHARMACY SUPPLY",
    "VIDEO RENTAL",
    "PROD-WHS SALES",
    "VIDEO",
    "CHARITABLE CONT",
    "ELECT &PLUMBING",
}


def clock(value: int) -> str:
    """Format a source clock integer as HH:MM:SS.

    Args:
        value: Transaction time as an integer, such as 1305 for 13:05.

    Returns:
        A zero-padded clock string with seconds set to 00.
    """
    hour, minute = divmod(int(value), 100)
    return f"{hour:02d}:{minute:02d}:00"


def main() -> None:
    """Read the two source files, drop non-merchandise rows, and write the cleaned table."""
    tx = pd.read_csv(RAW / "transaction_data.csv")
    prod = pd.read_csv(
        RAW / "product.csv",
        usecols=[
            "PRODUCT_ID",
            "DEPARTMENT",
            "COMMODITY_DESC",
            "SUB_COMMODITY_DESC",
            "CURR_SIZE_OF_PRODUCT",
        ],
    )
    start_rows = len(tx)
    report: dict[str, int | str] = {"baris_awal": start_rows}

    df = tx.merge(prod, on="PRODUCT_ID", how="left")
    report["baris_tanpa_produk"] = int(df["DEPARTMENT"].isna().sum())
    df = df[df["DEPARTMENT"].notna()].copy()

    df["DEPARTMENT"] = df["DEPARTMENT"].str.strip()
    blank_dept = df["DEPARTMENT"].eq("")
    report["baris_kategori_kosong"] = int(blank_dept.sum())
    df = df[~blank_dept]

    non = df["DEPARTMENT"].isin(NON_MERCH)
    report["baris_bukan_barang"] = int(non.sum())
    df = df[~non]

    bad_qty = df["QUANTITY"] <= 0
    report["baris_jumlah_nol"] = int(bad_qty.sum())
    df = df[~bad_qty]

    bad_sales = df["SALES_VALUE"] <= 0
    report["baris_penjualan_nol"] = int(bad_sales.sum())
    df = df[~bad_sales]

    df["tanggal"] = DAY_ONE + pd.to_timedelta(df["DAY"] - 1, unit="D")
    name = df["SUB_COMMODITY_DESC"].str.strip()
    missing_name = name.eq("") | name.str.upper().eq("NO SUBCOMMODITY DESCRIPTION")
    df["nama_bahan"] = name.mask(missing_name, df["COMMODITY_DESC"].str.strip())
    df["ukuran_bersih"] = df["CURR_SIZE_OF_PRODUCT"].fillna("").str.strip()
    df["nama_barang"] = (
        (df["nama_bahan"] + " " + df["ukuran_bersih"]).str.replace(r"\s+", " ", regex=True).str.strip()
    )

    # Discounts in the source file are negative. The unit price is the price before the loyalty discount.
    df["harga_jual_per_satuan"] = (
        df["SALES_VALUE"] - df["RETAIL_DISC"] - df["COUPON_MATCH_DISC"]
    ) / df["QUANTITY"]
    df["nilai_diskon"] = -(df["RETAIL_DISC"] + df["COUPON_DISC"] + df["COUPON_MATCH_DISC"])
    odd_discount = df["nilai_diskon"] < -0.001
    report["baris_diskon_aneh"] = int(odd_discount.sum())
    df = df[~odd_discount]
    df["nilai_diskon"] = df["nilai_diskon"].clip(lower=0)
    df = df.reset_index(drop=True)

    clean = pd.DataFrame(
        {
            "nomor_nota": df["BASKET_ID"].astype(str),
            "tanggal": df["tanggal"].dt.strftime("%Y-%m-%d"),
            "jam": df["TRANS_TIME"].map(clock),
            "kode_barang": df["PRODUCT_ID"].astype(str),
            "nama_barang": df["nama_barang"],
            "kategori": df["DEPARTMENT"],
            "kelompok": df["COMMODITY_DESC"].str.strip(),
            "ukuran": df["ukuran_bersih"],
            "jumlah": df["QUANTITY"].astype(int),
            "harga_jual_per_satuan": df["harga_jual_per_satuan"].round(2),
            "nilai_diskon": df["nilai_diskon"].round(2),
            "total_penjualan": df["SALES_VALUE"].round(2),
            "hari_asli": df["DAY"].astype(int),
            "minggu_asli": df["WEEK_NO"].astype(int),
            "kode_toko": df["STORE_ID"].astype(str),
        }
    )
    clean = clean.sort_values(["tanggal", "jam", "nomor_nota", "kode_barang"]).reset_index(drop=True)
    report["baris_bersih"] = int(len(clean))
    report["nota"] = int(clean["nomor_nota"].nunique())
    report["barang"] = int(clean["kode_barang"].nunique())
    report["kategori"] = int(clean["kategori"].nunique())
    report["tanggal_pertama"] = clean["tanggal"].iloc[0]
    report["tanggal_terakhir"] = clean["tanggal"].iloc[-1]
    report["catatan_tanggal"] = (
        "DAY 1 dipetakan ke 2022-01-01. Ini kalender susunan, bukan tanggal asli toko."
    )

    PROCESSED.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    clean.to_parquet(PROCESSED / "penjualan_bersih.parquet", index=False)
    clean.head(20).to_csv(PROCESSED / "contoh_20_baris.csv", index=False)

    monthly = (
        clean.assign(bulan=clean["tanggal"].str.slice(0, 7))
        .groupby("bulan", as_index=False)
        .agg(baris=("nomor_nota", "size"), nota=("nomor_nota", "nunique"), penjualan=("total_penjualan", "sum"))
    )
    monthly["penjualan"] = monthly["penjualan"].round(2)
    monthly.to_csv(RESULTS / "ringkasan_bulanan.csv", index=False)
    (RESULTS / "ringkasan_pembersihan.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(monthly.to_string(index=False))


if __name__ == "__main__":
    main()
