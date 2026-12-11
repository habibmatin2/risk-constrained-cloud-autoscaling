# -*- coding: utf-8 -*-
"""
download_data.py — دریافت دیتاست‌های واقعی (M0: Data Sourcing)
پیش‌بینی زودهنگام بار کاری ابر برای جلوگیری از بحران‌های ترافیکی با هوش مصنوعی

منابع:
  * bitbrains : GWA-T-12 (Bitbrains Delft) — صفحه رسمی atlarge-research.com/gwa-t-12
                لینک zip از خودِ صفحه رسمی استخراج می‌شود (fastStorage ≈128MB یا rnd ≈156MB)
  * google    : Google Borg Trace 2019 — باکت عمومی gs://clusterdata_2019_a
                شاردهای instance_usage-*.parquet.gz (~36MB هر کدام، ۵۰۰ شارد برای کل ماه)
                بدون نیاز به gsutil یا حساب گوگل — فقط HTTPS عمومی
  * alibaba   : راهنمای دستی (فایل‌های حجیم OSS؛ لینک رسمی github.com/alibaba/clusterdata)

اجرا:
  python download_data.py --source bitbrains                 # fastStorage → data/
  python download_data.py --source bitbrains --trace rnd
  python download_data.py --source bitbrains --zip ~/Downloads/fastStorage.zip
  python download_data.py --source google --n-shards 4       # ≈150MB → data/borg_parquet/
نکته: برای گوگل pyarrow لازم است (pip install pyarrow) — چون فایل‌ها parquet.gz هستند.
"""

import argparse
import io
import json
import os
import re
import urllib.request
import zipfile

PAGES_BITBRAINS = [
    "https://atlarge-research.com/gwa-t-12",
    "http://gwa.ewi.tudelft.nl/datasets/gwa-t-12-bitbrains",   # نسخه قدیمی (ریدایرکت می‌شود)
]
GCS_BUCKET = "clusterdata_2019_a"
GCS_API = f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o"


def fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research downloader)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download(url: str, dest: str):
    """دانلود با گزارش پیشرفت و ادامه‌پذیری ساده (اگر فایل کامل بود رد می‌شود)."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"[skip] {dest} از قبل موجود است ({os.path.getsize(dest)/1e6:.1f} MB)")
        return
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research downloader)"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest + ".part", "wb") as f:
        total = int(r.headers.get("Content-Length", 0)) or None
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done/1e6:8.1f} / {total/1e6:.1f} MB ({100*done/total:4.1f}%)", end="")
    os.replace(dest + ".part", dest)
    print(f"\n[ok] {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")


# ------------------------------------------------------------------- bitbrains

def find_bitbrains_zip(trace: str) -> str:
    """لینک zip مستقیم را از صفحه رسمی GWA استخراج می‌کند (fastStorage یا rnd)."""
    for page in PAGES_BITBRAINS:
        try:
            html = fetch(page, timeout=40).decode("utf-8", "ignore")
        except Exception as e:
            print(f"[warn] دسترسی به {page} نشد: {e}")
            continue
        hrefs = re.findall(r'href="([^"]+)"', html)
        zips = [h for h in hrefs if h.lower().endswith(".zip")]
        picks = [h for h in zips if trace.lower() in h.lower()] or zips
        if picks:
            url = picks[0]
            if url.startswith("/"):
                from urllib.parse import urlparse
                base = f"{urlparse(page).scheme}://{urlparse(page).netloc}"
                url = base + url
            return url
    raise RuntimeError(
        "لینک zip پیدا نشد — به صفحه رسمی بروید و با --zip مسیر فایل دانلودشده را بدهید:\n"
        "  https://atlarge-research.com/gwa-t-12")


def get_bitbrains(args):
    if args.zip:
        zip_path = args.zip
    else:
        url = find_bitbrains_zip(args.trace)
        print(f"[bitbrains] لینک رسمی پیدا شد: {url}")
        zip_path = os.path.join(args.out_dir, os.path.basename(url))
        download(url, zip_path)
    print("[bitbrains] در حال استخراج ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(args.out_dir)
    # پیدا کردن پوشه‌ای که واقعاً CSVها در آن است (برای دادن مسیر درست به run_all)
    best_dir, best_n = args.out_dir, 0
    for root, _, files in os.walk(args.out_dir):
        n = sum(1 for f in files if f.lower().endswith(".csv"))
        if n > best_n:
            best_dir, best_n = root, n
    print(f"[bitbrains] استخراج کامل شد؛ {best_n} فایل CSV در: {best_dir}")
    print(f"\nگام بعدی:\n  python run_all.py --source bitbrains --data-dir {best_dir} --epochs 300")
    print("  (برای تست سریع روی سیستم ضعیف: --quick  یا در preprocess از --max-vms 200 استفاده کنید)")


# ------------------------------------------------------------------- google

def get_google(args):
    """دانلود N شارد اول instance_usage (پارکت فشرده) از باکت عمومی — بدون احراز هویت."""
    import urllib.parse
    q = urllib.parse.urlencode({"prefix": "instance_usage-", "maxResults": 1000})
    data = json.loads(fetch(f"{GCS_API}?{q}", timeout=60).decode())
    shards = sorted(it["name"] for it in data.get("items", [])
                    if it["name"].endswith(".parquet.gz"))
    if not shards:
        raise RuntimeError("هیچ شاردی یافت نشد — ساختار باکت تغییر کرده؟")
    print(f"[google] {len(shards)} شارد parquet.gz موجود است؛ دانلود {args.n_shards} شارد اول")
    base = f"https://storage.googleapis.com/{GCS_BUCKET}/"
    for name in shards[: args.n_shards]:
        download(base + urllib.parse.quote(name), os.path.join(args.out_dir, os.path.basename(name)))
    print(f"\nگام بعدی (نیاز به pyarrow):\n"
          f"  pip install pyarrow\n"
          f"  python preprocess.py --source google --data-dir {args.out_dir} --out-dir outputs/data")
    print("نکته: شاردها بر اساس hash ماشین تقسیم شده‌اند؛ N شارد ≈ N/500 کل کلاستر برای کل ماه — "
          "برای سیگنال تجمیعی کلاستر نمونه‌ای معتبر است.")


# ------------------------------------------------------------------- alibaba

def get_alibaba():
    print("""[alibaba] این trace حجم بالایی دارد و دانلود خودکار ندارد؛ دستی بگیرید:
  ۱) صفحه رسمی:  https://github.com/alibaba/clusterdata
     — Trace v2018: فایل machine_usage.csv (بدون هدر؛ ستون‌ها: زمان(ثانیه), machine_id, cpu%, mem%, mem_gps, mpg, net_in, net_out, disk_io_perc, ...)
  ۲) فایل را در data/ بگذارید، سپس:
     python preprocess.py --source alibaba --data-dir data \\
         --time-col 0 --feature-cols 5 6 --header none
     (cpu=ستون 5، mem=ستون 6 در trace 2018)""")


# ------------------------------------------------------------------- CLI

def main():
    p = argparse.ArgumentParser(description="دریافت دیتاست‌های واقعی پروژه")
    p.add_argument("--source", choices=["bitbrains", "google", "alibaba"], required=True)
    p.add_argument("--out-dir", default="data")
    p.add_argument("--trace", choices=["fastStorage", "rnd"], default="fastStorage",
                   help="کدام trace بیتبرینز (پیش‌فرض fastStorage)")
    p.add_argument("--zip", default=None, help="مسیر zip دانلودشده دستی (bitbrains)")
    p.add_argument("--n-shards", type=int, default=4, help="تعداد شارد google (~36MB هر کدام)")
    args = p.parse_args()

    if args.source == "bitbrains":
        get_bitbrains(args)
    elif args.source == "google":
        get_google(args)
    else:
        get_alibaba()


if __name__ == "__main__":
    main()
