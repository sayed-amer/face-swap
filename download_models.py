#!/usr/bin/env python3
"""
download_models.py — تحميل نماذج InsightFace (أول مرة فقط).

المصادر (إصدار InsightFace v0.7):
  - buffalo_l.zip من:
    https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
  - inswapper_128.onnx من نفس الإصدار (ملف مضغوط):
    https://github.com/deepinsight/insightface/releases/download/v0.7/checkpoints/inswapper_128.onnx.zip
    وإن فشل، من المرآة على Hugging Face:
    https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx

الملفات التي تُنزَّل لا تُرفع إلى GitHub (موجودة في .gitignore).
إذا كانت الملفات موجودة وسليمة، يُتخطَّى التحميل.
"""
import os
import sys
import urllib.request
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
INSWAPPER_URLS = [
    "https://github.com/deepinsight/insightface/releases/download/v0.7/checkpoints/inswapper_128.onnx.zip",
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
]

# حد أدنى مقبول للحجم (بالبايت) للتأكد أن الملف كامل وليس صفحة خطأ
MIN_BUFFALO_ZIP = 200 * 1024 * 1024      # ~276 ميجا
MIN_INSWAPPER = 400 * 1024 * 1024        # ~529 ميجا
BUFFALO_REQUIRED = ["det_10g.onnx", "w600k_r50.onnx"]


def _reporthook(block_num, block_size, total_size):
    done = block_num * block_size
    if total_size > 0:
        pct = min(100.0, done / total_size * 100)
        print(f"\r  {done / 1024 / 1024:.0f} / {total_size / 1024 / 1024:.0f} MB ({pct:.0f}%)",
              end="", flush=True)
    else:
        print(f"\r  {done / 1024 / 1024:.0f} MB", end="", flush=True)


def download(url, dest):
    print(f"  downloading {url}")
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp, reporthook=_reporthook)
    print()
    os.replace(tmp, dest)
    return dest


def buffalo_ok(models_dir):
    pack = os.path.join(models_dir, "buffalo_l")
    if not os.path.isdir(pack):
        return False
    for name in BUFFALO_REQUIRED:
        path = os.path.join(pack, name)
        if not os.path.isfile(path) or os.path.getsize(path) < 1024 * 1024:
            return False
    return True


def inswapper_ok(models_dir):
    path = os.path.join(models_dir, "inswapper_128.onnx")
    return os.path.isfile(path) and os.path.getsize(path) >= MIN_INSWAPPER


def ensure_buffalo(models_dir):
    if buffalo_ok(models_dir):
        print("[models] buffalo_l موجود وسليم، تم التخطي.")
        return
    os.makedirs(models_dir, exist_ok=True)
    zip_path = os.path.join(models_dir, "buffalo_l.zip")
    download(BUFFALO_URL, zip_path)
    if os.path.getsize(zip_path) < MIN_BUFFALO_ZIP:
        raise SystemExit(f"buffalo_l.zip صغير جداً ({os.path.getsize(zip_path)} bytes) — التحميل غير مكتمل.")
    print("  unzipping buffalo_l.zip ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        # الملف المضغوط يحتوي مجلد buffalo_l/ — نفك ضغطه داخل models/
        # وإن كان يحتوي الملفات مباشرة ننقلها إلى models/buffalo_l/
        names = zf.namelist()
        if any(n.startswith("buffalo_l/") for n in names):
            zf.extractall(models_dir)
        else:
            zf.extractall(os.path.join(models_dir, "buffalo_l"))
    os.remove(zip_path)
    if not buffalo_ok(models_dir):
        raise SystemExit("buffalo_l بعد فك الضغط غير مكتمل — أعد تشغيل السكربت.")
    print("[models] buffalo_l جاهز.")


def ensure_inswapper(models_dir):
    if inswapper_ok(models_dir):
        print("[models] inswapper_128.onnx موجود وسليم، تم التخطي.")
        return
    os.makedirs(models_dir, exist_ok=True)
    out_path = os.path.join(models_dir, "inswapper_128.onnx")
    last_error = None
    for url in INSWAPPER_URLS:
        try:
            if url.endswith(".zip"):
                zip_path = os.path.join(models_dir, "inswapper_128.onnx.zip")
                download(url, zip_path)
                print("  unzipping inswapper_128.onnx.zip ...")
                with zipfile.ZipFile(zip_path, "r") as zf:
                    # الملف داخل الضغط اسمه inswapper_128.onnx
                    member = "inswapper_128.onnx"
                    if member in zf.namelist():
                        zf.extract(member, models_dir)
                    else:
                        # فك كل شيء ثم ابحث عنه
                        zf.extractall(models_dir)
                        for root, _, files in os.walk(models_dir):
                            if "inswapper_128.onnx" in files and root != models_dir:
                                os.replace(os.path.join(root, "inswapper_128.onnx"), out_path)
                os.remove(zip_path)
            else:
                download(url, out_path)
            if inswapper_ok(models_dir):
                print("[models] inswapper_128.onnx جاهز.")
                return
            print(f"  الملف من {url} غير مكتمل، سأجرّب المصدر التالي...")
        except Exception as e:  # noqa: BLE001 - جرّب المصدر البديل
            last_error = e
            print(f"  فشل التحميل من {url}: {e}")
    raise SystemExit(f"تعذّر تحميل inswapper_128.onnx من كل المصادر. آخر خطأ: {last_error}")


def ensure_models(models_dir=None):
    """تحميل كل النماذج الناقصة. تُستدعَى من app.py أيضاً عند أول تشغيل."""
    models_dir = models_dir or MODELS_DIR
    print("[models] فحص النماذج في:", models_dir)
    ensure_buffalo(models_dir)
    ensure_inswapper(models_dir)
    print("[models] كل النماذج جاهزة.")


if __name__ == "__main__":
    ensure_models(sys.argv[1] if len(sys.argv) > 1 else None)
