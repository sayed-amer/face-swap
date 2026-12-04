#!/usr/bin/env python3
"""
app.py — واجهة ويب بسيطة (Gradio) لأداة تبديل الوجوه.

التشغيل داخل Codespace:
    python app.py
ثم افتح الرابط العام للمنفذ 7860 من الموبايل.

- صورة المصدر: صورتك (وجه واحد واضح، أمامي).
- الهدف: صورة أو فيديو يُبدَّل الوجه فيه.
- الفيديو: الصوت الأصلي يرجع تلقائياً (ffmpeg داخل face_swap.py).
- CPU فقط، بدون كارت شاشة.
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

import gradio as gr

import download_models
import face_swap

MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")

_APP = None
_SWAPPER = None


def get_engine():
    """تحميل النماذج مرة واحدة فقط (وأول مرة تحمّلها من الإنترنت إن لم تكن موجودة)."""
    global _APP, _SWAPPER
    if _APP is None:
        download_models.ensure_models(MODELS_DIR)
        _APP, _SWAPPER = face_swap.build_app(MODELS_DIR)
    return _APP, _SWAPPER


def run_swap(source_path, target_path):
    """مولّد: يعيد تحديثات حالة، ثم النتيجة النهائية (صورة أو فيديو)."""
    if not source_path:
        yield None, None, "❌ ارفع صورتك أولاً (الوجه اللي عايز تحطه)."
        return
    if not target_path:
        yield None, None, "❌ ارفع الصورة أو الفيديو الهدف."
        return

    ext = os.path.splitext(target_path)[1].lower()
    is_video = ext in VIDEO_EXTS
    if not is_video and ext not in IMAGE_EXTS:
        yield None, None, f"❌ نوع الملف غير مدعوم: {ext} — ارفع صورة (jpg/png) أو فيديو (mp4)."
        return

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")

    yield None, None, "⏳ جارٍ تحميل النماذج لأول مرة (قد تأخذ دقيقة)..."

    try:
        app, swapper = get_engine()
    except Exception as e:  # noqa: BLE001
        yield None, None, f"❌ تعذّر تحميل النماذج: {e}"
        return

    yield None, None, "🔍 أبحث عن الوجه في صورتك..."
    try:
        source_face = face_swap.get_source_face(app, source_path)
    except SystemExit:
        yield None, None, "❌ لم أجد وجهاً في صورتك. جرّب صورة أوضح: وجه أمامي، إضاءة جيدة، بدون نظارة شمس."
        return
    except Exception as e:  # noqa: BLE001
        yield None, None, f"❌ خطأ في قراءة صورتك: {e}"
        return

    if is_video:
        out_path = os.path.join(OUTPUTS_DIR, f"swapped_{ts}.mp4")
        yield None, None, "🎬 جارٍ تبديل الوجه في الفيديو... هذا يأخذ وقتاً (فيديو 30 ثانية ≈ 10–15 دقيقة). لا تغلق الصفحة."
        try:
            face_swap.swap_video(app, swapper, source_face, target_path, out_path, MODELS_DIR)
        except Exception as e:  # noqa: BLE001
            yield None, None, f"❌ خطأ أثناء معالجة الفيديو: {e}"
            return
        yield None, out_path, "✅ تم! الفيديو جاهز بالصوت الأصلي — اضغط عليه للتحميل."
    else:
        out_path = os.path.join(OUTPUTS_DIR, f"swapped_{ts}.jpg")
        yield None, None, "🖼️ جارٍ تبديل الوجه في الصورة..."
        try:
            face_swap.swap_image(app, swapper, source_face, target_path, out_path)
        except Exception as e:  # noqa: BLE001
            yield None, None, f"❌ خطأ أثناء معالجة الصورة: {e}"
            return
        # swap_image يطبع عدد الوجوه؛ إن لم يوجد وجه في الهدف يرجع الصورة كما هي
        yield out_path, None, "✅ تم! إن لم يتغير الوجه فربما لم يُكتشف وجه في الصورة الهدف — جرّب صورة أوضح."


CSS = """
.gradio-container { direction: rtl; text-align: right; }
h1, h2, h3, p, label, span { text-align: right; }
"""

with gr.Blocks(title="تبديل الوجوه", css=CSS) as demo:
    gr.Markdown(
        "# 🎭 تبديل الوجوه\n"
        "ارفع **صورتك** ثم **الصورة أو الفيديو الهدف**، واضغط زر التبديل.\n"
        "⚠️ للاستخدام الشخصي فقط: صورتك أنت على فيديوهاتك."
    )
    with gr.Row():
        source_img = gr.Image(
            type="filepath", label="١ — صورتك (الوجه اللي عايز تحطه)"
        )
        target_file = gr.File(
            label="٢ — الصورة أو الفيديو الهدف",
            file_types=["image", "video"],
        )
    run_btn = gr.Button("🔄 بدّل الوجه", variant="primary", size="lg")
    status = gr.Textbox(
        label="الحالة", value="جاهز — ارفع الصورة والهدف ثم اضغط الزر.", interactive=False
    )
    with gr.Row():
        out_image = gr.Image(label="النتيجة (صورة)")
        out_video = gr.Video(label="النتيجة (فيديو) — اضغط زر التحميل لحفظه")
    gr.Markdown(
        "💡 **نصائح لنتيجة أفضل:** وجه المصدر أمامي وواضح وبإضاءة جيدة. "
        "الفيديو يأخذ وقتاً طويلاً على المعالج (30 ثانية ≈ 10–15 دقيقة) فلا تغلق الصفحة.\n\n"
        "⏱️ **ملاحظة:** هذه الصفحة تعمل فقط والـ Codespace شغّال — إذا توقف، أعد تشغيله من GitHub."
    )
    run_btn.click(
        fn=run_swap,
        inputs=[source_img, target_file],
        outputs=[out_image, out_video, status],
    
    show_api=False,
    )
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
