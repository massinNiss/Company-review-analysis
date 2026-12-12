import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import clean_text, detect_script, strip_hard_auto_label


def test_clean_text_preserves_negations_and_emojis():
    assert "not" in clean_text("I don't recommend this!")
    assert "pas" in clean_text("Je n'ai PAS aimé...")
    assert "😍" in clean_text("Super 😍😍")
    assert "!" in clean_text("Terrible!")


def test_clean_text_normalizes_arabic_and_removes_diacritics():
    res = clean_text("الخِدمة مُمْتَازَة جداً؟")
    assert res == "الخدمه ممتازه جدا ?"


def test_clean_text_removes_urls_html_and_lone_digits():
    res = clean_text("<br>Check https://example.com @user 123 3jbni")
    assert "https" not in res
    assert "example" not in res
    assert "123" not in res
    assert "3jbni" in res


def test_strip_hard_auto_label_removes_prefix_only():
    cleaned, removed = strip_hard_auto_label("استثنائي. الفندق نظيف جداً")
    assert removed is True
    assert cleaned == "الفندق نظيف جداً"

    kept, removed_q = strip_hard_auto_label("“ممتاز”. النظافة والطاقم متعاون.")
    assert removed_q is False
    assert kept.startswith("“ممتاز”")


def test_detect_script():
    assert detect_script("خدمة ممتازة") == "arabic"
    assert detect_script("Great service") == "latin"
    assert detect_script("😍🔥") == "other"
