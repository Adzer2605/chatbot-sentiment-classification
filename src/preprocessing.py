"""Text cleaning used by the notebooks and the Streamlit demo."""

from __future__ import annotations

import re

import emoji

SLANG = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak",
    "gk": "tidak", "tdk": "tidak", "engga": "tidak", "enggak": "tidak",
    "bgt": "banget", "bngt": "banget", "yg": "yang", "dgn": "dengan",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "aja": "saja",
    "sih": "", "kok": "", "bgs": "bagus", "jg": "juga", "utk": "untuk",
    "krn": "karena", "karna": "karena", "tp": "tapi", "org": "orang",
    "lg": "lagi", "lgi": "lagi", "dr": "dari", "sy": "saya",
    "gue": "saya", "gw": "saya", "klo": "kalau", "kalo": "kalau",
    "jd": "jadi", "bs": "bisa", "bsa": "bisa", "trs": "terus",
    "bnyk": "banyak", "mksih": "terima kasih", "makasih": "terima kasih",
    "thx": "terima kasih", "thanks": "terima kasih", "apk": "aplikasi",
    "app": "aplikasi", "ok": "oke", "emg": "memang", "sm": "sama",
    "blm": "belum", "hrs": "harus", "jgn": "jangan", "lemot": "lambat",
    "mantul": "mantap",
}


def clean_text(text: str) -> str:
    """Apply the same cleaning steps used to build the training corpus."""
    if not isinstance(text, str):
        return ""

    t = text.lower()
    t = emoji.demojize(t, language="id", delimiters=(" emo_", " "))
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    t = re.sub(r"[^a-z0-9_\s]", " ", t)
    tokens = [SLANG.get(word, word) for word in t.split()]
    return " ".join(" ".join(tokens).split())


def extract_numeric_features(text: str) -> tuple[int, int]:
    """Return (contentLength, n_excl) from the original review text."""
    if not isinstance(text, str):
        return 0, 0
    return len(text), text.count("!")
