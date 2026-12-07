import math
import re
from urllib.parse import urlparse

import pandas as pd

SUSPICIOUS_WORDS = ["login", "verify", "secure", "account", "update",
                    "bank", "paypal", "signin", "confirm", "password"]
SUSPICIOUS_TLDS = {"xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "work"}

FEATURE_NAMES = [
    "url_len", "host_len", "path_len", "n_dots", "n_hyphens", "n_digits",
    "digit_ratio", "n_special", "n_slashes", "n_subdomains", "has_ip",
    "has_at", "host_entropy", "tld_len", "suspicious_tld", "n_susp_words",
]


def entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)

def extract(url: str) -> dict:
    url = str(url).strip()
    
    try:
        # в датасете часто нет схемы, добавляем, чтобы urlparse работал
        parsed = urlparse(url if "://" in url else "http://" + url)
    except ValueError:
        # Если URL содержит невалидный IPv6 (например, кривые скобки),
        # urlparse падает. В этом случае просто возвращаем нули.
        return {name: 0 for name in FEATURE_NAMES}
        
    host = parsed.netloc.split(":")[0].lower()
    path = parsed.path
    parts = host.split(".")
    tld = parts[-1] if len(parts) > 1 else ""

    return {
        "url_len": len(url),
        "host_len": len(host),
        "path_len": len(path),
        "n_dots": url.count("."),
        "n_hyphens": url.count("-"),
        "n_digits": sum(c.isdigit() for c in url),
        "digit_ratio": sum(c.isdigit() for c in url) / max(len(url), 1),
        "n_special": sum(url.count(c) for c in "@?=&%_~"),
        "n_slashes": url.count("/"),
        "n_subdomains": max(len(parts) - 2, 0),
        "has_ip": int(bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host))),
        "has_at": int("@" in url),
        "host_entropy": entropy(host),
        "tld_len": len(tld),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "n_susp_words": sum(w in url.lower() for w in SUSPICIOUS_WORDS),
    }

if __name__ == "__main__":
    df = pd.read_csv("data/processed/urls.csv")
    feats = pd.DataFrame([extract(u) for u in df["url"]])
    feats["label"] = df["label"].values
    feats.to_csv("data/processed/features.csv", index=False)
    print(feats.shape)
