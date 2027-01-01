import re

from bs4 import BeautifulSoup

HTML_TAG = re.compile(r"</?(html|body|div|p|br|a|table|span|font|img)\b", re.I)
URL = re.compile(r"https?\s*:\s*/\s*/|www\s*\.")


def clean_text(text: str) -> str:
    """Turn raw email text or HTML into normalized words."""
    if not isinstance(text, str):
        return ""

    if HTML_TAG.search(text):
        soup = BeautifulSoup(text, "html.parser")
        links = " ".join(a.get("href", "") for a in soup.find_all("a"))
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = soup.get_text(" ") + " " + links

    text = text.lower()
    text = URL.sub(" urltoken ", text)
    text = re.sub(r"[$£€₹]", " moneytoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    text = re.sub(r"[^a-z]+", " ", text)
    return text.strip()