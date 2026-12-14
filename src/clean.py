import re


def clean_email(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    # Keep structural cues like links, emails, and numbers as tokens
    text = re.sub(r"http\S+|www\.\S+", " url_token ", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " email_token ", text)
    text = re.sub(r"\b\d+(?:\.\d+)?\b", " num_token ", text)

    # Strip HTML tags and punctuation while keeping underscores for tokens
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s_]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text