"""Text cleaning and normalization for ingested documents."""

import re
import unicodedata


def preprocess(text: str) -> str:
    """Clean and normalize document text.

    Steps:
      1. Normalize unicode (NFKC).
      2. Strip common header/footer patterns (e.g., "Page X of Y").
      3. Collapse 3+ consecutive newlines into 2.
      4. Strip leading/trailing whitespace.
    """
    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Remove common header/footer patterns
    text = re.sub(r"(?i)page\s+\d+\s*(of\s+\d+)?", "", text)

    # Collapse excessive newlines (3+ -> 2)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Normalize whitespace within lines (collapse multiple spaces/tabs)
    text = re.sub(r"[^\S\n]+", " ", text)

    return text.strip()
