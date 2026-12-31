"""Turn plain English text into the kind of words the corpus contains."""

import re
from collections import Counter

import snowballstemmer

_WORD = re.compile(r"[a-z]+")


def count_words(text):
    """Return a Counter of the Porter stems in ``text``.

    The WebKB vocabulary of exercise 3.1 is lower-case and Porter-stemmed
    ("acceler", "academi"), so new text has to be reduced the same way.
    """
    stemmer = snowballstemmer.stemmer("porter")
    return Counter(stemmer.stemWords(_WORD.findall(text.lower())))
