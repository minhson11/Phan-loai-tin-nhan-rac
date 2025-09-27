import re
import string
from sklearn.base import BaseEstimator, TransformerMixin

# Stopwords, teencode, patterns (copy từ BaiTapLon.py nếu cần)
ENGLISH_STOPWORDS = {
    # common English stopwords
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", 
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which", 
    "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be", 
    "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", 
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", 
    "for", "with", "through", "during", "before", "after", "above", "below", "up", "down", 
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", 
    "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", 
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", 
    "too", "very", "can", "will", "just", "should", "now", "ok", "okay"
}
TEXTNORM_MAP = {
    # Common abbreviations and informal spellings
    "u": "you", "ur": "your", "r": "are", "n": "and", "w/": "with",
    "thru": "through", "tho": "though", "2": "to", "4": "for", "b4": "before",
    "2day": "today", "2nite": "tonight", "2morrow": "tomorrow",
    "msg": "message", "txt": "text", "pls": "please", "plz": "please",
    "thx": "thanks", "ty": "thank you", "np": "no problem", "nvm": "never mind",
    "omg": "oh my god", "lol": "laugh out loud", "wtf": "what the",
    "asap": "as soon as possible", "fyi": "for your information",
    "btw": "by the way", "imo": "in my opinion", "tbh": "to be honest",
    "rn": "right now", "rly": "really", "def": "definitely",
    "prob": "probably", "gonna": "going to", "wanna": "want to",
    "gotta": "got to", "kinda": "kind of", "sorta": "sort of",
    "dunno": "don't know", "idk": "i don't know", "ik": "i know",
    "ikr": "i know right", "ngl": "not gonna lie",
}
EMOJI_PATTERN = re.compile(r"[\U00010000-\U0010ffff]", flags=re.UNICODE)
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"[\w\.-]+@[\w\.-]+", flags=re.IGNORECASE)
PHONE_PATTERN = re.compile(r"\b(?:\+?\d[\d\- ]{7,}\d)\b")
MONEY_PATTERN = re.compile(r"\b\d+[.,]?\d*\s*(?:k|đ|vnd|vnđ|usd|$)\b", flags=re.IGNORECASE)
PUNCT_TABLE = str.maketrans("", "", string.punctuation)

def normalize_text(text: str) -> str:
    tokens = text.split()
    out = []
    for t in tokens:
        key = t.lower().strip()
        punct_end = ""
        while key and key[-1] in string.punctuation:
            punct_end = key[-1] + punct_end
            key = key[:-1]
        normalized = TEXTNORM_MAP.get(key, t)
        out.append(normalized + punct_end)
    return " ".join(out)

def simple_tokenize(text: str) -> str:
    text = re.sub(r'([.!?;:,])', r' \1 ', text)
    text = re.sub(r'([()\[\]{}])', r' \1 ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def basic_preprocess(text: str,
        lowercase: bool = True,
        rm_punct: bool = True,
        rm_numbers: bool = False,
        rm_emoji: bool = True,
        use_text_normalization: bool = True,
        rm_stopwords: bool = True,
        keep_placeholders: bool = True,
        use_tokenize: bool = True) -> str:
    if not isinstance(text, str):
        text = str(text)
    if use_tokenize:
        text = simple_tokenize(text)
    if keep_placeholders:
        text = URL_PATTERN.sub(" <URL> ", text)
        text = EMAIL_PATTERN.sub(" <EMAIL> ", text)
        text = PHONE_PATTERN.sub(" <PHONE> ", text)
        text = MONEY_PATTERN.sub(" <MONEY> ", text)
    else:
        text = URL_PATTERN.sub(" ", text)
        text = EMAIL_PATTERN.sub(" ", text)
        text = PHONE_PATTERN.sub(" ", text)
        text = MONEY_PATTERN.sub(" ", text)
    if rm_emoji:
        text = EMOJI_PATTERN.sub(" ", text)
    if lowercase:
        text = text.lower()
    if use_text_normalization:
        text = normalize_text(text)
    if rm_punct:
        text = text.translate(PUNCT_TABLE)
    if rm_numbers:
        text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if rm_stopwords:
        tokens = [t for t in text.split() if t not in ENGLISH_STOPWORDS]
        text = " ".join(tokens)
    return text

class TextPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, lowercase=True, rm_punct=True, rm_numbers=False,
        rm_emoji=True, use_text_normalization=True, rm_stopwords=True,
        keep_placeholders=True, use_tokenize=True):
        self.lowercase = lowercase
        self.rm_punct = rm_punct
        self.rm_numbers = rm_numbers
        self.rm_emoji = rm_emoji
        self.use_text_normalization = use_text_normalization
        self.rm_stopwords = rm_stopwords
        self.keep_placeholders = keep_placeholders
        self.use_tokenize = use_tokenize

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [basic_preprocess(x,
             lowercase=self.lowercase,
             rm_punct=self.rm_punct,
             rm_numbers=self.rm_numbers,
             rm_emoji=self.rm_emoji,
             use_text_normalization=self.use_text_normalization,
             rm_stopwords=self.rm_stopwords,
             keep_placeholders=self.keep_placeholders,
             use_tokenize=self.use_tokenize) for x in X]