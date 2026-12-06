import re
from unicodedata import normalize

PERSIAN_LETTERS = str.maketrans("يىك", "ییک")
ASCII_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٪", "01234567890123456789.%")
ONES = ("صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه", "ده",
        "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده")
TENS = ("", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
HUNDREDS = ("", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد")
SCALES = ("", "هزار", "میلیون", "میلیارد", "تریلیون")
MONTHS = ("فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند")
NUMERIC_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    r"(?P<date>1[34][0-9]{2}/(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12][0-9]|3[01]))|"
    r"(?P<time>(?:[01]?[0-9]|2[0-3]):[0-5][0-9])|"
    r"(?P<number>[+−-]?(?:[0-9]{1,3}(?:[٬,][0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)(?P<percent> ?%)?"
    r")(?![A-Za-z0-9_])"
)


def normalize_for_display(text: str) -> str:
    return normalize("NFC", text).translate(PERSIAN_LETTERS).strip()


def _under_thousand(number: int) -> str:
    hundreds, rest = divmod(number, 100)
    parts = [HUNDREDS[hundreds]]
    if rest >= 20:
        tens, units = divmod(rest, 10)
        parts.extend((TENS[tens], ONES[units] if units else ""))
    elif rest:
        parts.append(ONES[rest])
    return " و ".join(filter(None, parts))


def _digits_to_words(digits: str) -> str:
    return " ".join(ONES[int(digit)] for digit in digits)


def _integer_to_words(digits: str) -> str:
    if len(digits) > 15 or (len(digits) > 1 and digits.startswith("0")):
        return _digits_to_words(digits)
    number = int(digits)
    parts = []
    for scale in SCALES:
        number, group = divmod(number, 1000)
        if group:
            parts.append(f"{_under_thousand(group)} {scale}".strip())
        if not number:
            break
    return " و ".join(reversed(parts)) or ONES[0]


def _read_numeric_token(match: re.Match[str]) -> str:
    if date := match["date"]:
        year, month, day = (int(part) for part in date.split("/"))
        day_words = {3: "سوم", 23: "بیست و سوم"}.get(day, f"{_integer_to_words(str(day))}م")
        return f"{day_words} {MONTHS[month - 1]} {_integer_to_words(str(year))}"
    if time := match["time"]:
        hours, minutes = (str(int(part)) for part in time.split(":"))
        words = _integer_to_words(hours)
        return f"{words} و {_integer_to_words(minutes)} دقیقه" if minutes != "0" else words

    number = match["number"].replace(",", "").replace("٬", "")
    sign = {"+": "مثبت ", "-": "منفی ", "−": "منفی "}.get(number[0], "")
    whole, _, fraction = number.lstrip("+−-").partition(".")
    words = sign + _integer_to_words(whole)
    if fraction:
        words += f" ممیز {_digits_to_words(fraction)}"
    if match["percent"]:
        words += " درصد"
    return words


def normalize_for_speech(text: str) -> str:
    # Expand numbers for pronunciation while preserving the transcript in the editor.
    text = normalize_for_display(text).translate(ASCII_DIGITS)
    return NUMERIC_TOKEN.sub(_read_numeric_token, text)
