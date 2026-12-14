"""Yahoo ticker normalisation.

The intended input is the local code plus the market dropdown, for example
0388 with market HK. A suffix the user already typed (.HK, .TW, -USD) is
kept and is not appended a second time.
"""


def normalize_symbol(symbol: str, market: str = "US") -> str:
    raw = (symbol or "").strip().upper().replace(" ", "")
    market = (market or "US").strip().upper()
    if not raw:
        return raw

    # An explicit Yahoo suffix wins over the dropdown, so choosing US and
    # typing 0388.HK still resolves to the Hong Kong listing.
    if raw.endswith(".HK"):
        return _with_suffix(raw[:-3], ".HK", pad_digits=True)
    if raw.endswith(".TW"):
        return _with_suffix(raw[:-3], ".TW", pad_digits=True)
    if raw.endswith("-USD"):
        return raw

    if market == "HK":
        return _with_suffix(raw, ".HK", pad_digits=True)
    if market == "TW":
        return _with_suffix(raw, ".TW", pad_digits=True)
    if market == "CRYPTO":
        return f"{raw}-USD"
    return raw


def _with_suffix(code: str, suffix: str, pad_digits: bool) -> str:
    if pad_digits and code.isdigit():
        code = code.zfill(4)
    return f"{code}{suffix}"
