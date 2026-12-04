
import re
import unicodedata

from collections import Counter


# ==========================================
# CLEANING CONFIGURATION
# ==========================================

MIN_LOOP_REPEATS = 8
MIN_CORRUPT_LENGTH = 120
MIN_LOOP_COVERAGE = 0.65


# ==========================================
# COMPILED PATTERNS
# ==========================================

LOOP = re.compile(
    r'(.{1,128}?)\1{'
    + str(MIN_LOOP_REPEATS - 1)
    + r',}'
)

MATH = re.compile(
    r'\$|\\[A-Za-z]+\b|[=∑∫√≤≥≠]'
)

DESCRIPTION = re.compile(
    r'^\[(?:A|An|The)\s+'
    r'(?:image|picture|diagram|illustration|'
    r'box|photo|graphic|figure)\b[^\n]*\]$',
    re.I
)

FORMULA = re.compile(
    r'\$\$[\s\S]*?\$\$'
    r'|\$[^\n$]+\$'
    r'|\\\([\s\S]*?\\\)'
    r'|\\\[[\s\S]*?\\\]'
)


# ==========================================
# BASIC TEXT NORMALIZATION
# ==========================================

def normalize_text(text: str) -> str:

    if not isinstance(text, str):

        raise TypeError(
            "OCR text must be a string."
        )

    # Replace tokenizer whitespace markers
    text = text.replace("\u2581", " ")

    # Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unwanted control characters
    text = re.sub(
        r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]',
        '',
        text
    )

    return text.strip()


# ==========================================
# REPETITION ANALYSIS
# ==========================================

def repetition_stats(line):

    runs = (
        list(LOOP.finditer(line))
        if len(line) >= 8
        else []
    )

    coverage = (
        sum(len(match.group()) for match in runs)
        / max(1, len(line))
    )

    grams = Counter(
        line[i:i + 4]
        for i in range(max(0, len(line) - 3))
    )

    total = sum(grams.values())

    diversity = len(grams) / max(1, total)

    return runs, coverage, diversity


# ==========================================
# HYBRID OCR TEXT CLEANING
# ==========================================

def clean_text(raw: str):

    if not isinstance(raw, str):

        raise TypeError(
            "OCR text must be a string."
        )

    changes = []
    warnings = []

    def record(kind, before, after="", **extra):

        changes.append({
            "type": kind,
            "removed_or_replaced": before,
            "replacement": after,
            **extra
        })

    # --------------------------------------
    # STEP 1: NORMALIZATION
    # --------------------------------------

    text = normalize_text(raw)

    if text != raw:

        changes.append({
            "type": "normalization",
            "tokenizer_symbols": raw.count("\u2581")
        })

    # --------------------------------------
    # STEP 2: LINE-LEVEL CLEANING
    # --------------------------------------

    lines = []

    for line in text.split("\n"):

        runs, coverage, diversity = (
            repetition_stats(line)
        )

        math_like = bool(MATH.search(line))

        non_ascii_letters = sum(
            ord(character) > 127
            and character.isalpha()
            for character in line
        )

        # Remove overwhelmingly repetitive
        # corrupted mathematical lines.

        if (
            len(line) >= MIN_CORRUPT_LENGTH
            and coverage >= MIN_LOOP_COVERAGE
            and diversity < 0.25
            and math_like
            and non_ascii_letters == 0
            and line.lstrip().startswith(
                ("$$", r"\[", r"\(")
            )
        ):

            record(
                "corrupted_math_loop",
                line,
                coverage=round(coverage, 3),
                ngram_diversity=round(diversity, 3)
            )

            continue

        # Remove likely generated descriptions.

        if (
            DESCRIPTION.fullmatch(line.strip())
            and re.search(
                r'\b(?:contains|shows|depicts|'
                r'checkmark|square|rectangle|'
                r'background|foreground)\b',
                line,
                re.I
            )
        ):

            record(
                "likely_generated_description",
                line
            )

            continue

        # Preserve potentially genuine formulas.

        if math_like:

            if runs or re.search(
                r'\b(?:equation|formula|function)\b',
                line,
                re.I
            ):

                warnings.append({
                    "type": "unverified_math_content",
                    "text": line
                })

            lines.append(line)

            continue

        # Collapse repeated alphabetic sequences.

        def collapse(match):

            unit = match.group(1)

            # Preserve numeric identifiers and
            # punctuation-only patterns.

            if (
                any(c.isdigit() for c in unit)
                or not any(c.isalpha() for c in unit)
            ):

                warnings.append({
                    "type": "unverified_repetition",
                    "text": match.group()
                })

                return match.group()

            record(
                "repeated_sequence",
                match.group(),
                unit
            )

            return unit

        lines.append(
            LOOP.sub(collapse, line)
        )

    text = "\n".join(lines)

    # --------------------------------------
    # STEP 3: PROTECT MATHEMATICAL BLOCKS
    # --------------------------------------

    protected_ranges = [
        match.span()
        for match in FORMULA.finditer(text)
    ]

    seen_blocks = set()
    seen_sentences = set()

    result = []

    # --------------------------------------
    # STEP 4: DUPLICATE CONTENT REMOVAL
    # --------------------------------------

    for match in re.finditer(
        r'\S(?:[\s\S]*?)(?=\n[ \t]*\n|\Z)'
        r'|\S(?=\Z)',
        text
    ):

        block = match.group().strip()

        if not block:
            continue

        # Preserve formula-bearing blocks.

        if (
            MATH.search(block)
            or any(
                start < match.end()
                and end > match.start()
                for start, end in protected_ranges
            )
        ):

            result.append(block)

            continue

        # Detect duplicate paragraphs.

        key = " ".join(block.split())

        if len(key) >= 20 and key in seen_blocks:

            record(
                "duplicate_paragraph",
                block
            )

            continue

        seen_blocks.add(key)

        # Detect duplicate sentences.

        parts = re.split(
            r'(?<=[.!?।॥])(?=\s|$)',
            block
        )

        kept = []

        for part in parts:

            key = " ".join(part.split())

            if (
                len(key) >= 12
                and key.endswith(
                    (".", "!", "?", "।", "॥")
                )
            ):

                if key in seen_sentences:

                    record(
                        "duplicate_sentence",
                        part
                    )

                    continue

                seen_sentences.add(key)

            kept.append(part)

        result.append(
            "".join(kept).strip()
        )

    # --------------------------------------
    # STEP 5: GENERATE CLEANED TEXT
    # --------------------------------------

    cleaned = "\n\n".join(
        block
        for block in result
        if block
    ).strip()

    # --------------------------------------
    # STEP 6: REMAINING LOOP VALIDATION
    # --------------------------------------

    for line in cleaned.splitlines():

        _, coverage, diversity = (
            repetition_stats(line)
        )

        if (
            len(line) >= MIN_CORRUPT_LENGTH
            and coverage >= MIN_LOOP_COVERAGE
        ):

            warnings.append({
                "type": "remaining_loop",
                "text": line,
                "coverage": round(coverage, 3)
            })

    return cleaned, changes, warnings
