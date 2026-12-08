import re
import unicodedata

from collections import Counter

from utils.hallucination_detector import (
    analyze_hallucinations,
    reduce_repetitions
)


# ==========================================
# CONFIGURATION
# ==========================================

MIN_LOOP_REPEATS = 8
MIN_CORRUPT_LENGTH = 120
MIN_LOOP_COVERAGE = 0.65
REPETITION_THRESHOLD = 3


# ==========================================
# PATTERN DEFINITIONS
# ==========================================

CONTROL_CHARACTERS = re.compile(
    r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]'
)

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

DESCRIPTION_KEYWORDS = re.compile(
    r'\b(?:contains|shows|depicts|checkmark|'
    r'square|rectangle|background|foreground)\b',
    re.I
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

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Remove invalid control characters
    text = CONTROL_CHARACTERS.sub("", text)

    # Remove trailing spaces without disturbing
    # internal table spacing or tabs
    text = "\n".join(
        line.rstrip(" ")
        for line in text.split("\n")
    )

    # Limit excessive blank lines
    text = re.sub(
        r"\n{4,}",
        "\n\n\n",
        text
    )

    return text.strip("\n")


# ==========================================
# REPETITION STATISTICS
# ==========================================

def repetition_stats(line):

    runs = (
        list(LOOP.finditer(line))
        if len(line) >= MIN_LOOP_REPEATS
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
# ADVANCED OCR TEXT CLEANING
# ==========================================

def clean_text(
    raw,
    *,
    confirmed_repetitions=False
):

    if not isinstance(raw, str):

        raise TypeError(
            "OCR text must be a string."
        )

    changes = []
    warnings = []

    if not raw.strip():

        return "", changes, warnings

    # --------------------------------------
    # STEP 1: NORMALIZE TEXT
    # --------------------------------------

    text = normalize_text(raw)

    if text != raw:

        changes.append({
            "type": "normalization",
            "tokenizer_symbols": raw.count("\u2581"),
            "before_characters": len(raw),
            "after_characters": len(text)
        })

    # --------------------------------------
    # STEP 2: HALLUCINATION ANALYSIS
    # --------------------------------------

    analysis = analyze_hallucinations(
        text,
        threshold=REPETITION_THRESHOLD
    )

    for finding in analysis["findings"]:

        # A formula alone is not hallucination.
        if finding["kind"] == "formula_candidate":

            continue

        warnings.append({
            "type": finding["kind"],
            "text": finding["text"],
            "count": finding["count"],
            "start": finding["start"],
            "end": finding["end"],
            "requires_review": True
        })

    # --------------------------------------
    # STEP 3: CHECK CORRUPTED PATTERNS
    # --------------------------------------

    for line_number, line in enumerate(
        text.split("\n"),
        start=1
    ):

        if not line.strip():

            continue

        runs, coverage, diversity = (
            repetition_stats(line)
        )

        math_like = bool(MATH.search(line))

        non_ascii_letters = sum(
            ord(character) > 127
            and character.isalpha()
            for character in line
        )

        # Detect highly repetitive math loops.
        # Preserve the original until verified.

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

            warnings.append({
                "type": "corrupted_math_loop",
                "line_number": line_number,
                "text": line,
                "coverage": round(coverage, 3),
                "ngram_diversity": round(
                    diversity, 3
                ),
                "requires_review": True
            })

            continue

        # Detect possible generated descriptions.

        if (
            DESCRIPTION.fullmatch(line.strip())
            and DESCRIPTION_KEYWORDS.search(line)
        ):

            warnings.append({
                "type": "likely_generated_description",
                "line_number": line_number,
                "text": line,
                "requires_review": True
            })

        # Detect repetitive character sequences.

        if runs:

            warnings.append({
                "type": "repeated_sequence",
                "line_number": line_number,
                "text": line,
                "coverage": round(coverage, 3),
                "requires_review": True
            })

    # --------------------------------------
    # STEP 4: DETECT DUPLICATE CONTENT
    # --------------------------------------

    seen_blocks = set()
    seen_sentences = set()

    blocks = re.split(
        r"\n[ \t]*\n",
        text
    )

    for block in blocks:

        key = " ".join(block.split())

        if not key:

            continue

        # Detect duplicate paragraphs.

        if len(key) >= 20:

            if key in seen_blocks:

                warnings.append({
                    "type": "duplicate_paragraph",
                    "text": block,
                    "requires_review": True
                })

            seen_blocks.add(key)

        # Detect duplicate sentences.

        sentences = re.split(
            r"(?<=[.!?।॥])(?=\s|$)",
            block
        )

        for sentence in sentences:

            sentence_key = " ".join(
                sentence.split()
            )

            if (
                len(sentence_key) >= 12
                and sentence_key.endswith(
                    (".", "!", "?", "।", "॥")
                )
            ):

                if sentence_key in seen_sentences:

                    warnings.append({
                        "type": "duplicate_sentence",
                        "text": sentence.strip(),
                        "requires_review": True
                    })

                seen_sentences.add(sentence_key)

    # --------------------------------------
    # STEP 5: REDUCE CONFIRMED REPETITIONS
    # --------------------------------------

    if confirmed_repetitions:

        reduced = reduce_repetitions(
            text,
            confirmed=True,
            threshold=REPETITION_THRESHOLD
        )

        if reduced != text:

            changes.append({
                "type": "confirmed_repetition_reduction",
                "before_characters": len(text),
                "after_characters": len(reduced),
                "removed_characters": (
                    len(text) - len(reduced)
                )
            })

            text = reduced

    # --------------------------------------
    # STEP 6: RETURN CLEANED TEXT
    # --------------------------------------

    cleaned = normalize_text(text)

    return cleaned, changes, warnings


# ==========================================
# DETAILED CLEANING REPORT
# ==========================================

def process_text(raw):

    cleaned, changes, warnings = clean_text(raw)

    return {
        "raw_text": raw,
        "cleaned_text": cleaned,
        "raw_characters": len(raw),
        "cleaned_characters": len(cleaned),
        "modified": raw != cleaned,
        "requires_review": bool(warnings),
        "changes": changes,
        "warnings": warnings
    }