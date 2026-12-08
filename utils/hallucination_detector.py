import re


# ======================================
# CONFIGURATION
# ======================================

REPETITION_THRESHOLD = 3
MAX_BLOCK_SIZE = 64


# ======================================
# PATTERN DEFINITIONS
# ======================================

FORMULA = re.compile(
    r'\$\$[^$\n]+\$\$'
    r'|\\\([^\n]+?\\\)'
    r'|\\\[[\s\S]+?\\\]'
    r'|\\(?:frac|sqrt|sum|int)\b'
    r'|(?<!\w)[A-Za-z][\w^]*\s*=\s*[^\n]+'
)

TOKEN = re.compile(r'\S+')

MATH_DELIMITER = re.compile(
    r'(?m)^(\$\$)\s*$'
)

SYMBOL_RUN = re.compile(
    r'([^\w\s])\1{4,}'
)


# ======================================
# HALLUCINATION PATTERN DETECTION
# ======================================

def detect(text, threshold=REPETITION_THRESHOLD):

    if not isinstance(text, str):

        raise TypeError("OCR text must be a string.")

    if threshold < 3:

        raise ValueError(
            "Repetition threshold must be at least 3."
        )

    if not text.strip():

        return []

    findings = []

    def add(
        kind,
        start,
        end,
        count=1,
        replacement=None
    ):

        findings.append({
            "kind": kind,
            "start": start,
            "end": end,
            "count": count,
            "text": text[start:end],
            "replacement": replacement
        })

    # ----------------------------------
    # FORMULA DETECTION
    # ----------------------------------

    for match in FORMULA.finditer(text):

        add(
            "formula_candidate",
            *match.span()
        )

    # ----------------------------------
    # STANDALONE MATH DELIMITERS
    # ----------------------------------

    for match in MATH_DELIMITER.finditer(text):

        add(
            "standalone_math_delimiter",
            *match.span()
        )

    # ----------------------------------
    # REPEATED SYMBOLS
    # ----------------------------------

    for match in SYMBOL_RUN.finditer(text):

        add(
            "symbol_run",
            *match.span()
        )

    # ----------------------------------
    # REPEATED WORDS, SENTENCES & BLOCKS
    # ----------------------------------

    tokens = list(TOKEN.finditer(text))

    values = [
        match.group()
        for match in tokens
    ]

    total_tokens = len(tokens)

    i = 0

    while i < total_tokens:

        best = None

        max_width = min(
            MAX_BLOCK_SIZE,
            (total_tokens - i) // threshold
        )

        for width in range(1, max_width + 1):

            block = values[i:i + width]

            count = 1

            while (
                values[
                    i + count * width:
                    i + (count + 1) * width
                ] == block
            ):

                count += 1

            if count >= threshold:

                end = i + count * width

                if best is None or end > best[0]:

                    best = (end, width, count)

        if best:

            end, width, count = best

            start_position = tokens[i].start()

            end_position = tokens[end - 1].end()

            first_occurrence = text[
                start_position:
                tokens[i + width - 1].end()
            ]

            add(
                "repeated_block",
                start_position,
                end_position,
                count,
                first_occurrence
            )

            i = end

        else:

            i += 1

    return sorted(
        findings,
        key=lambda item: (
            item["start"],
            item["end"]
        )
    )


# ======================================
# REDUCE CONFIRMED REPETITIONS
# ======================================

def reduce_repetitions(
    text,
    *,
    confirmed=False,
    threshold=REPETITION_THRESHOLD
):

    if not isinstance(text, str):

        raise TypeError("OCR text must be a string.")

    # Preserve original text unless removal
    # has been explicitly confirmed.

    if not confirmed:

        return text

    findings = detect(
        text,
        threshold=threshold
    )

    repeated_blocks = [
        finding
        for finding in findings
        if finding["kind"] == "repeated_block"
    ]

    for finding in reversed(repeated_blocks):

        text = (
            text[:finding["start"]]
            + finding["replacement"]
            + text[finding["end"]:]
        )

    return text


# ======================================
# COMPLETE HALLUCINATION ANALYSIS
# ======================================

def analyze_hallucinations(
    text,
    threshold=REPETITION_THRESHOLD
):

    findings = detect(
        text,
        threshold=threshold
    )

    repeated_blocks = [
        finding
        for finding in findings
        if finding["kind"] == "repeated_block"
    ]

    formula_candidates = [
        finding
        for finding in findings
        if finding["kind"] == "formula_candidate"
    ]

    symbol_runs = [
        finding
        for finding in findings
        if finding["kind"] == "symbol_run"
    ]

    math_delimiters = [
        finding
        for finding in findings
        if finding["kind"] == "standalone_math_delimiter"
    ]

    requires_review = bool(
        repeated_blocks
        or symbol_runs
        or math_delimiters
    )

    return {
        "requires_review": requires_review,
        "total_findings": len(findings),
        "repeated_blocks": len(repeated_blocks),
        "formula_candidates": len(formula_candidates),
        "symbol_runs": len(symbol_runs),
        "math_delimiters": len(math_delimiters),
        "findings": findings
    }