
import re


def clean_text(text):

    if not isinstance(text, str):
        raise ValueError("Text must be a string.")

    cleaned_lines = []

    for line in text.splitlines():

        line = line.strip()

        # Remove decorative separator lines
        if line and re.fullmatch(r"[-_=*~\s]+", line):
            continue

        # Keep meaningful text
        cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines)

    # Normalize spaces and tabs
    cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text)

    # Remove excessive blank lines
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)

    return cleaned_text.strip()

from collections import Counter
import re


def normalize_line(line):
    """Normalize a line for comparison without changing its original text."""
    line = line.lower().strip()
    line = re.sub(r"\s+", " ", line)
    line = re.sub(r"\d+", "#", line)  # so "Page 3" and "Page 4" look the same
    return line


def remove_repeated_headers_footers(
    pages,    #consist of page number and pages text as dict
    top_lines=3,
    bottom_lines=3,
    frequency_threshold=0.6
):
    """
    Remove high-frequency repeated lines near page beginnings and endings.

    pages: list of dictionaries containing page_number and text.
    """

    if not isinstance(pages, list):
        raise ValueError("pages must be a list.")

    if not pages:
        return []

    if not 0 < frequency_threshold <= 1:
        raise ValueError("frequency_threshold must be between 0 and 1.")

    page_lines = [
        page["text"].splitlines()
        for page in pages
    ]

    total_pages = len(page_lines)

    top_counter = Counter()
    bottom_counter = Counter()

    # Step 1: Count recurring lines near the top and bottom
    for lines in page_lines:

        non_empty_lines = [
            line.strip()
            for line in lines
            if line.strip()
        ]

        top_candidates = non_empty_lines[:top_lines]
        bottom_candidates = non_empty_lines[-bottom_lines:]

        top_counter.update(
            normalize_line(line)
            for line in top_candidates
        )

        bottom_counter.update(
            normalize_line(line)
            for line in bottom_candidates
        )

    # Step 2: Identify repeated candidates
    min_frequency = max(
        2,
        int(total_pages * frequency_threshold + 0.999999)
    )

    repeated_headers = {
        line
        for line, count in top_counter.items()
        if count >= min_frequency
    }

    repeated_footers = {
        line
        for line, count in bottom_counter.items()
        if count >= min_frequency
    }

    # Step 3: Remove detected lines
    cleaned_pages = []

    for page, lines in zip(pages, page_lines):

        cleaned_lines = []

        non_empty_lines = [
            line.strip()
            for line in lines
            if line.strip()
        ]

        top_set = {
            normalize_line(line)
            for line in non_empty_lines[:top_lines]
        }

        bottom_set = {
            normalize_line(line)
            for line in non_empty_lines[-bottom_lines:]
        }

        for line in lines:

            normalized = normalize_line(line)

            if normalized in repeated_headers and normalized in top_set:
                continue

            if normalized in repeated_footers and normalized in bottom_set:
                continue

            cleaned_lines.append(line)

        cleaned_pages.append({
            **page,
            "text": clean_text("\n".join(cleaned_lines))
        })

    return cleaned_pages
