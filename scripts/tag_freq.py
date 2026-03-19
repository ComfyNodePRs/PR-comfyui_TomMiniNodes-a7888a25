import os
import re
from collections import Counter

# -----------------------------
# Settings
# -----------------------------

INPUT_DIR = r"E:\ComfyUI_windows_portable\ComfyUI\output\SaRennaLee_Training\2048"

TOP_N = 500  # how many words to output (highest frequency first)

# Save next to this script (predictable)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "top_words.txt")

# Regex to extract words (keeps letters, numbers, underscores)
WORD_REGEX = re.compile(r"[a-zA-Z0-9_]+")

# Optional filters (toggle as you like)
EXCLUDE_PURE_NUMBERS = True   # drops "2024", "123", etc.
MIN_LEN = 2                  # drops "a", "x", etc. (set to 1 to keep)


# -----------------------------
# Main logic
# -----------------------------

def parse_prompts(input_dir):
    counter = Counter()

    for filename in os.listdir(input_dir):
        if not filename.lower().endswith(".txt"):
            continue

        path = os.path.join(input_dir, filename)

        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().lower()
            words = WORD_REGEX.findall(text)

            if EXCLUDE_PURE_NUMBERS:
                words = [w for w in words if not w.isdigit()]

            if MIN_LEN > 1:
                words = [w for w in words if len(w) >= MIN_LEN]

            counter.update(words)

    return counter


def write_output(counter, output_file, top_n):
    with open(output_file, "w", encoding="utf-8") as f:
        for word, _count in counter.most_common(top_n):
            f.write(word + "\n")


def main():
    if not os.path.isdir(INPUT_DIR):
        print(f"Input directory not found: {INPUT_DIR}")
        return

    counter = parse_prompts(INPUT_DIR)
    write_output(counter, OUTPUT_FILE, TOP_N)

    print(f"Done. Wrote top {min(TOP_N, len(counter))} words to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
 