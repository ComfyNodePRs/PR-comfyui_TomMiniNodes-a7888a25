

class TMN_TxtLoaderConcat7_WithToggle:
    """
    1x master multiline text (text0) + toggle + 7x multiline text boxes + delimiter
    plus 7 optional incoming STRING pins (text1_in..text7_in) shown at the top.

    Per-row merge:
      rowN = merge(textN, textN_in) using merge_joiner, skipping blanks.

    If use_master_text is True:
      concat = text0 (trimmed)
    Else:
      concat = join(delimiter) over merged rows (trimmed, skipping blanks)

    Delimiter / merge_joiner support:
      - "BREAK" (case-insensitive) => newline
      - escape sequences like "\\n\\n", "\\t"
      - literal text like ", "
    """

    @classmethod
    def INPUT_TYPES(cls):
        multi = {"multiline": True, "default": ""}

        return {
            "required": {
                "text0": ("STRING", multi),
                "use_master_text": ("BOOLEAN", {"default": False}),
                "text1": ("STRING", multi),
                "text2": ("STRING", multi),
                "text3": ("STRING", multi),
                "text4": ("STRING", multi),
                "text5": ("STRING", multi),
                "text6": ("STRING", multi),
                "text7": ("STRING", multi),
                "delimiter": ("STRING", {"default": ", "}),
                "merge_joiner": ("STRING", {"default": ", "}),
            },
            "optional": {
                "text1_in": ("STRING", {"forceInput": True, "default": ""}),
                "text2_in": ("STRING", {"forceInput": True, "default": ""}),
                "text3_in": ("STRING", {"forceInput": True, "default": ""}),
                "text4_in": ("STRING", {"forceInput": True, "default": ""}),
                "text5_in": ("STRING", {"forceInput": True, "default": ""}),
                "text6_in": ("STRING", {"forceInput": True, "default": ""}),
                "text7_in": ("STRING", {"forceInput": True, "default": ""}),
            },
        }

    RETURN_TYPES = (
        "STRING",  # text0
        "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING",  # merged text1..text7
        "STRING",  # concat
    )
    RETURN_NAMES = ("text0", "text1", "text2", "text3", "text4", "text5", "text6", "text7", "concat")
    FUNCTION = "run"
    CATEGORY = "TomMiniNodes/Text"

    @staticmethod
    def _decode_sep(s: str) -> str:
        s = (s or "")
        if s.strip().upper() == "BREAK":
            return "\n"
        try:
            return s.encode("utf-8").decode("unicode_escape")
        except Exception:
            return s

    @staticmethod
    def _merge_row(box_value: str, in_value: str, joiner: str) -> str:
        a = (box_value or "").strip()
        b = (in_value or "").strip()

        if not a and not b:
            return ""
        if a and not b:
            return a
        if b and not a:
            return b
        return f"{a}{joiner}{b}"

    def run(
        self,
        text0,
        use_master_text,
        text1, text2, text3, text4, text5, text6, text7,
        delimiter,
        merge_joiner,
        text1_in="", text2_in="", text3_in="", text4_in="", text5_in="", text6_in="", text7_in=""
    ):
        row_joiner = self._decode_sep(delimiter)
        merge_j = self._decode_sep(merge_joiner)

        t0_out = text0 or ""
        t0_trim = t0_out.strip()

        r1 = self._merge_row(text1, text1_in, merge_j)
        r2 = self._merge_row(text2, text2_in, merge_j)
        r3 = self._merge_row(text3, text3_in, merge_j)
        r4 = self._merge_row(text4, text4_in, merge_j)
        r5 = self._merge_row(text5, text5_in, merge_j)
        r6 = self._merge_row(text6, text6_in, merge_j)
        r7 = self._merge_row(text7, text7_in, merge_j)

        rows = [r1, r2, r3, r4, r5, r6, r7]

        if bool(use_master_text):
            concat = t0_trim
        else:
            cleaned = [r.strip() for r in rows if r.strip()]
            concat = row_joiner.join(cleaned)

        return (t0_out, r1, r2, r3, r4, r5, r6, r7, concat)