import re


class PlateValidator:
    INDIAN_STATES = {
        "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA",
        "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH",
        "ML", "MN", "MP", "MZ", "NL", "OD", "PB", "PY", "RJ", "SK",
        "TN", "TR", "TS", "UK", "UP", "WB",
    }

    _DIGIT_TO_LETTER: dict[str, str] = {
        "0": "O", "1": "I", "8": "B", "5": "S",
        "6": "G", "2": "Z", "4": "A", "3": "B", "7": "T",
    }
    _LETTER_TO_DIGIT: dict[str, str] = {
        "O": "0", "I": "1", "B": "8", "S": "5",
        "G": "6", "Z": "2", "A": "4", "D": "0", "Q": "0", "U": "0",
    }

    def clean(self, text: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", text.upper())

    def _to_letter(self, c: str) -> str:
        return self._DIGIT_TO_LETTER.get(c, c)

    def _to_digit(self, c: str) -> str:
        return self._LETTER_TO_DIGIT.get(c, c)

    def validate_and_correct(self, raw: str) -> tuple[str, float]:
        text = self.clean(raw)

        if len(text) < 6 or len(text) > 13:
            return text, 0.0

        # BH series: 22BH1234AA
        if re.match(r"^\d{2}BH\d{4}[A-Z]{1,2}$", text):
            return text, 1.0

        # Standard format: SS DD [L/LL/LLL] NNNN  (lengths 8-10)
        for length in [10, 9, 8]:
            if len(text) != length:
                continue
            sc = self._to_letter(text[0]) + self._to_letter(text[1])
            rest = text[2:]

            for dd_len in [2, 1]:
                if len(rest) < dd_len + 1 + 4:
                    continue
                dist = "".join(self._to_digit(c) for c in rest[:dd_len])
                series_and_num = rest[dd_len:]

                for sl in [3, 2, 1]:
                    if len(series_and_num) != sl + 4:
                        continue
                    series = "".join(self._to_letter(c) for c in series_and_num[:sl])
                    num = "".join(self._to_digit(c) for c in series_and_num[sl:])
                    candidate = sc + dist + series + num
                    if re.match(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$", candidate):
                        return candidate, 1.0 if sc in self.INDIAN_STATES else 0.7

        # Fallback: brute-force position correction
        if len(text) >= 8:
            t = list(text)
            t[0] = self._to_letter(t[0])
            t[1] = self._to_letter(t[1])
            t[2] = self._to_digit(t[2])
            t[3] = self._to_digit(t[3])
            for i in range(-4, 0):
                t[i] = self._to_digit(t[i])
            for i in range(4, len(t) - 4):
                t[i] = self._to_letter(t[i])
            candidate = "".join(t)
            if re.match(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$", candidate):
                return candidate, 0.85 if candidate[:2] in self.INDIAN_STATES else 0.5

        return text, 0.2

    def is_valid(self, plate: str) -> bool:
        _, conf = self.validate_and_correct(plate)
        return conf >= 0.7
