"""Graphemes to Phonemes"""

import re
from abc import ABC, abstractmethod
from functools import cache, cached_property

import inflect
from phonemizer.backend import EspeakBackend
from reprise import Trackable
from unidecode import unidecode


@cache
def _inflect_engine() -> inflect.engine:
    return inflect.engine()


class G2P(Trackable, ABC):
    @abstractmethod
    def __call__(self, text: str) -> str: ...


class EspeakG2P(G2P):
    def __init__(self, language: str = "en-us") -> None:
        self.language = language

    @cached_property
    def backend(self) -> EspeakBackend:
        return EspeakBackend(
            language=self.language,
            preserve_punctuation=True,
            with_stress=True,
            language_switch="remove-flags",
        )

    def __call__(self, text: str) -> str:
        text = self._ignore_digit_grouper(text)
        text = self._unit_normalizer(text)
        text = self._decimal_normalizer(text)
        text = self._ordinal_normalizer(text)
        text = self._numeric_normalizer(text)
        text = self._lower_case(text)
        text = self._expand_abbreviation(text)
        text = self._assciize(text)
        text = self._remove_brackets(text)
        text = self._phonemize(text)
        text = self._remove_brackets(text)
        return self._collapse_whitespace(text)

    def _phonemize(self, grapheme_seq: str) -> str:
        [phoneme_seq] = self.backend.phonemize([grapheme_seq], strip=True)
        return phoneme_seq

    def _ignore_digit_grouper(self, text: str) -> str:
        pattern = re.compile(r"([0-9][0-9\,]+[0-9])")
        return re.sub(pattern, lambda m: m.group(1).replace(",", ""), text)

    @staticmethod
    def _expand_dollars(m: re.Match[str]) -> str:
        dollar_group = m.group(1)
        parts = dollar_group.split(".")

        # Abnormal format!
        # e.g. $5.4.2
        if len(parts) > 2:
            return dollar_group + " dollars"

        # Understandable format
        # e.g. $3.5, $.5, $3.
        dollars = int(parts[0]) if parts[0] else 0
        cents = int(parts[1]) if len(parts) > 1 and parts[1] else 0

        # Case 1: no-zero
        if dollars and cents:
            dollar_unit = "dollar" if dollars == 1 else "dollars"
            cent_unit = "cent" if cents == 1 else "cents"
            return f"{dollars} {dollar_unit}, {cents} {cent_unit}"

        # Case 2: dollar only
        if dollars:
            dollar_unit = "dollar" if dollars == 1 else "dollars"
            return f"{dollars} {dollar_unit}"

        # Case 3: cent only
        if cents:
            cent_unit = "cent" if cents == 1 else "cents"
            return f"{cents} {cent_unit}"

        # Case 4: None
        return "zero dollars"

    def _unit_normalizer(self, text: str) -> str:
        pound_pattern = re.compile(r"£([0-9\,]*[0-9]+)")
        dollar_pattern = re.compile(r"\$([0-9\.\,]*[0-9]+)")
        text = re.sub(pound_pattern, r"\1 pounds", text)
        return re.sub(dollar_pattern, self._expand_dollars, text)

    def _decimal_normalizer(self, text: str) -> str:
        pattern = re.compile(r"([0-9]+\.[0-9]+)")
        return re.sub(pattern, lambda m: m.group(1).replace(".", " point "), text)

    @staticmethod
    def _number_to_word(
        number: int | str,
        *,
        andword: str = "and",
        zero: str = "zero",
        group: int = 0,
    ) -> str:
        word = _inflect_engine().number_to_words(
            str(number), andword=andword, zero=zero, group=group
        )

        if type(word) is not str:
            raise ValueError("Exception while converting number to words")

        return word

    def _ordinal_normalizer(self, text: str) -> str:
        pattern = re.compile(r"[0-9]+(st|nd|rd|th)")
        return re.sub(pattern, lambda m: self._number_to_word(m.group(0)), text)

    def _expand_numbers(self, m: re.Match[str]) -> str:
        num = int(m.group(0))
        if num <= 1000 or num >= 3000:
            return self._number_to_word(num, andword="")
        if num == 2000:
            return "two thousand"
        if 2000 < num < 2010:
            return "two thousand " + self._number_to_word(num % 100)
        if num % 100 == 0:
            return self._number_to_word(num // 100) + " hundred"
        return self._number_to_word(
            num,
            andword="",
            zero="oh",
            group=2,
        ).replace(", ", " ")

    def _numeric_normalizer(self, text: str) -> str:
        pattern = re.compile(r"[0-9]+")
        return re.sub(pattern, self._expand_numbers, text)

    def _expand_abbreviation(self, text: str) -> str:
        abbreviations = [
            (re.compile(f"\\b{x[0]}\\.", re.IGNORECASE), x[1])
            for x in (
                ("mrs", "misess"),
                ("mr", "mister"),
                ("dr", "doctor"),
                ("st", "saint"),
                ("co", "company"),
                ("jr", "junior"),
                ("maj", "major"),
                ("gen", "general"),
                ("drs", "doctors"),
                ("rev", "reverend"),
                ("lt", "lieutenant"),
                ("hon", "honorable"),
                ("sgt", "sergeant"),
                ("capt", "captain"),
                ("esq", "esquire"),
                ("ltd", "limited"),
                ("col", "colonel"),
                ("ft", "fort"),
            )
        ]

        for regex, replacement in abbreviations:
            text = re.sub(regex, replacement, text)

        return text

    def _assciize(self, text: str) -> str:
        return unidecode(text)

    def _lower_case(self, text: str) -> str:
        return text.lower()

    def _remove_brackets(self, text: str) -> str:
        pattern = re.compile(r"[\[\]\(\)\{\}]")
        return re.sub(pattern, "", text)

    def _collapse_whitespace(self, text: str) -> str:
        pattern = re.compile(r"\s+")
        return re.sub(pattern, " ", text)
