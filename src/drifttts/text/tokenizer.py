from abc import ABC, abstractmethod

from reprise import Trackable

from .g2p import G2P


class Tokenizer(Trackable, ABC):
    @property
    @abstractmethod
    def vocab_size(self) -> int: ...

    @abstractmethod
    def encode(self, text: str) -> list[int]: ...

    @abstractmethod
    def decode(self, ids: list[int]) -> str: ...


class IPATokenizer(Tokenizer):
    symbols = (
        "_"  # <- pad token
        ';:,.!?¡¿—…"«»“” '
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
        "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸ"
        "θœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
    )

    def __init__(self, g2p: G2P, add_blank: bool = True) -> None:
        self.g2p = g2p
        self.add_blank = add_blank
        self.symbol_to_id = {symbol: index for index, symbol in enumerate(self.symbols)}

    @property
    def vocab_size(self) -> int:
        return len(self.symbols)

    def encode(self, text: str) -> list[int]:
        ids = []
        for symbol in self.g2p(text):
            try:
                ids.append(self.symbol_to_id[symbol])
            except KeyError:
                raise ValueError(f"Unexpected symbol: {symbol}") from None

        if not self.add_blank:
            return ids

        blanked = [0] * (len(ids) * 2 + 1)
        blanked[1::2] = ids
        return blanked

    def decode(self, ids: list[int]) -> str:
        if self.add_blank:
            ids = ids[1::2]

        symbols = ""
        for index in ids:
            if index >= self.vocab_size or index < 0:
                raise ValueError(f"Unexpected id: {index}")
            symbols += self.symbols[index]
        return symbols
