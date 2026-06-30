import easyocr


class OCREngine:
    def __init__(self, gpu: bool = False):
        self._gpu = gpu
        self._reader: easyocr.Reader | None = None

    def _ensure_loaded(self) -> None:
        if self._reader is None:
            self._reader = easyocr.Reader(["en"], gpu=self._gpu, verbose=False)

    def read_text(
        self,
        image,
        allowlist: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ",
        text_threshold: float = 0.35,
        low_text: float = 0.25,
        link_threshold: float = 0.4,
        min_size: int = 10,
        batch_size: int = 4,
    ) -> list:
        self._ensure_loaded()
        return self._reader.readtext(
            image,
            allowlist=allowlist,
            detail=1,
            paragraph=False,
            text_threshold=text_threshold,
            low_text=low_text,
            link_threshold=link_threshold,
            min_size=min_size,
            batch_size=batch_size,
        )
