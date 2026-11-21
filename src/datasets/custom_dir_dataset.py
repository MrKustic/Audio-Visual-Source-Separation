from pathlib import Path

import soundfile as sf

from src.datasets.base_dataset import BaseDataset


class CustomDirDataset(BaseDataset):
    """Read audio/mix, optional audio/s1 and audio/s2, and mouths directories."""

    def __init__(self, data_dir, audio_only=False, required_sources=False, **kwargs):
        """
        Args:
            data_dir (str | Path): root of the custom directory.
            audio_only (bool): skip mouth loading and validation.
            required_sources (bool): require reference audios when True.
            **kwargs: BaseDataset options, including limit and validate_index.
        """
        self._data_dir = Path(data_dir)
        index = self._create_index()
        super().__init__(
            index,
            data_dir=self._data_dir,
            audio_only=audio_only,
            required_sources=required_sources,
            **kwargs,
        )

    def _create_index(self):
        """Match audio files by filename and mouths by speaker IDs in the stem."""
        index = []
        mix_dir = self._data_dir / "audio" / "mix"
        for mix_path in sorted(mix_dir.glob("*")):
            if mix_path.suffix.lower() not in (".wav", ".flac", ".mp3"):
                continue

            source_paths = []
            mouth_paths = []
            for i, source_id in enumerate(mix_path.stem.split("_"), start=1):
                source_path = self._data_dir / "audio" / f"s{i}" / mix_path.name
                source_paths.append(
                    source_path.relative_to(self._data_dir).as_posix()
                    if source_path.is_file()
                    else None
                )
                mouth_paths.append(f"mouths/{source_id}.npz")

            audio_info = sf.info(mix_path)
            index.append(
                {
                    "id": mix_path.stem,
                    "mix_path": mix_path.relative_to(self._data_dir).as_posix(),
                    "source_paths": source_paths,
                    "mouth_paths": mouth_paths,
                    "sample_rate": audio_info.samplerate,
                    "num_samples": audio_info.frames,
                    "audio_len": audio_info.duration,
                }
            )

        return index
