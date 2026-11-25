import soundfile as sf

from src.datasets.dla_dataset import DLADataset


class LRS2MixDataset(DLADataset):
    """Load the prepared 16-kHz LRS2-2Mix val/test mixtures and mouth crops."""

    def __init__(self, data_dir, index_dir, split="test", **kwargs):
        super().__init__(
            split=split,
            data_dir=data_dir,
            index_dir=index_dir,
            required_sources=True,
            **kwargs,
        )

    def _create_index(self):
        audio_split = {"val": "cv", "test": "tt"}[self._split]
        audio_dir = self._data_dir / "audio" / "wav16k" / "min" / audio_split
        index = []
        for mix_path in sorted((audio_dir / "mix").glob("*.wav")):
            video1, clip1, _, video2, clip2, _ = mix_path.stem.split("_")
            source_ids = [f"{video1}_{clip1}", f"{video2}_{clip2}"]
            info = sf.info(mix_path)
            index.append(
                {
                    "id": mix_path.stem,
                    "mix_path": mix_path.relative_to(self._data_dir).as_posix(),
                    "source_paths": [
                        (audio_dir / f"s{i}" / mix_path.name)
                        .relative_to(self._data_dir)
                        .as_posix()
                        for i in (1, 2)
                    ],
                    "mouth_paths": [
                        f"mouths/{source_id}.npz" for source_id in source_ids
                    ],
                    "sample_rate": info.samplerate,
                    "num_samples": info.frames,
                    "audio_len": info.duration,
                }
            )
        return index
