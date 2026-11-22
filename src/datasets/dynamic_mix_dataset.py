import random

from src.datasets.dla_dataset import DLADataset


class DynamicMixDataset(DLADataset):
    """
    Generate new two-source training mixtures.
    """

    def __init__(self, split="train", *args, **kwargs):
        """
        Reuse the split index and keep one audio/video pair per source ID.
        """

        if split != "train":
            raise ValueError("Dynamic mixing is only supported for the train split")

        super().__init__(split, *args, **kwargs)

        sources = {}
        for item in self._index:
            for source_id, audio_path, mouth_path in zip(
                item["id"].split("_"), item["source_paths"], item["mouth_paths"]
            ):
                sources.setdefault(
                    source_id,
                    {
                        "id": source_id,
                        "audio_path": audio_path,
                        "mouth_path": mouth_path,
                        "sample_rate": item["sample_rate"],
                    },
                )
        self._sources = list(sources.values())

    def __getitem__(self, ind):
        sources = random.sample(self._sources, 2)
        source_audios = [
            self.load_audio(self._data_dir / source["audio_path"]) for source in sources
        ]

        mix_audio = source_audios[0] + source_audios[1]

        scale = mix_audio.abs().max().clamp_min(1.0)
        mix_audio = mix_audio / scale
        source_audios = [audio / scale for audio in source_audios]

        sample_rate = sources[0]["sample_rate"]

        instance_data = {
            "id": "_".join(source["id"] for source in sources),
            "mix_audio": mix_audio,
            "source_audios": source_audios,
            "mouth_videos": [
                (
                    self.load_video(self._data_dir / source["mouth_path"])
                    if not self._audio_only
                    else None
                )
                for source in sources
            ],
            "sample_rate": sample_rate,
            "num_samples": mix_audio.shape[0],
            "audio_len": mix_audio.shape[0] / sample_rate,
        }

        instance_data = self.preprocess_data(instance_data)

        return instance_data
