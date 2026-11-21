import json
from pathlib import Path

import hydra
import soundfile as sf
import torch
from hydra.utils import instantiate
from tqdm.auto import tqdm

from src.metrics.tracker import MetricTracker


def audio_files(directory):
    return {
        path.stem: path
        for path in Path(directory).iterdir()
        if path.is_file() and path.suffix.lower() in (".wav", ".flac", ".mp3")
    }


def load_audio(path):
    audio, sample_rate = sf.read(path, dtype="float32")
    return torch.from_numpy(audio), sample_rate


@torch.inference_mode()
def evaluate(reference_dir, prediction_dir, metrics):
    reference_dir = Path(reference_dir)
    prediction_dir = Path(prediction_dir)
    references = {
        name: audio_files(reference_dir / name) for name in ("mix", "s1", "s2")
    }
    predictions = {name: audio_files(prediction_dir / name) for name in ("s1", "s2")}
    ids = sorted(predictions["s1"])
    if not ids:
        raise ValueError("No predicted audio files found")

    metric_tracker = MetricTracker(*[metric.name for metric in metrics])

    for sample_id in tqdm(ids, desc="Evaluating", unit="mix"):
        mix_audio, sample_rate = load_audio(references["mix"][sample_id])

        source_audios = torch.stack(
            [load_audio(references[name][sample_id])[0] for name in ("s1", "s2")]
        )
        pred_sources = torch.stack(
            [load_audio(predictions[name][sample_id])[0] for name in ("s1", "s2")]
        )

        batch = {
            "mix_audios": mix_audio.unsqueeze(0),
            "source_audios": source_audios.unsqueeze(0),
            "pred_sources": pred_sources.unsqueeze(0),
            "audio_lengths": torch.tensor([mix_audio.shape[0]]),
            "sample_rates": torch.tensor([sample_rate]),
        }
        for metric in metrics:
            metric_tracker.update(metric.name, metric(**batch))

    return {
        "num_mixtures": len(ids),
        "metrics": metric_tracker.result(),
    }


@hydra.main(version_base=None, config_path="src/configs", config_name="evaluate")
def main(config):
    """Calculate metrics for saved predictions and write their averages to JSON."""
    metrics = instantiate(config.metrics)
    result = evaluate(config.reference_dir, config.prediction_dir, metrics["inference"])

    output_path = Path(config.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

    print(json.dumps(result, indent=2, allow_nan=False))
    print(f"Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
