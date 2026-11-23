import json
import time
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModel

from src.datasets.collate import collate_fn
from src.model import register_models
from src.utils.checkpoint_utils import resolve_checkpoint


@hydra.main(version_base=None, config_path="src/configs", config_name="benchmark")
@torch.inference_mode()
def main(config):
    register_models()
    checkpoint = resolve_checkpoint(config.from_pretrained)

    model = AutoModel.from_pretrained(checkpoint, local_files_only=True).cuda().eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    sample = instantiate(config.dataset)[0]
    batch = collate_fn([sample])
    inputs = {
        "mix_audios": batch["mix_audios"].cuda(),
        "mouth_videos": batch["mouth_videos"].cuda(),
        "audio_lengths": batch["audio_lengths"],
    }

    duration = sample["mix_audio"].shape[0] / sample["sample_rate"]
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
        config.precision
    ]
    inference_model = torch.compile(model) if config.compile else model

    with torch.autocast("cuda", dtype=dtype, enabled=config.precision != "fp32"):
        for _ in range(config.warmup):
            inference_model(**inputs)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        for _ in range(config.repeats):
            inference_model(**inputs)
            torch.cuda.synchronize()

        latency = (time.perf_counter() - start) / config.repeats
        memory = torch.cuda.max_memory_allocated() / 2**20

    with FlopCounterMode(display=False) as counter:
        model(**inputs)

    gmacs = counter.get_total_flops() / 2e9

    with FlopCounterMode(display=False) as counter:
        model.video_encoder(inputs["mouth_videos"].flatten(end_dim=1).unsqueeze(1))

    video_gmacs = counter.get_total_flops() / 2e9

    weight_files = list(checkpoint.glob("*.safetensors")) + list(
        checkpoint.glob("pytorch_model*.bin")
    )
    result = {
        "gpu": torch.cuda.get_device_name(),
        "precision": config.precision,
        "compile": config.compile,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "weights_mib": sum(path.stat().st_size for path in weight_files) / 2**20,
        "gmacs": gmacs,
        "gmacs_without_video_encoder": gmacs - video_gmacs,
        "latency_ms": latency * 1000,
        "peak_gpu_memory_mib": memory,
        "rtf": latency / duration,
    }

    output = Path(config.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
