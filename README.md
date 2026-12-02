# Audio-Visual Speech Separation

**Note:** This repository is a fork of a team project that I contribute to as a developer.

PyTorch implementations of Dolphin, RTFS-Net, and an audio-only RTFS-Net baseline
for two-speaker speech separation. This project was developed for the HSE DLA course.
Both audio-visual models use a frozen pretrained lipreading encoder.
Our best results come from Dolphin fine-tuned with dynamic mixing.

[Installation](#installation) · [Models](#pretrained-models) · [Data](#datasets) ·
[Inference](#inference) · [Metrics](#standalone-metric-calculation) ·
[Training](#training) · [Benchmark](#benchmark) · [Results](#results)

[Demo notebook](notebooks/demo.ipynb) · [Kaggle benchmark notebook](notebooks/avss-kaggle-benchmark.ipynb) · [Paper](paper/paper.pdf)

## Installation

Install dependencies in your Python environment from the repository root:

```bash
pip install -r requirements.txt
```

SRU needs a CUDA toolkit compatible with PyTorch and a C++20 compiler.
If `nvcc` is missing:

```bash
conda install -c nvidia cuda-toolkit
```

The [SRU version pinned in requirements.txt](https://github.com/k1ngofdarks/sru/commit/5f70654ab99989ef0a5d1bb62d231d5bcf62e47b)
contains the PyTorch 2.11 build fixes.

## Pretrained models

- [Dolphin + mixing](https://huggingface.co/dla-project/dolphin-mixing) — our final model.
- [Dolphin](https://huggingface.co/dla-project/dolphin)
- [RTFS-Net](https://huggingface.co/dla-project/rtfs-net)
- [RTFS-Net audio-only](https://huggingface.co/dla-project/rtfs-net-audio-only)

Inference downloads the weights from these public repositories automatically.
No login is needed. The audio-visual models include the video encoder weights.

## Datasets

We trained on a private course dataset with 20,000 training and 5,000 validation
mixtures. Each example contains a two-speaker mixture, the clean source recordings,
and synchronized mouth videos. Clips are 2 s long, with mono audio at 16 kHz
and 50 grayscale mouth frames per speaker.

The selected models were also evaluated on 3,000 LRS2-2Mix test mixtures
without fine-tuning on that dataset.

A [small subset](https://huggingface.co/datasets/dla-project/dla_small_dataset)
with 100 mixtures per split is available for testing and is downloaded by the benchmark notebook.

## Inference

### Custom directory

```text
custom_dataset/
├── audio/
│   ├── mix/speaker1_speaker2.wav
│   ├── s1/speaker1_speaker2.wav   # Optional references.
│   └── s2/speaker1_speaker2.wav   # Optional references.
└── mouths/
    ├── speaker1.npz
    └── speaker2.npz
```

Use mono 16 kHz audio in `.wav`, `.flac`, or `.mp3` format; the loader does not
resample it. Each mouth archive must contain a `data` array with shape
`[frames, height, width]`, normally uint8 grayscale frames of size 96 × 96.
The filename `speaker1_speaker2` sets source order and matches the two mouth files.
Reference sources in `s1/` and `s2/` are optional.

Run the final Dolphin model on a single GPU in FP16:

```bash
accelerate launch --config_file src/configs/accelerate/single.yaml --mixed_precision fp16 \
  inference.py --config-name inference_dolphin \
  inferencer.from_pretrained=dla-project/dolphin-mixing \
  datasets.val.data_dir=custom_dataset \
  dataloader.inference.batch_size=4 \
  inferencer.save_path=dolphin_custom
```

Predictions are saved as `data/saved/dolphin_custom/val/s1/<mixture_id>.wav`
and `data/saved/dolphin_custom/val/s2/<mixture_id>.wav`.
When both reference sources are available, all six metrics are printed after inference:
SI-SNR, SI-SNRi, SDR, SDRi, PESQ, and STOI.

For RTFS-Net, use `--config-name inference_rtfsnet` and
`inferencer.from_pretrained=dla-project/rtfs-net`. For the audio-only model, use
`dla-project/rtfs-net-audio-only` and add `datasets.val.audio_only=true pit=true`.
Mouth files are unnecessary for audio-only inference.

### Course validation and LRS2-2Mix test

To evaluate the course validation set, replace the custom-directory override.
Set `datasets.val.data_dir` and `datasets.val.index_dir` if needed.

For the prepared LRS2-2Mix test set:

```bash
accelerate launch --config_file src/configs/accelerate/single.yaml --mixed_precision fp16 \
  inference.py --config-name inference_dolphin \
  inferencer.from_pretrained=dla-project/dolphin-mixing \
  datasets=lrs2_2mix '~datasets.val' pit=false \
  datasets.test.validate_index=false dataloader.inference.batch_size=4 \
  inferencer.save_path=dolphin_lrs2_2mix
```

Override `datasets.test.data_dir` and `datasets.test.index_dir` to change the paths.
For audio-only evaluation, use `dla-project/rtfs-net-audio-only` and add
`datasets.test.audio_only=true pit=true`.

## Metric calculation

Calculate all six metrics from saved WAV files:

```bash
python evaluate.py \
  reference_dir=custom_dataset/audio \
  prediction_dir=data/saved/dolphin_custom/val
```

The reference directory must contain `mix/`, `s1/`, and `s2/`;
the prediction directory must contain `s1/` and `s2/` with matching mixture IDs.
Scores are printed and written to `<prediction_dir>/metrics.json`.
Add `pit=true` for audio-only predictions: matching is chosen by SI-SNR
and used for every metric. AV predictions retain mouth-video order.

## Training

Training metrics are logged to Comet ML.

Train Dolphin on a single GPU:

```bash
accelerate launch --config_file src/configs/accelerate/single.yaml --mixed_precision fp16 \
  train.py --config-name dolphin writer.run_name=dolphin_train \
  optimizer.lr=3e-4 dataloader.train.batch_size=1 dataloader.inference.batch_size=4 \
  trainer.gradient_accumulation_steps=4 trainer.n_epochs=80 \
  trainer.hf_push_to_hub=false ++compilation.disable=true
```

## Benchmark

Measure inference on a 2 s mixture and both mouth videos, including the video encoder:

```bash
python benchmark.py from_pretrained=dla-project/dolphin-mixing \
  precision=fp16 compile=true output=dolphin_benchmark.json
```

The script requires a GPU and uses the first course-validation example by default.
Change `dataset.data_dir` and `dataset.index_dir` for another dataset location.
It reports parameters, weight-file size, latency, peak allocated GPU memory,
RTF, and MACs, including a separate MAC count without the video encoder.
MAC counting excludes FFT/STFT, SRU recurrence, and elementwise operations.

## Results

Checkpoints are selected by validation SI-SNRi. Higher is better for all metrics;
SI-SNRi and SDRi are in dB.

| Model | Split | SI-SNRi | SDRi | PESQ | STOI |
| --- | --- | ---: | ---: | ---: | ---: |
| RTFS-Net audio-only | Course val | 9.465 | 9.978 | 1.892 | 0.8657 |
| RTFS-Net AV | Course val | 12.288 | 12.729 | 2.300 | 0.9130 |
| Dolphin + mixing | Course val | **14.255** | **14.755** | **2.578** | **0.9350** |
| RTFS-Net audio-only | LRS2-2Mix test | 9.698 | 10.221 | 1.935 | 0.8737 |
| RTFS-Net AV | LRS2-2Mix test | 12.756 | 13.144 | 2.395 | 0.9242 |
| Dolphin + mixing | LRS2-2Mix test | **14.762** | **15.141** | **2.691** | **0.9443** |

## Project structure

```text
.
├── train.py                 # Training, resume, and fine-tuning.
├── inference.py             # Separation, metrics, and WAV export.
├── evaluate.py              # Metrics for saved predictions.
├── benchmark.py             # Inference speed and resource measurements.
├── requirements.txt         # Dependencies.
├── src/
│   ├── configs/             # Hydra configurations.
│   ├── datasets/            # Datasets, dynamic mixing, and collate_fn.
│   ├── model/
│   │   ├── Dolphin/         # Dolphin.
│   │   ├── RTFSNet/         # Audio-visual and audio-only RTFS-Net.
│   │   └── video_encoder/   # Pretrained lipreading encoder.
│   ├── loss/                # Training losses.
│   ├── metrics/             # SI-SNR(i), SDR(i), PESQ, and STOI.
│   ├── trainer/             # Training and inference loops.
│   ├── transforms/          # Audio and video preprocessing.
│   ├── logger/              # Experiment logging.
│   └── utils/               # Checkpoints and initialization.
├── notebooks/               # Kaggle notebooks.
└── report/                  # Paper sources.
```

## Credits and license

Based on the [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).
Architectures follow [RTFS-Net](https://arxiv.org/abs/2309.17189) and
[Dolphin](https://arxiv.org/abs/2509.23610). Video features use the backbone of a
[pretrained lipreading model](https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks).
See [LICENSE](LICENSE).
