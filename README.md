<div align="center">

# DriftTTS: One-stage Single Step Text-to-Speech via Generative Drifting

**Jaehyun Ahn, Dohyun Kim, Heeseung Kim<sup>†</sup>**

<sup>†</sup>Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2610.22960-b31b1b.svg)](https://arxiv.org/abs/2610.22960)
[![Demo](https://img.shields.io/badge/Demo-Page-4c71f2.svg)](https://drifttts.github.io/)
[![Checkpoints](https://img.shields.io/badge/🤗%20Hugging%20Face-Checkpoints-ffcc4d.svg)](https://huggingface.co/jvkceberg/DriftTTS)

<img src="assets/overview.png" alt="Overview of DriftTTS" width="85%">

</div>

Official implementation of **DriftTTS**, a one-stage approach that uses generative drifting to move iterative sampling from inference to training. On LJSpeech, DriftTTS achieves performance comparable to Matcha-TTS with NFE=10, using only **a single decoder call (NFE=1)**.

## Results

| Model        |  NFE  | WER (%) ↓ |      MOS ↑      | RTF (×10⁻³) ↓ |
| :----------- | :---: | :-------: | :-------------: | :-----------: |
| Matcha-TTS   |  10   |   1.93    |   4.38 ± 0.08   |     18.7      |
| RapFlow-TTS  |   2   |   1.82    |   4.42 ± 0.08   |     5.85      |
| Matcha-TTS   |   1   |   1.86    |   4.09 ± 0.10   |     4.15      |
|   + MeanFlow |   1   |   1.83    |   4.39 ± 0.07   |     4.19      |
| RapFlow-TTS  |   1   |   1.79    |   4.38 ± 0.08   |     4.19      |
| **DriftTTS** |   1   |   1.80    | **4.43 ± 0.08** |     4.41      |

See also, our [demo page](https://drifttts.github.io/) for samples!

## Installation

Required, follow official guides:

- [uv](https://docs.astral.sh/uv)
- [HiFi-GAN LJ_V1 Generator](https://github.com/jik876/hifi-gan)
- [FFmpeg](https://www.ffmpeg.org/)
- [espeak-ng](https://github.com/espeak-ng/espeak-ng)

> HiFi-GAN at `ckpts/LJ_V1` is recommended.

then, you can install DriftTTS:

```sh
uv add "drifttts @ git+https://github.com/jvkceberg/DriftTTS"
```

or, install manually:

```sh
git clone https://github.com/jvkceberg/DriftTTS
cd DriftTTS
uv sync
```

Your CLI is ready too!

```sh
uv run drifttts -h
```

> [!TIP]
> If you are too lazy (like me) to type `uv run` every time, just activate venv:
>
> ```sh
> source .venv/bin/activate
> ```

## Inference

1. Download official [checkpoint](https://huggingface.co/jvkceberg/DriftTTS) from :hugs: huggingface

   ```sh
   uvx --from huggingface_hub hf download jvkceberg/DriftTTS \
     ckpts/drifttts/inference/manifest.yaml \
     ckpts/drifttts/inference/checkpoint.pt \
     --local-dir .
   ```

2. Synthesize speech:

   ```sh
   uv run drifttts inference ckpts/drifttts/inference "Hello, world!"
   ```

## Train

> There exists a method not mentioned in the paper, which official checkpoint uses. Hope you [read](https://github.com/jvkceberg/DriftTTS/issues/1) before training.

1. Download MAE extractor checkpoint

   ```sh
   uvx --from huggingface_hub hf download jvkceberg/DriftTTS \
     ckpts/mel_mae/mae_resnet.pt \
     --local-dir .
   ```

   > You can prepare it on your own, already abstracted in [extractor](./src/drifttts/models/extractor.py).

2. run train!

   ```sh
   uv run drifttts train --output ckpts/my-drifttts
   ```

   > LJSpeech and its official split files are downloaded automatically into `data/`.

### Resume

Resuming **latest** checkpoint is supported.

```sh
uv run drifttts resume ckpts/my-drifttts
```

### Deploy

Inference uses a slimmer checkpoint than training to reduce file size. You can easily deploy it with:

```sh
uv run drifttts deploy ckpts/my-drifttts
```

## Citation

```bibtex
@misc{ahn2026driftttsonestagesinglestep,
      title={DriftTTS: One-stage Single Step Text-to-Speech via Generative Drifting}, 
      author={Jaehyun Ahn and Dohyun Kim and Heeseung Kim},
      year={2026},
      eprint={2610.22960},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2610.22960}, 
}
```
