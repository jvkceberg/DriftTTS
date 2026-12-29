# Pipeline abstraction library for DriftTTS

I hope,

```py
class LJSpeech(Trackable, LightningDataModule): ...


class DriftTTS(Trackable, LightningModule): ...


class EMA(Trackable, Callback): ...
```

makes the reliable manifest of all automatically.

```py
class TrainingScope(Scope):
    datamodule: LJSpeech
    model: DriftTTS
    ema: EMA


scope = TrainingScope(
    datamodule=LJSpeech(
        root="./datasets/LJSpeech",
        batch_size=32,
    ),
    model=DriftTTS(
        features=80,
    ),
    ema=EMA(
        decay=0.999,
    ),
)
Manifest.of(scope).save("experiment.yaml")

trainer = L.Trainer(callbacks=[scope.ema])
trainer.fit(
    model=scope.model,
    datamodule=scope.datamodule,
)
trainer.save_checkpoint("experiment.ckpt")
```

then you can resume like:

```py
manifest = Manifest.load("experiment.yaml")

scope = manifest.reconstruct(TrainingScope)

trainer = L.Trainer(callbacks=[scope.ema])

trainer.fit(
    model=scope.model,
    datamodule=scope.datamodule,
    ckpt_path="experiment.ckpt",
)
```

or inference like:

```py
class InferenceScope(Scope):
    synthesizer: DriftTTSInference


manifest = Manifest.load("inference.yaml")
scope = manifest.reconstruct(InferenceScope)

state = torch.load("experiment.ckpt", weights_only=False)
keys = scope.synthesizer.state_dict().keys()
scope.synthesizer.load_state_dict(
    {key: value for key, value in state["state_dict"].items() if key in keys}
)

waveform = scope.synthesizer("Hello, drifttts!")
```
