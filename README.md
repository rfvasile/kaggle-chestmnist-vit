# Kaggle Chest MNIST with ViT #

A ViT trained from scratch for 14-label chest X-ray classification. Metric: mean ROC AUC over the labels.

## Approach ##

The same ViT, implemented twice:

- `cfg_t0`: written by hand (`models/mdl_t0.py`). Used for the final model.
- `cfg_t1`: torchvision's `VisionTransformer` (`models/mdl_t1.py`).

Final model: `cfg_t0` × 3 seeds × 5 folds = 15 models, their logits averaged by `scripts/blend.py`.

## Results ##

| Model | CV AUC | Public LB | Private LB |
|---|---:|---:|---:|
| `cfg_t0`, one seed, 5 folds (best of 3) | 0.7717 | 0.78464 | 0.77307 |
| `blend_t0`: `cfg_t0` seeds 3–5 × 5 folds | 0.7849 | 0.78555 | 0.77496 |

Final submission: `blend_t0`. Every run: [docs/log.md](docs/log.md).

## Setup ##

``` shell
uv sync
export COMP=22-aie-437-vision-transformer-from-scratch-on-chest-mnist
uv run kaggle competitions download -c $COMP -p input/$COMP
bash -c "cd input/$COMP && unzip -o $COMP.zip && rm $COMP.zip"
```

## Run ##

``` shell
uv run python train_nn.py -C cfg_t0 --seed 5  # 5 folds, fixed seed
```

Final model: three seeds of `cfg_t0`, then their averaged logits.

``` shell
for s in 3 4 5; do uv run python train_nn.py -C cfg_t0 --seed $s; done
uv run python -m scripts.blend -C cfg_t0 --name t0 --keys logits --runs output/cfg_t0/*_seed{3,4,5}
```

## Submit ##

``` shell
uv run kaggle competitions submit -c $COMP -f output/blend_t0/<stamp>/submission.csv -m "blend_t0 <stamp>"
uv run kaggle competitions submissions -c $COMP  # scores
```
