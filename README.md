# Generative AI Lab

A collection of hands-on deep learning experiments implemented in Python and PyTorch. The objective is to understand the internal mechanisms of generative models and sequence modelling rather than only call hosted AI APIs.

| Lab | Implementation | Dataset / focus |
|---|---|---|
| 1 | Autoencoder, PCA and t-SNE | MNIST representation learning |
| 2 | Variational autoencoder | Fashion-MNIST and latent sampling |
| 3 | Generative adversarial network | CelebA image generation |
| 4 | Encoder–decoder with additive attention | Sequence-to-sequence translation |

## Run locally

```bash
python -m venv .venv
# Activate the environment for your OS.
pip install -r requirements.txt
python tp1_genai.py
python tp2_geniai.py
python tp3_genai.py
python tp4_genai.py --help
```

Datasets may be downloaded by torchvision or KaggleHub, subject to their access terms. GPU acceleration is useful for training; use smaller configurations for experiments. The sequence-to-sequence script includes a `--smoke-test` option.

## Learning objectives
- Train and evaluate reconstruction models.
- Explain latent spaces and the VAE reparameterization trick.
- Understand generator/discriminator training.
- Implement attention and sequence modelling with PyTorch.

This repository contains academic experiments, not pretrained production models. Training runs and scores are not claimed by this README.
