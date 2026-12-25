# 🧭 Compass

Compass is a GPT-style AI language model that I built and trained **from scratch**, with no pretrained weights. It runs fully in your browser: nothing you type leaves your device.

**Try it:** https://manojkadimisetty.github.io/compass/

- **Model (v1):** ~50M parameters, 8 transformer layers, written in PyTorch
- **Data:** Simple English Wikipedia + Databricks Dolly 15k questions and answers
- **Training:** free NVIDIA T4 GPU on Kaggle
- **In the browser:** a hand-written JavaScript engine (8-bit weights, KV cache)

Compass is a small experimental model and often gets facts wrong. For health, legal or money decisions, ask a qualified professional.

Built by **Sai Sri Manoj Kadimisetty**. Training data: Wikipedia contributors (CC BY-SA), Databricks Dolly 15k (CC BY-SA 3.0).
