# 🕹️ Atari Breakout Reinforcement Learning Agent (A2C + CNN)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-ALE%2FBreakout--v5-0081A5?style=for-the-badge&logo=openai&logoColor=white)
![Stable Baselines3](https://img.shields.io/badge/Stable--Baselines3-A2C%20CNN-4B0082?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

An end-to-end Deep Reinforcement Learning implementation that trains an **Advantage Actor-Critic (A2C)** agent with a **Convolutional Neural Network (`CnnPolicy`)** to play **Atari Breakout (`ALE/Breakout-v5`)** directly from raw pixel frames.

---

## 🛠️ Tech Stack & Skills Demonstrated
* **Deep Reinforcement Learning:** Advantage Actor-Critic (`A2C`) with `CnnPolicy` for visual feature extraction.
* **Environment Engineering:** Atari Learning Environment (`ale-py` + `Gymnasium`), vectorized parallel environments (`n_envs=4`), grayscale/resizing preprocessing via `make_atari_env`, and temporal motion capture using `VecFrameStack` (`n_stack=4`).
* **Experiment Tracking & Persistence:** TensorBoard logging (`Training/Logs`) and model checkpoint serialization (`Training/Saved Models/A2C_model.zip`).

---

## 📊 Training & Evaluation Results

| Metric / Stage | Configuration / Details | Result |
| :--- | :--- | :--- |
| **Random Policy Baseline** | 5 episodes (`action_space.sample()`) | **0.80** mean reward (`[1.0, 2.0, 0.0, 0.0, 1.0]`) |
| **Training Setup** | `A2C("CnnPolicy")`, `n_envs=4`, `n_stack=4`, `lr=0.0007` | **400,000 timesteps** (~32.7 mins @ ~204 FPS) |
| **Training Progression** | `ep_rew_mean` from 2k → 400k steps | **1.93** → **21.7** |
| **Final Policy Evaluation** | `evaluate_policy` over **10 episodes** | **23.10 ± 7.11** mean reward (~**28.9×** over random) |
### 📈 Training Progression
![Training Curves](assets/training_curves.png)

### 🏆 Evaluation Results
![Evaluation Results](assets/evaluation_results.png)
---

## 📂 Repository Structure

```text
RL-Atari-Game-Project/
├── Project 1-Breakout.ipynb          # Full training, saving, reloading & evaluation notebook
├── Training/
│   ├── Logs/                         # TensorBoard training logs (A2C_4)
│   └── Saved Models/
│       └── A2C_model.zip             # Trained 400k-step A2C CNN checkpoint
└── README.md