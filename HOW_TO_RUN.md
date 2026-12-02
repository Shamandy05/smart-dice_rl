# How to Run the Smart Dice RL Project

All commands are run from this folder (the one containing `app.py`, `demo.py` and `requirements.txt`).

## 1. Prerequisites
- Python 3.12 (3.10+ should work)
- About 3 GB of free disk space for PyTorch and the other packages

## 2. Create a virtual environment (recommended)

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

## 3. Install the dependencies
```bash
pip install -r requirements.txt
```

## 4. Check the installation (optional)
```bash
python -m pytest -q tests
```

## 5. Launch the game UI (Streamlit)
```bash
streamlit run app.py
```
Your browser opens at http://localhost:8501. If it doesn't, open that address yourself.
Press `Ctrl+C` in the terminal to stop the server.

What you can do in the UI:
| Tab | What it does |
|---|---|
| 🕹️ Play | Choose the dice value (1–6) each turn and try to match the BFS optimum |
| 🤖 Watch AI | Load a pre-trained agent (Q-Learning, SARSA, DQN, PPO, A2C) or train one live, then animate its game |
| 📊 Compare | Random vs. trained agents vs. your last game vs. BFS on the same board |
| 📁 Results | Experiment summary table and saved plots |

Use the sidebar to switch between boards `exp1` (N=30), `exp2` (N=50), `exp3` (N=100) or build a custom board.

> Pre-trained models are read from `results/trained_models/`. If that folder is empty, use **Train now** in the
> Watch AI tab, or run step 6 to train everything.

## 6. Train and evaluate from the command line (optional)
| Goal | Command |
|---|---|
| Train one tabular agent | `python -m training.train_tabular --algo Q-Learning --exp exp1 --seed 0` |
| Train one deep RL agent | `python -m training.train_drl --algo DQN --exp exp1 --seed 0` (also `PPO`, `A2C`) |
| Quick smoke run (writes to `results_smoke/`) | `python -m experiments.run_all --smoke` |
| Full experiments, tables and plots (~25 min) | `python -m experiments.run_all --full` |
| Advanced challenges 1–6 (~40 min) | `python -m challenges.run_challenges --which 1 2 3 4 5 6` (add `--quick` for a fast run) |
| Console demo with GIFs | `python demo.py --exp exp1` (add `--drl` to include DQN/PPO/A2C) |

Outputs go to `results/`: metrics in `results/metrics/`, plots in `results/plots/`, models in
`results/trained_models/`, demo GIFs in `results/demo/`.

## 7. Troubleshooting
- **`streamlit: command not found`**: run `python -m streamlit run app.py` instead.
- **Port 8501 already in use**: run `streamlit run app.py --server.port 8502`.
- **PowerShell won't activate the venv**: run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
- **`ModuleNotFoundError: environments`**: make sure you run the commands from this project folder.
- **"No space left on device" while installing**: free disk space; `pip cache purge` clears pip's download cache.
