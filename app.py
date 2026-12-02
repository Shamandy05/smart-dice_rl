"""Streamlit UI for the Smart Dice Board Game.

    streamlit run app.py

Tabs:
  * Play        - you choose the dice value each turn (or roll a random die) and race the BFS optimum.
  * Watch AI    - load a pre-trained agent (or train one live) and watch it play step by step.
  * Compare     - human vs random vs trained agents vs BFS on the same board.
  * Results     - summary table and plots produced by ``experiments.run_all``.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from environments.board_generator import Board, generate_board
from evaluation.bfs_baseline import bfs_shortest_path, optimal_return_dp
from evaluation.metrics import evaluate_policy, random_policy, sb3_act_fn, tabular_act_fn
from training.config import ROOT, load_config, make_env
from visualization.board_visualizer import draw_board

TABULAR = ["Q-Learning", "SARSA"]
DRL = ["DQN", "PPO", "A2C"]
MODELS_DIR = ROOT / "results" / "trained_models"
DICE_FACES = ["⚀", "⚁", "⚂", "⚃", "⚄", "⚅"]
EVENT_ICON = {"ladder": "🪜 ladder", "snake": "🐍 snake", "goal": "🏁 goal", "invalid": "⛔ invalid (overshoot)",
              "normal": "➡️ normal"}

st.set_page_config(page_title="Smart Dice Board Game", page_icon="🎲", layout="wide")


# ---------------------------------------------------------------------------- cached helpers
@st.cache_data
def get_cfg() -> dict:
    return load_config()


@st.cache_data
def build_board(size: int, snakes: int, ladders: int, seed: int) -> dict:
    return generate_board(size, snakes, ladders, seed=seed).to_dict()


@st.cache_resource
def load_pretrained(algo: str, exp: str, seed: int):
    """Return an act_fn for a saved model, or None if the file is missing."""
    if algo in TABULAR:
        path = MODELS_DIR / f"{exp}_{algo}_seed{seed}_qtable.npy"
        if not path.exists():
            return None
        q = np.load(path)
        return lambda obs: int(q[int(obs)].argmax())
    path = MODELS_DIR / f"{exp}_{algo}_seed{seed}.zip"
    if not path.exists():
        return None
    from stable_baselines3 import A2C, DQN, PPO
    model = {"DQN": DQN, "PPO": PPO, "A2C": A2C}[algo].load(path, device="cpu")
    return sb3_act_fn(model)


def board_figure(board: Board, position: int, trail=None, title=None):
    fig, ax = plt.subplots(figsize=(7, 0.7 * np.ceil(board.size / 10) + 0.8))
    draw_board(board, ax, position, trail, title)
    fig.tight_layout()
    return fig


def show_board(slot, board: Board, position: int, trail=None, title=None) -> None:
    fig = board_figure(board, position, trail, title)
    slot.pyplot(fig, clear_figure=True)
    plt.close(fig)


def rollout(env, act_fn, seed: int = 0):
    """Play one greedy episode; returns a list of step dicts (including the start)."""
    obs, info = env.reset(seed=seed)
    steps = [{"position": info["position"], "dice": None, "event": "start", "reward": 0.0, "total": 0.0}]
    total, done = 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(int(act_fn(obs)))
        total += r
        steps.append({"position": info["position"], "dice": info["dice"], "event": info["event"],
                      "reward": r, "total": total})
        done = term or trunc
    return steps


# ---------------------------------------------------------------------------- sidebar: board setup
cfg = get_cfg()
st.sidebar.title("🎲 Smart Dice")
board_choice = st.sidebar.selectbox(
    "Board", key="board",
    options=["exp1", "exp2", "exp3", "custom"],
    format_func=lambda k: f"{k}  (N={cfg['boards'][k]['size']})" if k != "custom" else "custom board")
if board_choice == "custom":
    size = st.sidebar.slider("Board size N", 10, 100, 40, step=5)
    n_snakes = st.sidebar.slider("Snakes", 0, max(1, size // 10), min(4, size // 10))
    n_ladders = st.sidebar.slider("Ladders", 0, max(1, size // 10), min(4, size // 10))
    board_seed = st.sidebar.number_input("Board seed", 0, 10_000, 7)
else:
    b = cfg["boards"][board_choice]
    size, n_snakes, n_ladders, board_seed = b["size"], b["snakes"], b["ladders"], b["seed"]
try:
    board = Board.from_dict(build_board(size, n_snakes, n_ladders, int(board_seed)))
except RuntimeError:
    st.sidebar.error("Could not generate a valid board with these settings - try fewer snakes/ladders.")
    st.stop()

board_key = (size, n_snakes, n_ladders, int(board_seed))
exp = board_choice if board_choice != "custom" else None
max_steps = cfg["env"]["max_episode_steps"]
rewards = cfg["env"]["rewards"]
bfs = bfs_shortest_path(board)

st.sidebar.markdown(f"**Snakes** (head → tail): {', '.join(f'{h}→{t}' for h, t in sorted(board.snakes.items())) or '—'}")
st.sidebar.markdown(f"**Ladders** (bottom → top): {', '.join(f'{b}→{t}' for b, t in sorted(board.ladders.items())) or '—'}")
st.sidebar.markdown(f"**BFS optimum:** {len(bfs)} moves")
with st.sidebar.expander("Rewards"):
    st.table(pd.DataFrame({"reward": rewards}))

# Reset per-board state when the board changes.
if st.session_state.get("board_key") != board_key:
    st.session_state.board_key = board_key
    st.session_state.pop("game", None)
    st.session_state.pop("trained", None)

st.title("🎲 Smart Dice Board Game")
st.caption("Snakes & ladders where the dice value is a *decision*. Reach square N in as few moves as possible.")
tab_play, tab_ai, tab_cmp, tab_res = st.tabs(["🕹️ Play", "🤖 Watch AI", "📊 Compare", "📁 Results"])


# ---------------------------------------------------------------------------- tab 1: human play
def new_game() -> None:
    env = make_env(board, cfg)
    env.reset(seed=0)
    st.session_state.game = {"env": env, "trail": [1], "log": [], "total": 0.0, "done": False, "success": False}


def human_move(dice: int) -> None:
    g = st.session_state.game
    if g["done"]:
        return
    _, r, term, trunc, info = g["env"].step(dice - 1)
    g["total"] += r
    g["trail"].append(info["position"])
    g["log"].append({"move": len(g["log"]) + 1, "dice": dice, "event": EVENT_ICON[info["event"]],
                     "square": info["position"], "reward": r, "total": g["total"]})
    g["done"], g["success"] = term or trunc, term


with tab_play:
    if "game" not in st.session_state:
        new_game()
    g = st.session_state.game
    env = g["env"]
    left, right = st.columns([3, 2])
    with right:
        c1, c2, c3 = st.columns(3)
        c1.metric("Square", f"{env.position} / {board.size}")
        c2.metric("Moves", len(g["log"]))
        c3.metric("Reward", f"{g['total']:.0f}")
        if g["done"]:
            if g["success"]:
                diff = len(g["log"]) - len(bfs)
                st.success(f"🏁 Goal reached in **{len(g['log'])}** moves! "
                           + ("That's optimal! 🏆" if diff == 0 else f"BFS optimum is {len(bfs)} ({diff} more)."))
                if diff == 0:
                    st.balloons()
            else:
                st.error(f"Out of moves ({max_steps}-step limit).")
        else:
            st.markdown("**Choose your dice value:**")
            cols = st.columns(6)
            for d in range(1, 7):
                target = env.position + d
                hint = ("⛔" if target > board.size else "🏁" if target == board.size else
                        "🪜" if target in board.ladders else "🐍" if target in board.snakes else "")
                cols[d - 1].button(f"{DICE_FACES[d - 1]} {d} {hint}", key=f"dice{d}", on_click=human_move,
                                   args=(d,), width="stretch")
            st.button("🎲 Roll a random die instead", on_click=lambda: human_move(int(np.random.randint(1, 7))))
        st.button("🔄 New game", on_click=new_game, type="primary")
        with st.expander("💡 Show optimal (BFS) path"):
            st.write(" → ".join(f"{p} (+{d})" for p, d in bfs) + f" → {board.size}")
        if g["log"]:
            st.dataframe(pd.DataFrame(g["log"]).iloc[::-1], hide_index=True, width="stretch", height=260)
    with left:
        show_board(st, board, env.position, g["trail"], f"You are on square {env.position}")


# ---------------------------------------------------------------------------- tab 2: watch AI
with tab_ai:
    c1, c2, c3 = st.columns(3)
    algo = c1.selectbox("Algorithm", TABULAR + DRL, key="algo")
    source_opts = ["Pre-trained model", "Train now"] if exp else ["Train now"]
    source = c2.radio("Agent source", source_opts, horizontal=True, key="source")
    seed = c3.selectbox("Seed", [0, 1, 2])

    act_fn, hist, q = None, None, None
    if source == "Pre-trained model":
        act_fn = load_pretrained(algo, exp, seed)
        if act_fn is None:
            st.warning(f"No saved model for {algo} / {exp} / seed {seed} in `results/trained_models/`. "
                       "Use **Train now** or run `python -m experiments.run_all --full`.")
    else:
        if algo in TABULAR:
            budget = st.slider("Training episodes", 100, 10000,
                               cfg["tabular"]["episodes"].get(exp or "", 3000), step=100)
        else:
            budget = st.slider("Training timesteps", 5000, 200000,
                               cfg["drl"]["timesteps"].get(exp or "", 60000), step=5000)
            st.caption("Deep RL training runs on CPU and can take a minute or more.")
        key = (algo, seed, budget)
        trained = st.session_state.get("trained", {})
        if st.button(f"🏋️ Train {algo}", type="primary"):
            with st.spinner(f"Training {algo}..."):
                if algo in TABULAR:
                    from training.train_tabular import train_tabular
                    agent, h = train_tabular(algo, board, cfg, exp or "custom", seed, episodes=budget,
                                             epsilon_decay=None if exp else cfg["tabular"]["epsilon_decay"])
                    fn, qt = tabular_act_fn(agent), agent.q
                else:
                    from training.train_drl import train_drl
                    model, h = train_drl(algo, board, cfg, exp or "custom", seed, timesteps=budget)
                    fn, qt = sb3_act_fn(model), None
            trained[key] = (fn, h, qt)
            st.session_state.trained = trained
        if key in trained:
            act_fn, hist, q = trained[key]

    if act_fn is not None:
        steps = rollout(make_env(board, cfg), act_fn)
        last = steps[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Moves", len(steps) - 1, delta=f"{len(steps) - 1 - len(bfs)} vs BFS", delta_color="inverse")
        m2.metric("Total reward", f"{last['total']:.0f}")
        m3.metric("Reached goal", "Yes ✅" if last["event"] == "goal" else "No ❌")
        m4.metric("BFS optimum", f"{len(bfs)} moves")

        left, right = st.columns([3, 2])
        board_slot = left.empty()
        with right:
            speed = st.slider("Animation delay (s)", 0.1, 1.5, 0.5)
            animate = st.button("▶️ Animate game")
            step_i = st.slider("Step", 0, len(steps) - 1, len(steps) - 1)
            st.dataframe(pd.DataFrame([{"move": i, "dice": s["dice"], "event": EVENT_ICON.get(s["event"], s["event"]),
                                        "square": s["position"], "reward": s["reward"], "total": s["total"]}
                                       for i, s in enumerate(steps)][1:]),
                         hide_index=True, width="stretch", height=250)
        trail = [s["position"] for s in steps]
        if animate:
            for i in range(len(steps)):
                show_board(board_slot, board, trail[i], trail[:i + 1], f"{algo} | move {i} | square {trail[i]}")
                time.sleep(speed)
        else:
            show_board(board_slot, board, trail[step_i], trail[:step_i + 1],
                       f"{algo} | move {step_i} | square {trail[step_i]}")

        if hist is not None:
            st.subheader("Learning curves")
            k = 25
            rw = pd.Series(hist["episode_reward"]).rolling(k, min_periods=1).mean()
            mv = pd.Series(hist["episode_moves"]).rolling(k, min_periods=1).mean()
            cc1, cc2 = st.columns(2)
            cc1.caption(f"Reward per training episode (rolling {k})")
            cc1.line_chart(rw)
            cc2.caption(f"Moves per training episode (rolling {k})")
            cc2.line_chart(mv)

        if algo in TABULAR:
            if source == "Pre-trained model":
                q = np.load(MODELS_DIR / f"{exp}_{algo}_seed{seed}_qtable.npy")
            if q is not None:
                with st.expander("Q-table & greedy policy"):
                    df = pd.DataFrame(q[:-1], columns=[f"dice {d}" for d in range(1, 7)],
                                      index=pd.Index(range(1, board.size), name="square"))
                    df["best dice"] = q[:-1].argmax(axis=1) + 1
                    st.dataframe(df.style.format(precision=1, subset=df.columns[:-1])
                                 .background_gradient(cmap="RdYlGn", axis=1, subset=df.columns[:-1]),
                                 width="stretch")


# ---------------------------------------------------------------------------- tab 3: compare
with tab_cmp:
    st.markdown("Greedy evaluation of every available policy on the **same board** and evaluation seed.")
    n_eval = st.slider("Evaluation episodes", 10, 500, cfg["evaluation"]["episodes"], step=10)
    if st.button("📊 Run comparison", type="primary"):
        ev_seed = cfg["evaluation"]["seed"]
        rows = [{"policy": "Random", **random_policy(make_env(board, cfg), n_eval, ev_seed)}]
        if exp:
            for a in TABULAR + DRL:
                fn = load_pretrained(a, exp, 0)
                if fn is not None:
                    rows.append({"policy": f"{a} (pre-trained, seed 0)",
                                 **evaluate_policy(make_env(board, cfg), fn, n_eval, ev_seed)})
        for (a, s, b), (fn, _, _) in st.session_state.get("trained", {}).items():
            rows.append({"policy": f"{a} (trained here, seed {s}, budget {b})",
                         **evaluate_policy(make_env(board, cfg), fn, n_eval, ev_seed)})
        g = st.session_state.get("game")
        if g and g["done"]:
            rows.append({"policy": "You (last game)", "mean_moves": len(g["log"]),
                         "success_rate": 100.0 if g["success"] else 0.0, "mean_reward": g["total"]})
        rows.append({"policy": "BFS optimum", "mean_moves": len(bfs), "success_rate": 100.0,
                     "mean_reward": optimal_return_dp(board, max_steps, rewards)})
        df = pd.DataFrame(rows)[["policy", "mean_moves", "success_rate", "mean_reward"]]
        df.columns = ["Policy", "Mean moves", "Success %", "Mean reward"]
        st.dataframe(df.style.format(precision=2), hide_index=True, width="stretch")
        st.bar_chart(df.set_index("Policy")["Mean moves"])


# ---------------------------------------------------------------------------- tab 4: saved results
with tab_res:
    summary = ROOT / "results" / "metrics" / "summary.csv"
    if summary.exists():
        st.subheader("Experiment summary (3 seeds × 5 algorithms × 3 boards)")
        st.dataframe(pd.read_csv(summary), hide_index=True, width="stretch")
    else:
        st.info("No summary yet - run `python -m experiments.run_all --full`.")
    plots = sorted((ROOT / "results" / "plots").glob("*.png"))
    if plots:
        st.subheader("Plots")
        pick = st.multiselect("Show plots", [p.name for p in plots],
                              default=[p.name for p in plots if p.name.startswith(("01", "04", "05"))])
        for name in pick:
            st.image(str(ROOT / "results" / "plots" / name), caption=name, width="stretch")
