# Smart Dice Board Game: The Complete Project Guide (for the Final Discussion)

This guide explains the whole project in plain language: what the game is, how the agents learn, what
the results mean, and how to answer the questions you are likely to get. Every number here comes from
the real runs in `results/`.

---

## Contents
1. [The project in one minute](#1-the-project-in-one-minute)
2. [The game](#2-the-game)
3. [Reinforcement learning basics](#3-reinforcement-learning-basics)
4. [Turning the game into an MDP](#4-turning-the-game-into-an-mdp)
5. [The five algorithms](#5-the-five-algorithms)
6. [How training and evaluation work](#6-how-training-and-evaluation-work)
7. [Results and what they mean](#7-results-and-what-they-mean)
8. [BFS: the "cheat sheet" baseline](#8-bfs-the-cheat-sheet-baseline)
9. [The six advanced challenges](#9-the-six-advanced-challenges)
10. [The interactive UI](#10-the-interactive-ui)
11. [Code map: where everything lives](#11-code-map-where-everything-lives)
12. [Limitations (say these before they ask)](#12-limitations-say-these-before-they-ask)
13. [Discussion questions with model answers](#13-discussion-questions-with-model-answers)
14. [Glossary](#14-glossary)
15. [Cheat sheet: numbers to remember](#15-cheat-sheet-numbers-to-remember)

---

## 1. The project in one minute

> We built a **snakes-and-ladders** game where the player **chooses** the dice value (1–6) instead of
> rolling it. We then trained **five reinforcement-learning agents** (Q-Learning, SARSA, DQN, PPO, A2C)
> to play it on three boards (30, 50 and 100 squares). We compared them against a **random player** and
> the mathematically **optimal answer (BFS)**.
>
> **Result:** every agent really learns. They cut the game from about 20–40 moves (random) to 3–8 moves,
> and they collect almost the maximum possible reward. The simple tabular methods (Q-Learning, SARSA)
> learn **10–50× faster** than the deep-learning methods on these small boards. We also studied six
> harder variants: random dice, a one-time shield, changing boards, two players, bigger boards and
> different reward designs.

---

## 2. The game

- The board has squares **1 to N**. You start on square **1**; the goal is square **N**.
- Each turn you **choose** a dice value from 1 to 6 and move forward that many squares.
- **Ladder** 🪜: if you land on the bottom, you climb to the top (forward jump).
- **Snake** 🐍: if you land on the head, you slide down to the tail (backward jump).
- **Overshoot** ⛔: if the move would go past N, it is **invalid**: you stay where you are and get a penalty.
- Reaching **exactly N** ends the game. 🏁

### Rewards (the "score" that teaches the agent)
| What happened | Reward | Why |
|---|---|---|
| Reach the goal | **+100** | the main objective |
| Land on a ladder | **+20** | ladders are good |
| Normal move | **−1** | small cost per move → encourages finishing fast |
| Land on a snake | **−20** | snakes are bad |
| Invalid move (overshoot) | **−10** | don't waste turns |

### The three boards
| Board | Squares | Snakes | Ladders | Shortest possible game (BFS) |
|---|---|---|---|---|
| exp1 | 30 | 3 | 3 | **3 moves** |
| exp2 | 50 | 5 | 5 | **4 moves** |
| exp3 | 100 | 8 | 8 | **5 moves** |

Boards are generated **randomly but reproducibly** from a seed, so every algorithm plays exactly the
same board. Each generated board is checked to make sure that:
- ladders go up and snakes go down;
- no two snakes or ladders share a square (no chains);
- squares 1 and N are free;
- the goal can actually be reached (checked with BFS);
- there is **no "reward-farming loop"** (explained in [§4.3](#43-an-important-discovery-reward-farming-loops)).

**Example, board exp1 (N=30):**
- Snakes: 29→5, 18→15, 21→2
- Ladders: 4→17, 7→12, 8→24

---

## 3. Reinforcement learning basics

Reinforcement learning (RL) is **learning by trial and error**, like training a dog with treats.

```
          action (choose dice)
  AGENT  ───────────────────────►  ENVIRONMENT (the board)
    ▲                                   │
    └──────── new state + reward ◄──────┘
```

1. The **agent** looks at the **state** (which square am I on?).
2. It picks an **action** (which dice value?).
3. The **environment** moves the pawn and returns a **reward** and the **new state**.
4. Over thousands of games, the agent learns which actions lead to the most **total reward**.

Key words:
- **Episode** = one full game (from square 1 until the goal or the step limit).
- **Timestep** = one move (one dice choice).
- **Policy** = the agent's strategy: "on square s, choose dice d".
- **Return** = total reward collected in a game.
- **Discount factor γ (gamma) = 0.99**: future rewards count slightly less than immediate ones.
  γ close to 1 means "plan for the long term".

---

## 4. Turning the game into an MDP

An **MDP (Markov Decision Process)** is the mathematical form of an RL problem. It has five parts:

| MDP part | In our game |
|---|---|
| **States S** | the square the pawn is on: {1, …, N} |
| **Actions A** | the dice value: {1, 2, 3, 4, 5, 6} |
| **Transition** | new square = current + dice, then apply ladder/snake; overshoot = stay |
| **Reward R** | +100 / +20 / −1 / −20 / −10 (table above) |
| **Discount γ** | 0.99 |

### 4.1 Why is it an MDP? (the Markov property)
The next square and the reward depend **only on where you are now and which dice you choose**, not on
how you got there. History doesn't matter, so the problem is **Markov**. The rules never change
during the game (the model is **stationary**), and every game has a clear end (**episodic**).

### 4.2 State space vs action space
- **State space** = *where am I?* → N possible values (30, 50 or 100).
- **Action space** = *what can I do?* → always 6 values.

In code (Gymnasium), states are `Discrete(N)` (square − 1, because indexes start at 0) and actions
are `Discrete(6)` (action 0 means dice 1, …, action 5 means dice 6).

**Termination vs truncation:**
- *Terminated* = reached the goal (real end of the game).
- *Truncated* = hit the **200-step limit** (time ran out; not a real ending).

When the agent learns, it treats these two differently: after the goal there is no future reward, but
after a time limit the future still had value.

### 4.3 An important discovery: reward-farming loops
With +20 per ladder and −20 per snake, a cycle like **ladder → ladder → snake → back to the start of
the cycle** can earn **positive** reward overall. An agent that only wants maximum reward would
**loop forever instead of finishing**.

On one early exp2 board, the maximum possible reward within 200 steps was **1420** by looping, versus
**≈139** for simply finishing. That is **reward hacking**.

**Our fix:** we kept the official rewards but made the board generator **reject boards that contain
such a loop**. It detects them with the **Bellman-Ford** algorithm (looking for a "positive cycle").
That way, "maximise reward" and "reach the goal" mean the same thing. Challenge 6 studies the bad board
on purpose.

---

## 5. The five algorithms

We have two families of algorithms:

| Family | Algorithms | How they store knowledge | Library |
|---|---|---|---|
| **Tabular** | Q-Learning, SARSA | a table: one number per (square, dice) | written **by hand** |
| **Deep RL** | DQN, PPO, A2C | a neural network (2 layers × 64 neurons) | Stable-Baselines3 |

### 5.1 The Q-table idea
**Q(s, a)** = "how much total future reward do I expect if I'm on square **s**, choose dice **a**, and
then play well afterwards?"

For a 30-square board the table is **30 rows × 6 columns**. To play, look at your row and pick the
column with the highest number. Example from the trained exp1 agent, square 1:

| dice 1 | dice 2 | dice 3 | dice 4 | dice 5 | dice 6 |
|---|---|---|---|---|---|
| 110.5 | 86.3 | **115.1** | 111.2 | 92.0 | 80.9 |

→ The agent chooses **dice 3** (1 + 3 = square 4, which is a ladder to 17).

### 5.2 Q-Learning (off-policy)
After every move, update the table:

```
Q(s,a) ← Q(s,a) + α · [ r + γ · max Q(s', ·) − Q(s,a) ]
                        └───── target ─────┘
                        └────────── TD error ──────────┘
```
- **α (alpha) = 0.1**: the learning rate (how big each correction is).
- **r**: the reward just received.
- **max Q(s', ·)**: the **best** value available from the next square.

In plain words: *"My old guess was Q(s,a). What actually happened suggests r plus the best I can do
next. Move my guess 10% of the way toward that."*

**Worked example (very first game, table full of zeros):** the agent is on square 1 and picks dice 3 →
lands on 4 → ladder to 17 → reward **+20**.
```
Q(1, dice3) ← 0 + 0.1 · [ 20 + 0.99 · 0 − 0 ] = 2.0
```
Now dice 3 on square 1 looks a bit better than the others. Repeat thousands of times and good values
**spread backward** from the goal.

**Why "off-policy"?** The update uses the **best** next action (max), even if the agent actually takes
a random exploratory action next. It learns the value of the *greedy* policy while behaving
differently.

### 5.3 SARSA (on-policy)
Almost the same formula, but it uses the action the agent **really takes next** (a'):
```
Q(s,a) ← Q(s,a) + α · [ r + γ · Q(s', a') − Q(s,a) ]
```
The name comes from the five values it uses: **S**tate, **A**ction, **R**eward, next **S**tate, next
**A**ction.

**Difference in one sentence:** Q-Learning learns about the *perfect* future (as if it will play
greedily), while SARSA learns about its *real* future, including its own random exploration mistakes.
So SARSA tends to be **more careful** near dangers (snakes).

Classic picture: walking along a cliff edge. Q-Learning walks right next to the edge (shortest path);
SARSA keeps a safety distance because it knows it sometimes stumbles randomly.

SARSA is **not** in Stable-Baselines3, so we implemented it ourselves (`algorithms/sarsa.py`).

### 5.4 ε-greedy exploration (explore vs exploit)
At the start, the table is all zeros, so the agent knows nothing. If it always picked the "best"
action, it would never discover ladders.
- With probability **ε** → pick a **random** dice (explore 🔍).
- Otherwise → pick the **best known** dice (exploit 💰).
- ε starts at **1.0** (100% random) and decays every episode (×0.995 / 0.998 / 0.999 for the three
  boards) down to **0.05** (5% random).

Like a tourist in a new city: first try many restaurants, then mostly go to the best one.

### 5.5 DQN (Deep Q-Network)
The same idea as Q-Learning, but the table is replaced by a **neural network** that predicts Q-values.
Two tricks keep it stable:
1. **Replay buffer** (50,000 moves): store past moves and train on random mini-batches. This breaks
   the correlation between consecutive moves.
2. **Target network**: a frozen copy of the network computes the target and is updated every 500
   steps, so the target doesn't "move" while we chase it.

DQN's ε decays **linearly** from 1.0 to 0.05 over the first 30% of training.

**Why use it?** A table is impossible when there are millions of states. A network can **generalise**
to similar states it has never seen.

### 5.6 PPO (Proximal Policy Optimization)
This is a different family: **policy-gradient / actor-critic**.
- **Actor** = a network that directly outputs the policy (probability of each dice).
- **Critic** = a network that estimates how good a state is (V(s)).
- **Advantage** = "was this action better or worse than usual?" (computed with **GAE**, λ = 0.95).
- **Clipping (0.2)**: each update may change the policy by only about 20%. This prevents big
  destructive jumps, which is why PPO is stable and popular.

### 5.7 A2C (Advantage Actor-Critic)
A simpler actor-critic. It collects 16 steps, computes the **advantage A = R − V(s)**, and updates
the actor (do more of the actions with positive advantage) and the critic (predict values better). An
**entropy bonus** keeps it exploring. PPO is basically "A2C plus clipping plus several epochs per
batch".

### 5.8 Summary table
| | Q-Learning | SARSA | DQN | PPO | A2C |
|---|---|---|---|---|---|
| Learns | Q-values | Q-values | Q-values | policy + value | policy + value |
| Storage | table | table | neural net | neural nets | neural nets |
| On/off-policy | off | on | off | on | on |
| Exploration | ε-greedy | ε-greedy | ε-greedy | stochastic policy | stochastic policy + entropy |
| Training unit | episodes | episodes | timesteps | timesteps | timesteps |

---

## 6. How training and evaluation work

### 6.1 Training budgets
| Board | Tabular (episodes) | Deep RL (timesteps) |
|---|---|---|
| exp1 | 1,500 | 30,000 |
| exp2 | 3,000 | 60,000 |
| exp3 | 6,000 | 120,000 |

Each algorithm is trained **3 times with different random seeds (0, 1, 2)**, so we can report
mean ± standard deviation and avoid a single lucky run.

**Timesteps vs episodes:** 1 episode = 1 game ≈ several timesteps. Deep-RL libraries count
timesteps, so we log both and plot everything against episodes to compare fairly.

### 6.2 Fair evaluation
- Training and evaluation use **separate environment objects** with different seeds.
- Evaluation uses the **greedy policy** (no randomness: always the best action), **200 games**, a
  fixed seed (12345), and the same board for all algorithms.
- Because the game and the greedy policy are deterministic, all 200 evaluation games are identical.
  The ± in our tables therefore comes from the **3 training seeds**.

### 6.3 Metrics
| Metric | Meaning |
|---|---|
| **Mean moves** | how many moves to finish (lower = better) ⭐ the most informative |
| **Success rate** | % of games that reach the goal within 200 steps |
| **Mean reward** | total reward per game (higher = better) |
| **Convergence** | how many episodes until learning became stable |

### 6.4 Convergence criterion (precise definition)
"Converged" = the first evaluation point that begins **5 consecutive evaluation points** where:
1. success rate ≥ **95%** at every point, **and**
2. mean moves stays within **±10%** of the window's average.

Evaluations happen every 50 episodes (tabular) or every 2,000 timesteps (deep RL). If this never
happens, we report **"not converged"**; we never guess.

---

## 7. Results and what they mean

### 7.1 Main table (mean over 3 seeds, greedy policy)
| Board | Random | BFS (optimal moves) | Q-Learning | SARSA | DQN | PPO | A2C |
|---|---|---|---|---|---|---|---|
| exp1 (30) | 19.88 moves | 3 | 3.67 | 3.67 | **3.00** | 3.67 | 4.00 |
| exp2 (50) | 17.27 | 4 | **4.00** | **4.00** | **4.00** | **4.00** | **4.00** |
| exp3 (100) | 39.91 | 5 | 7.00 | 7.67 | 7.33 | 7.33 | 7.33 |

Reward (maximum possible from dynamic programming in brackets):
- exp1: about 118–120 (max 120)
- exp2: 139 for all (max 140)
- exp3: 156–157 (max 158); random play gets only 3.4!

### 7.2 Episodes needed to converge
| Board | Q-Learning | SARSA | DQN | PPO | A2C |
|---|---|---|---|---|---|
| exp1 | **50** | 117 | 3106 (2/3 seeds) | 1206 | 710 |
| exp2 | **67** | 100 | 1620 | 1030 | 3256 |
| exp3 | **133** | 217 | 1234 | 938 | 1024 |

### 7.3 The 6 key takeaways
1. **Learning is real.** Agents need 4–8× fewer moves than random play (exp3: 39.9 → about 7) and
   get within about 1 reward point of the theoretical maximum.
2. **Tabular wins on speed.** Q-Learning/SARSA converge in 50–217 episodes, while deep RL needs
   about 700–3300. With ≤100 states a table is perfect; neural networks are overkill here.
3. **All reach similar final quality.** There is no clear winner among DQN, PPO and A2C, and the
   differences are within the seed noise. We make no claim that one is superior.
4. **Q-Learning vs SARSA: almost identical.** SARSA converged a bit later on all boards and used 0.67
   more moves on exp3, but with 3 seeds this is a *hint*, not a proven difference. Our boards don't
   put snakes right next to the best route, which is where SARSA's caution would matter.
5. **Success rate doesn't separate anything.** Even random play finishes 100% of the time, because
   200 steps is a generous limit. That is why **moves** and **reward** are the important metrics.
6. **Bigger board = harder.** More moves, and more episodes to converge (Q-Learning: 50 → 67 → 133).

### 7.4 Wait, why do the agents use 7 moves on exp3 when BFS says 5?
This is the most interesting result and a likely discussion question.

| | Moves | Reward |
|---|---|---|
| BFS shortest path | **5** | 117 |
| RL agents | 7 | **≈157** |

**The agents are not wrong; they optimise a different goal.** BFS minimises **moves**. RL maximises
**reward**. On exp3, a slightly longer route that climbs **extra ladders** (+20 each) earns much
more reward. The agent did exactly what the reward told it to do.

**Proof:** in Challenge 6 we trained with a **goal-only reward**, and the agent found the **5-move**
path.

**Lesson:** *the reward function defines what "good" means.*

### 7.5 A real game: before vs after training (exp1)
- **Random player:** about 20 moves on average, wandering into snakes.
- **Trained Q-Learning agent:** 1 →(dice 3)→ 4 🪜 17 →(5)→ 22 →(5)→ 27 →(3)→ **30** 🏁.
  That's **4 moves** and reward 20 − 1 − 1 + 100 = **118**.
- **BFS optimum:** 1 →(1)→ 2 →(6)→ 8 🪜 24 →(6)→ **30** 🏁. That's **3 moves**, reward **119**.

GIFs: `results/demo/exp1_before_training.gif` and `exp1_after_training.gif`.

### 7.6 Plots to show (`results/plots/`)
| File | Shows |
|---|---|
| `01_reward_vs_episodes.png` | reward rising during training |
| `02_moves_vs_episodes.png` | moves dropping during training |
| `03_success_vs_episodes.png` | success rate during training |
| `04_q_learning_vs_sarsa.png` | the two tabular methods side by side |
| `05_dqn_ppo_a2c_comparison.png` | the three deep-RL methods |
| `06/07/08_*_by_board.png` | reward / success / moves for each board |
| `09_convergence_comparison.png` | how fast each algorithm converged |
| `board_exp1/2/3.png` | pictures of the boards |

---

## 8. BFS: the "cheat sheet" baseline

**BFS (Breadth-First Search)** treats the board as a graph (squares = nodes, dice choices = edges) and
finds the **shortest path** from 1 to N. It is exact and instant, but it **needs the full map** of the
board in advance.

We also use **dynamic programming (DP)** to compute the **maximum possible reward** (120 / 140 / 158).

BFS and DP are used **only as reference points**. The RL agents never see them.

### "Why use RL at all if BFS solves it?" (the research question)
Be honest: **on the basic game, BFS is the better tool.** It is exact, instant and simple. We used RL
here to learn and compare the methods. RL becomes necessary when BFS breaks:

| Situation | BFS | RL | Our evidence |
|---|---|---|---|
| **Random dice** | ❌ no fixed path exists | ✅ learns a *policy* for every situation | Challenge 1 & 2 |
| **Board changes every game** | must re-plan, needs the new map | ✅ can generalise | Challenge 3: 100% vs 57–61% |
| **Unknown rules / model** | ❌ needs the full model | ✅ learns from interaction | — |
| **Mixed objective** (reward, not just moves) | ❌ only shortest path | ✅ maximises any reward | §7.4 |
| **Opponents** | ❌ | ✅ | Challenge 4 |

---

## 9. The six advanced challenges

| # | Challenge | What we did | Result | Lesson |
|---|---|---|---|---|
| 1 | **Random dice** | the dice is rolled, not chosen | Without a choice there is **no decision** (a "Markov reward process"). Average game: 19.1 / 17.4 / 40.6 turns vs 3 / 4 / 5 with chosen dice | choosing the dice is what makes it an RL problem |
| 2 | **One-time snake shield** | after seeing the roll, decide whether to use your single shield to cancel a snake | Return: learned policy 62.15 (exp2) / 39.82 (exp3) vs never using it 50.94 / −2.23 | the shield helps a lot; the learned policy ≈ the simple rule "use it on the first snake". The state must include *shields left* |
| 3 | **New board every game** | test on 100 unseen boards | Agent trained on one board: **57–61%** success. PPO trained on changing boards with "look-ahead" features: **100%**, 3.2 moves (BFS 2.9) | to generalise, the agent must **see** the board, not just its square number |
| 4 | **Two players** | race against a rule-based opponent | Trained agent wins **89.6–100%**; a random-dice player wins 2.9–45.1% | RL works in competitive settings too |
| 5 | **DQN vs Q-Learning on big boards** | equal budget (≈153k steps), N = 100 / 200 / 400 | Moves (Q / DQN / BFS): 4/4/4, 9/8/3, **24/18/13** | as boards grow, the neural network starts to **win** (generalisation) |
| 6 | **Reward design** | change the rewards, evaluate with the official ones (exp3) | goal-only: **5 moves** ✅; step −5: 8; shaping: 7.7; **ladder +60: 0% success (loops forever)** ❌; loop board: 33% success, reward 927 | **reward design is critical**; bad rewards cause **reward hacking** |

Simple explanation for Challenge 6: if ladders pay too much, the agent becomes a gambler who rides
ladders and snakes forever to collect points and never finishes the game. It's like paying an employee
per email sent instead of per finished task.

---

## 10. The interactive UI

Run it with `streamlit run app.py` (full steps in [HOW_TO_RUN.md](HOW_TO_RUN.md)); it opens at
http://localhost:8501.

| Tab | Use it in the discussion to… |
|---|---|
| 🕹️ **Play** | let the examiner play: choose dice, see 🪜/🐍 hints, compare with the BFS optimum |
| 🤖 **Watch AI** | load a trained agent, animate its game step by step, see its Q-table; or **train live** |
| 📊 **Compare** | random vs all agents vs your game vs BFS on the same board |
| 📁 **Results** | the summary table and all plots |

Sidebar: switch between exp1 / exp2 / exp3, or build a **custom board**.

**Demo script for the discussion (about 3 minutes):**
1. Show the exp1 board in the sidebar and point out the snakes and ladders.
2. **Play** tab: play a game yourself and compare your move count with BFS.
3. **Watch AI** → Q-Learning (pre-trained) → ▶️ Animate: the agent finishes in 4 moves.
4. Open "Q-table & greedy policy" and explain one row (see [§5.1](#51-the-q-table-idea)).
5. **Train now** with about 500 episodes, live, and show the learning curves going up.
6. **Compare** tab: random ≈ 20 moves vs agents ≈ 3–4 vs BFS 3.
7. Switch to exp3 and explain why the agents take 7 moves instead of 5 ([§7.4](#74-wait-why-do-the-agents-use-7-moves-on-exp3-when-bfs-says-5)).

---

## 11. Code map: where everything lives

```
smart-dice-rl/
├── app.py                      ← Streamlit UI
├── demo.py                     ← console demo (before/after GIFs)
├── config/config.yaml          ← ALL settings (rewards, boards, hyper-parameters)
├── environments/
│   ├── board_generator.py      ← random, validated boards (+ loop rejection)
│   ├── dice_board_env.py       ← the game as a Gymnasium environment (core MDP)
│   └── random_dice_env.py      ← Challenges 1–3 (random dice, shield, dynamic board)
├── algorithms/
│   ├── tabular_base.py         ← Q-table + ε-greedy (shared)
│   ├── q_learning.py           ← Q-Learning update
│   ├── sarsa.py                ← SARSA update (hand-written)
│   └── dqn/ppo/a2c_agent.py    ← Stable-Baselines3 wrappers
├── training/                   ← train_tabular.py, train_drl.py, config loading
├── evaluation/
│   ├── metrics.py              ← moves, success %, reward
│   ├── convergence.py          ← the convergence criterion
│   └── bfs_baseline.py         ← BFS, DP optimum, loop detection (Bellman-Ford)
├── experiments/run_all.py      ← runs everything → tables + plots
├── challenges/                 ← Challenges 1–6 (incl. two-player env)
├── visualization/              ← board drawings, GIFs, plots
├── tests/                      ← 40 unit tests (pytest)
└── results/                    ← boards, logs, metrics, plots, trained models, demo GIFs
```

**Design choices worth mentioning:**
- **Everything is configurable** in `config.yaml`; nothing is hard-coded.
- **Reproducible:** fixed seeds for boards, training and evaluation.
- **Tested:** 40 unit tests cover transitions, rewards, termination, boards, TD updates, ε-greedy and
  model save/load.
- **Gymnasium-compatible:** the environment passes Stable-Baselines3's `check_env`.

---

## 12. Limitations (say these before they ask)

Mentioning these yourself shows understanding:
1. **The boards are easy** (optimal = 3–5 moves), so the algorithms barely differ.
2. **Only 3 seeds** (1 for the challenges) and **no statistical significance tests**. Small differences
   are hints, not proof.
3. **Success rate isn't informative** here because even random play gets 100%.
4. **No controlled experiment** on how the *number and placement* of snakes and ladders affect learning.
5. Convergence results depend on **our chosen criterion** (95%, ±10%, 5 points).
6. The N=400 board in Challenge 5 used 20/20 snakes/ladders instead of 32/32, because a loop-free
   32/32 board couldn't be generated.

**Possible future work:** harder boards, more seeds with statistical tests, snake/ladder ablation
studies, and partial observability (the agent can't see the whole board).

---

## 13. Discussion questions with model answers

**Q1. Why is this problem an MDP?**
The next square and reward depend only on the current square and the chosen dice (Markov property).
The rules are fixed (stationary), and the game ends at the goal (episodic).

**Q2. What's the difference between the state space and the action space?**
State = where the pawn is (N values). Action = which dice to choose (6 values). The state describes the
situation; the action is the decision.

**Q3. How does the reward function affect the learned behaviour?**
It defines what "good" means. With official rewards, agents took a 7-move route with more ladders
(reward 157) instead of the 5-move BFS route (117). Goal-only reward → 5 moves. A +60 ladder bonus →
the agent loops forever (0% success). That is reward hacking.

**Q4. What is the role of ε-greedy?**
It balances exploration (try random dice to discover ladders and snakes) and exploitation (use the best
known dice). Without it, the agent would get stuck on its first guesses. ε decays from 1.0 to 0.05 so
the agent explores early and exploits later.

**Q5. Q-Learning vs SARSA: what's the difference?**
Q-Learning updates toward the **best** next action (max), so it is off-policy. SARSA updates toward the
**actually chosen** next action, so it is on-policy. SARSA's values include the cost of its own random
mistakes.

**Q6. Why can they learn different policies?**
SARSA "knows" it explores randomly, so it avoids risky squares near snakes; Q-Learning assumes perfect
play and takes the risky shortest route. On our boards the best routes aren't next to snakes, so their
policies were almost the same (SARSA +0.67 moves on exp3, not statistically significant).

**Q7. How do the number and location of snakes and ladders matter?**
Ladders create shortcuts: on exp1, ladders 4→17 and 8→24 make a 3-move game possible. Bigger boards
with more features need more moves (BFS 3 → 4 → 5). Badly placed ladders and snakes can create reward
loops. We did *not* run a controlled ablation; that's future work.

**Q8. Which algorithm needs fewer episodes?**
Tabular: Q-Learning converged in 50–133 episodes and SARSA in 100–217. Deep RL needed about 700–3300.
For a small number of states, a table learns much faster than a neural network.

**Q9. What happens on larger boards?**
Everything gets harder: random play needs more moves (19.9 → 39.9), the optimal path is longer
(3 → 5), and convergence takes longer (Q-Learning: 50 → 67 → 133 episodes). On very large boards
(Challenge 5, N=400), DQN beat tabular Q-Learning (18 vs 24 moves) because neural networks generalise.

**Q10. How do the agents compare with BFS?**
In moves: equal on exp2, 0–1 more on exp1, 2–3 more on exp3. In reward: agents beat the BFS path (157
vs 117 on exp3). They optimise different objectives. BFS is the right tool for a known, deterministic
board; RL is needed for random dice, changing boards or unknown rules.

**Q11. Why do you need a separate evaluation environment?**
To measure the *learned policy* fairly, without exploration noise and without the training process
affecting the test. It is like taking an exam that's separate from homework.

**Q12. Why use multiple seeds?**
RL is noisy. One run could be lucky or unlucky. Three seeds let us report mean ± std and see whether
results are consistent.

**Q13. What happens with an invalid move?**
Reward −10, the pawn stays in place and the game continues. The game only ends at the goal or after
200 steps (truncation).

**Q14. What's the difference between terminated and truncated?**
Terminated = real end (reached the goal), so there is no future value to bootstrap. Truncated = time
limit, so the state still had future value. Our update stops bootstrapping only on true termination.

**Q15. What is the TD error?**
The difference between the target (r + γ·next value) and the current estimate Q(s,a). It is the
"surprise" signal the agent uses to correct itself.

**Q16. Why does DQN need a replay buffer and a target network?**
The replay buffer breaks the correlation between consecutive samples and reuses data. The target network
keeps the learning target stable. Without them, neural Q-learning often diverges.

**Q17. What makes PPO stable?**
The clipped objective: each update can change the policy by only about ±20%, so one bad batch can't
destroy the policy.

**Q18. What is reward hacking? Did you see it?**
When the agent maximises the reward in an unintended way. Yes: on the loop board, the agent collected
an average reward of 927 but finished only 33% of games. With a +60 ladder bonus it never finished. We
prevented it in the main experiments by rejecting loop boards (Bellman-Ford).

**Q19. Why is the success rate 100% even for random play?**
The 200-step limit is generous and invalid moves don't end the game, so even random play eventually
lands on N. That's why moves and reward are the real metrics.

**Q20. If you had more time, what would you do?**
Harder boards, more seeds with significance tests, an ablation of snake and ladder placement, and
partial observability.

---

## 14. Glossary

| Term | Simple meaning |
|---|---|
| **Agent** | the learner/player |
| **Environment** | the game/board |
| **State (s)** | current situation (the square) |
| **Action (a)** | decision (the dice value) |
| **Reward (r)** | immediate score for one move |
| **Return** | total reward in a game |
| **Policy (π)** | strategy: state → action |
| **Q(s,a)** | expected future reward of doing a in s |
| **V(s)** | expected future reward from state s |
| **Episode** | one full game |
| **Timestep** | one move |
| **α (alpha)** | learning rate (0.1) |
| **γ (gamma)** | discount factor (0.99) |
| **ε (epsilon)** | probability of a random action |
| **TD error** | target − current estimate |
| **On-policy** | learns about the policy it is actually following (SARSA, PPO, A2C) |
| **Off-policy** | learns about a different (greedy) policy (Q-Learning, DQN) |
| **Actor-critic** | actor picks actions; critic judges them |
| **Advantage** | how much better an action was than average |
| **Replay buffer** | memory of past moves for training |
| **Convergence** | learning has become stable |
| **Greedy policy** | always pick the best-known action (no exploration) |
| **BFS** | shortest-path search on a known graph |
| **Bellman-Ford** | algorithm that detects (positive/negative) cycles in a graph |
| **Reward hacking** | maximising reward in an unintended way |
| **Seed** | number that fixes the randomness, for reproducibility |
| **Gymnasium** | the standard Python API for RL environments |
| **Stable-Baselines3** | library with ready-made DQN, PPO, A2C |

---

## 15. Cheat sheet: numbers to remember

- **Rewards:** goal +100 · ladder +20 · move −1 · snake −20 · invalid −10
- **Boards:** 30/3/3 · 50/5/5 · 100/8/8 → BFS **3 / 4 / 5** moves
- **Max reward (DP):** 120 / 140 / 158
- **Random player:** 19.9 / 17.3 / 39.9 moves
- **Agents:** ≈3–4 / 4 / 7–8 moves, reward within ~1 of the max
- **Convergence:** tabular **50–217** episodes vs deep RL **~700–3300**
- **Hyper-parameters:** α = 0.1 · γ = 0.99 · ε 1.0 → 0.05 · 3 seeds · 200 eval games · 200-step limit
- **Loop board:** 1420 (looping) vs 139 (finishing) → rejected with Bellman-Ford
- **Challenge 3:** 57–61% (one board) vs **100%** (trained on varied boards)
- **Challenge 5 (N=400):** DQN 18 vs Q-Learning 24 vs BFS 13 moves
- **Challenge 6:** goal-only → **5 moves**; ladder +60 → **0% success**

> **One-sentence conclusion:** All five agents genuinely learned to play almost optimally. Simple
> tables learn fastest on small boards, neural networks start to pay off on large ones. The reward
> function decides what "optimal" means, and BFS is better when the board is known and fixed, while
> RL is needed when it's random, changing or unknown.

Good luck in the discussion! 🎲
