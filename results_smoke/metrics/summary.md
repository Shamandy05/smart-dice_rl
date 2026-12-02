| board   | algorithm               | seeds   | moves         | success_%   | reward                     | converged_seeds   | episodes_to_converge   | timesteps_to_converge   |
|:--------|:------------------------|:--------|:--------------|:------------|:---------------------------|:------------------|:-----------------------|:------------------------|
| exp1    | Random policy           | 1       | 19.88         | 100.0       | 36.4                       | -                 | -                      | -                       |
| exp1    | BFS optimum (reference) | -       | 3             | 100.0       | 119.0 (path) / 120.0 (max) | -                 | -                      | -                       |
| exp1    | Q-Learning              | 1       | 4.00 ± 0.00   | 100.0 ± 0.0 | 118.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp1    | SARSA                   | 1       | 4.00 ± 0.00   | 100.0 ± 0.0 | 118.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp1    | DQN                     | 1       | 8.00 ± 0.00   | 100.0 ± 0.0 | 114.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp1    | PPO                     | 1       | 7.00 ± 0.00   | 100.0 ± 0.0 | 115.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp1    | A2C                     | 1       | 6.00 ± 0.00   | 100.0 ± 0.0 | 116.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp2    | Random policy           | 1       | 17.27         | 100.0       | 51.4                       | -                 | -                      | -                       |
| exp2    | BFS optimum (reference) | -       | 4             | 100.0       | 139.0 (path) / 140.0 (max) | -                 | -                      | -                       |
| exp2    | Q-Learning              | 1       | 4.00 ± 0.00   | 100.0 ± 0.0 | 139.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp2    | SARSA                   | 1       | 4.00 ± 0.00   | 100.0 ± 0.0 | 139.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp2    | DQN                     | 1       | 8.00 ± 0.00   | 100.0 ± 0.0 | 135.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp2    | PPO                     | 1       | 200.00 ± 0.00 | 0.0 ± 0.0   | -110.0 ± 0.0               | 0/1               | not converged          | not converged           |
| exp2    | A2C                     | 1       | 200.00 ± 0.00 | 0.0 ± 0.0   | -110.0 ± 0.0               | 0/1               | not converged          | not converged           |
| exp3    | Random policy           | 1       | 39.91         | 100.0       | 3.4                        | -                 | -                      | -                       |
| exp3    | BFS optimum (reference) | -       | 5             | 100.0       | 117.0 (path) / 158.0 (max) | -                 | -                      | -                       |
| exp3    | Q-Learning              | 1       | 7.00 ± 0.00   | 100.0 ± 0.0 | 157.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp3    | SARSA                   | 1       | 13.00 ± 0.00  | 100.0 ± 0.0 | 151.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp3    | DQN                     | 1       | 8.00 ± 0.00   | 100.0 ± 0.0 | 156.0 ± 0.0                | 0/1               | not converged          | not converged           |
| exp3    | PPO                     | 1       | 200.00 ± 0.00 | 0.0 ± 0.0   | -1068.0 ± 0.0              | 0/1               | not converged          | not converged           |
| exp3    | A2C                     | 1       | 21.00 ± 0.00  | 100.0 ± 0.0 | 143.0 ± 0.0                | 0/1               | not converged          | not converged           |