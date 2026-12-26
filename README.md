# Neural ODE Chaos

A small neural network learns the equations of motion of the Lorenz system from trajectory data alone, using a Neural ODE (Chen et al., 2018) and the adjoint method.

## Idea
The Lorenz system is a rule, `dx/dt = f(x)`, that says which way a point moves. Here the rule is hidden from the model. A network guesses it, an ODE solver follows the guess forward in time, and training corrects the network until the simulated path matches the data.

## Results on 20 unseen trajectories
| Measure | Value |
|---|---|
| Relative error of the learned vector field | 3.4% |
| Median valid prediction time | 10.7 time units (about 9.7 Lyapunov times) |

Valid time is how long the error stays below 0.4 of the attractor's spread. Individual trajectories vary widely (shortest 1.7 time units; 2 of 20 were still valid at the 20-unit limit). The data are simulated and noise-free. A check against a high-accuracy solver gave nearly the same numbers.

![Results](assets/phase1_results.png)

## Run
```bash
pip install -r requirements.txt
python phase1_lorenz.py --iters 6000
```

## Method
- 50 training trajectories, 10 time units each, step 0.02
- Network 3-64-64-64-3 with tanh, inputs and outputs normalised
- Random windows of 20 steps, batch of 128, Adam with cosine schedule, gradient clipping
