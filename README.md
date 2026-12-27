# Neural ODE Chaos

**Does a neural network that learns a chaotic system understand it, or only copy its paths?**

A small network is shown trajectories of the [Lorenz system](https://en.wikipedia.org/wiki/Lorenz_system) and never its equations. It is then tested on things that path-copying would not give for free.

![True and learned attractor](assets/attractor.png)

## The idea in one minute
The Lorenz system is a rule `dx/dt = f(x)`: at every point in space it says which way to move. Tiny differences in the starting point grow exponentially, so no forecast lasts forever.

* **Neural ODE:** the network learns the velocity `f`. A solver (RK4) follows it forward in time.
* **Step map (baseline):** a network of the same size learns the jump from one sample to the next, 0.02 time units later.

Forecast length is measured in **Lyapunov times** (about 1.1 time units), the time in which a small error grows by a factor of *e*.

## Findings

### 1. On clean, evenly sampled data, the simple baseline is just as good
| Model (20-step training, clean data) | Forecast length | Largest Lyapunov exponent | Smallest exponent |
|---|---|---|---|
| True system | | 0.90 | -14.57 |
| Neural ODE | 3.8 | 0.90 | -17.1 |
| Step map | 3.6 | 0.90 | -19.1 |

The forecast lengths overlap across seeds. The Neural ODE's advantage here is that it is continuous in time: asked for a half step (0.01), its error relative to the true change stays at about 3%. The step map cannot be asked that question.

### 2. It gets the chaos right and the contraction wrong
Both models reproduce the rate at which nearby paths separate (0.90). Both miss the rate at which paths collapse onto the attractor (-17 or -19 instead of -14.6). A likely reason is that the training data lie on the attractor, so the model hardly ever sees what happens off it.

### 3. The Neural ODE finds equilibria it was never shown
Solving `f(x) = 0` on the learned field gives all three fixed points of the true system, in all three seeds.

* The two wing centres are within 0.3 of the true positions, with rotation frequency 10.0 to 10.5 (true: 10.19).
* The origin is placed at height 1 to 2 (true: 0). Its unstable rate is 11.4 to 11.8 (true: 11.8). Its two stable rates are less accurate.

### 4. With noisy data, the training window matters more than the model
![Forecast length and long-run statistics](assets/forecast.png)

| Noise | Neural ODE, 1 step | Neural ODE, 20 steps | Step map, 1 step | Step map, 20 steps |
|---|---|---|---|---|
| 0% | 3.5 | 3.8 | 3.3 | 3.6 |
| 1% | 2.1 | 3.5 | 2.0 | 3.5 |
| 5% | 0.9 | 1.5 | 0.9 | 1.6 |

Training on 20 steps at a time, instead of 1, lengthens forecasts by about 65% to 80% under noise. On clean data the difference is within the spread between seeds. The dotted line in the figure is the difference between two samples of the *true* system, so values near or below it cannot be told apart.

### 5. Predicting settings it never trained on
The system has a control knob, `rho`. Both models were given `rho` as an extra input, trained at 28, 32, 36, 40 and 44 (all chaotic), and asked about every value from 15 to 60.

![Unseen rho](assets/unseen_rho.png)

* **Inside the training range** the chaos strength is accurate (mean error about 0.03).
* **Below it**, the median Neural ODE becomes clearly chaotic between rho = 21 and 22, as the true system does in this test (just below that it hovers near zero). The step map follows later. Individual seeds vary a lot, and some get the sign wrong.
* **Above it**, both increasingly underestimate the chaos (about 1.0 instead of 1.41 at rho = 60).

Between roughly rho = 22 and 24 the true system can show very long transients, so exponents measured over a finite time there need care.

## A testing mistake worth knowing about
An earlier version of this project reported forecasts of about 9.7 Lyapunov times. Its test trajectories had been warmed up for only 5 time units from starts near the origin, and many were still in slow, easy-to-predict spirals. The same model scored about 3.9 on properly settled trajectories. All numbers above use a 10-unit warm-up.

## Run it
```bash
pip install -r requirements.txt
pytest                  # measuring tools reproduce known values on the true system
python figures.py       # rebuild the figures from the saved results
python experiments.py   # skips runs already in results/; delete that folder to redo all 42 training runs (under an hour on 2 CPU cores)
```

| File | Contents |
|---|---|
| `chaos/system.py` | True system and data generation |
| `chaos/models.py` | Neural ODE, step map, training |
| `chaos/analysis.py` | Forecast length, long-run statistics, Lyapunov spectrum, fixed points |
| `experiments.py` | All experiments |
| `results/` | Raw numbers behind every figure and table |

## Method
* Network: 4-layer tanh MLP, width 64, normalised inputs and outputs
* 50 training trajectories of 500 samples, spacing 0.02, generated with a solver 4 times finer than the one the Neural ODE uses
* Adam with cosine schedule, batch 128, 4000 iterations, gradient clipping
* Gradients by backpropagating through the RK4 steps (windows are short, so the adjoint method is not needed)
* Each configuration uses 3 seeds; tables show the median over seeds of the median over 32 test trajectories (exponents: mean over seeds)

## Limits
One system, simulated data, small networks, 3 seeds, and no tuning of settings separately for each model.
