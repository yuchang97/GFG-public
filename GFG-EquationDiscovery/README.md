# GFG-EquationDiscovery

This directory contains the code used for equation discovery on a 2D circle rotation system with non-uniform time steps. The main method is GFG, and the included baselines are FD, IRK-SINDy, MENN, and SMNN.

Each method reports the learned equations together with two rollout metrics:

- One-step MSE
- Valid Prediction Time (VPT)

The GFG environment can be recreated with uv. FD and SMNN reuse the GFG environment, while IRK-SINDy and MENN provide their own uv environments under their baseline directories.

## Directory Layout

```text
GFG-EquationDiscovery/
├── .python-version                       # Python version used by uv
├── pyproject.toml                        # uv project dependencies
├── uv.lock                               # locked dependency resolution
├── equation_discovery_vq_camera.py      # GFG equation discovery
├── gfg_equation_discovery.sh            # GFG run script
├── data/
│   ├── circle_nonuniform_ang120_240_n200.h5ad
│   └── circle_ode_data_gen_nonuniform.py
├── model/                               # GFG model components
└── baselines/
    ├── fd/
    ├── irk/
    ├── menn/
    └── smnn/
```



## Data

The default dataset is:

```text
data/circle_nonuniform_ang120_240_n200.h5ad
```

It contains 200 points from a 2D circle rotation ODE. The angular increment between adjacent points is sampled from 120 to 240 degrees, which produces non-uniform and relatively large time steps.

## Run GFG



### Environment setup and activation

Set up and activate the uv environment from the `GFG-EquationDiscovery` directory:

```bash
cd GFG-EquationDiscovery
uv sync --locked
source .venv/bin/activate
```



### Run the experiment

Run the main GFG equation discovery pipeline from the `GFG-EquationDiscovery` directory:

```bash
bash gfg_equation_discovery.sh
```

The script runs `equation_discovery_vq_camera.py`, trains the GFG model, discovers equations from the predicted velocity field, and reports the learned equations, One-step MSE, and VPT.

## Run Baselines

Run each baseline from its own directory.

FD:

```bash
cd GFG-EquationDiscovery
uv sync --locked
source .venv/bin/activate
cd baselines/fd
bash run_circle.sh
```

IRK-SINDy:

```bash
cd GFG-EquationDiscovery/baselines/irk
uv sync --locked
source .venv/bin/activate
bash run_circle_nonuniform.sh
```

MENN:

```bash
cd GFG-EquationDiscovery/baselines/menn
uv sync --locked
source .venv/bin/activate
bash run_circle.sh
```

SMNN:

```bash
cd GFG-EquationDiscovery
uv sync --locked
source .venv/bin/activate
cd baselines/smnn
bash run_circle.sh
```

Each baseline uses the default dataset in `../../data/circle_nonuniform_ang120_240_n200.h5ad` relative to its own baseline directory.

## Generate Data

To generate the default dataset, run the generator from the `data` directory:

```bash
cd GFG-EquationDiscovery/data
python circle_ode_data_gen_nonuniform.py
```

The default arguments generate:

```text
circle_nonuniform_ang120_240_n200.h5ad
```

To explicitly reproduce the current default data configuration:

```bash
cd GFG-EquationDiscovery/data
python circle_ode_data_gen_nonuniform.py \
  --n_points 200 \
  --omega 1.0 \
  --angle_min 120 \
  --angle_max 240 \
  --seed 42 \
  --out_name circle_nonuniform_ang120_240_n200.h5ad
```

## References

This ODE case uses SINDy-style sparse equation discovery and compares GFG with several baseline methods. For citation information about GFG, please refer to the top-level GFG-public README.

[1] Brunton, S. L., Proctor, J. L., and Kutz, J. N. (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. Proceedings of the National Academy of Sciences, 113(15), 3932-3937. https://doi.org/10.1073/pnas.1517384113

[2] Anvari, M., Marasi, H., and Kheiri, H. (2025). Impilict Runge-Kutta based sparse identification of governing equations in biologically motivated systems. arXiv:2502.20319. https://arxiv.org/abs/2502.20319

[3] Pervez, A., Locatello, F., and Gavves, E. (2024). Mechanistic Neural Networks for Scientific Machine Learning. arXiv:2402.13077. https://arxiv.org/abs/2402.13077

[4] Chen, J., Yao, D., Pervez, A., Alistarh, D., and Locatello, F. (2025). Scalable Mechanistic Neural Networks for Differential Equations and Machine Learning. arXiv:2410.06074. https://arxiv.org/abs/2410.06074
