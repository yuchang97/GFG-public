import numpy as np

######################## Parameters ########################
Params_Linear_2D= {
    'final-time': 20.0,
    'number-of-data': 801,
    'init-cond': np.array([2.0, 0.0]),
    'method': 'RK45', #available methods: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'
    'dim': 2,
    'n-epochs': 1000,
    'n-first-epochs': 15000,
    'n-iters': 3,
    'batch-size': 1,
    'poly-degree': 3,
    'thresh': 5e-2,
    'lr-coefs': 1e-2,
    'lr-net': 1e-3,
    'rlr': 0.5,
    'alpha': 0.5
}

Params_Linear_2D_noise= {
    'final-time': 20.0,
    'number-of-data': 551,
    'init-cond': np.array([2.0, 0.0]),
    'method': 'RK45', #available methods: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'
    'dim': 2,
    'n-epochs': 2000,
    'n-first-epochs': 20000,
    'n-iters': 3,
    'batch-size': 1,
    'poly-degree': 3,
    'thresh': 0.06,
    'lr-coefs': 5e-3,
    'lr-net': 1e-4,
    'rlr': 0.8,
    'alpha': 0.5
}

Params_cubic_2D= {
    'final-time': 20.0,
    'number-of-data': 801,
    'init-cond': np.array([2.0, 0.0]),
    'method': 'RK45', #available methods: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'
    'dim': 2,
    'n-epochs': 1000,
    'n-first-epochs': 15000,
    'n-iters': 3,
    'batch-size': 1,
    'poly-degree': 3,
    'thresh': 5e-2,
    'lr-coefs': 1e-2,
    'lr-net': 1e-3,
    'rlr': 0.5,
    'alpha': 0.5
}

Params_FHN= {
    'final-time': 200.0,
    'number-of-data': 2001,
    'init-cond': np.array([0.0, 0.0]),
    'method': 'RK45', #available methods: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'
    'dim': 2,
    'n-epochs': 5000,
    'n-first-epochs': 20000,
    'n-iters': 8,
    'batch-size': 8,
    'poly-degree': 3,
    'thresh': 0.01,
    'lr-coefs': 1e-3,
    'lr-net': 1e-4,
    'rlr': 0.5,
    'alpha': 0.5
}

Params_Lorenz= {
    'final-time': 10.0,
    'number-of-data': 101,
    'init-cond': np.array([-8.0, 7.0, 27.0]),
    'method': 'RK45', #available methods: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'
    'dim': 3,
    'n-epochs': 2000,
    'n-first-epochs': 20000,
    'n-iters': 3,
    'batch-size': 8,
    'poly-degree': 3,
    'thresh': 0.5,
    'lr-coefs': 0.5,
    'lr-net': 1e-4,
    'rlr': 0.3,
    'alpha': 0.5
}

Params_Lorenz_noisy= {
    'final-time': 10.0,
    'number-of-data': 101,
    'init-cond': np.array([-8.0, 7.0, 27.0]),
    'method': 'RK45', #available methods: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'
    'dim': 3,
    'n-epochs': 2000,
    'n-first-epochs': 20000,
    'n-iters': 3,
    'batch-size': 8,
    'poly-degree': 3,
    'thresh': 0.5,
    'lr-coefs': 0.1,
    'lr-net': 1e-4,
    'rlr': 0.3,
    'alpha': 0.5
}

Params_lv= {
    'final-time': 10.0,
    'number-of-data': 101,
    'init-cond': np.array([0.4425, 4.6281]),
    'method': 'RK45', #available methods: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'
    'dim': 2,
    'n-epochs': 6000,
    'n-first-epochs': 25000,
    'n-iters': 3,
    'batch-size': 8,
    'poly-degree': 2,
    'thresh': 0.1,
    'lr-coefs': 0.001,
    'lr-net': 1e-4,
    'rlr': 0.4,
    'alpha': 0.5
}

Params_logistic= {
    'final-time': 50.0,
    'number-of-data': 101,
    'init-cond': np.array([0.1]),
    'method': 'RK45', #available methods: 'RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'
    'dim': 1,
    'n-epochs': 5000,
    'n-first-epochs': 20000,
    'n-iters': 3,
    'batch-size': 8,
    'poly-degree': 3,
    'thresh': 0.025,
    'lr-coefs': 1.0e-3,
    'lr-net': 1e-4,
    'rlr': 0.3,
    'alpha': 0.5
}