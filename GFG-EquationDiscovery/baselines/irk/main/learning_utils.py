import torch
import torch.nn as nn
import sys
import numpy as np

def load_irk(s=1):
    irk = np.float32(np.loadtxt('./main/ButcherTableaus/Butcher_IRK' + str(s) + '.txt', ndmin=2))
    c = torch.from_numpy(irk[s ** 2 + s:].T)
    irk = irk[:s ** 2 + s].reshape((s + 1, s))
    A = torch.from_numpy(irk[:-1, :])
    b = torch.from_numpy(irk[-1:, :])

    return A, b, c

class Sine(nn.Module):
    def __init__(self, w0 = 1.):
        super().__init__()
        self.w0 = w0
    def forward(self, x):
        return torch.sin(self.w0 * x)

class IRKSINDy(nn.Module):
    def __init__(self, n_columns, dim, phi):
        super(IRKSINDy, self).__init__()
        self.xi = nn.Linear(n_columns, dim, bias=False)
        self.phi = phi
        self.xi.weight = torch.nn.Parameter(0 * self.xi.weight.clone().detach())

    def stats(self, x):
        return self.xi(x)
    
    def print(self):
        xi = self.xi.weight.detach().clone().t().numpy()
        features_name = self.phi.get_feature_names()
        pr = chr(8242)
        for j in range(xi.shape[1]):
            str_eqn = f"[x{j}]"+ pr+ " = "
            for i in range(xi.shape[0]):
                if np.abs(xi[i, j]) > 1e-10:
                    str_eqn = str_eqn.__add__(f'{xi[i, j]:.3f} {features_name[i]} + ')
                    # str_eqn = str_eqn.__add__('{0:.3f}'.format(self.xi.weight[i, j]) + ' ' + features_name[i] + ' + ')
            print(str_eqn[:-2])

    def forward(self, x):
        return self.stats(x)

class DEEPIRKSINDy(nn.Module):
    def __init__(self, n_columns, dim, arch, act, phi):
        super(DEEPIRKSINDy, self).__init__()

        self.xi = nn.Linear(n_columns, dim, bias=False)
        self.phi = phi
        self.xi.weight = torch.nn.Parameter(0 * self.xi.weight.clone().detach())

        self.net = nn.Sequential()
        if act == 'sine':
            self.activation = Sine()
        else:
            self.activation = nn.Tanh()
        self.net.add_module('input', nn.Linear(arch[0], arch[1]))
        self.net.add_module('act1', self.activation)
        for i in range(1, len(arch)-2):
            self.net.add_module('fc'+str(i), nn.Linear(arch[i], arch[i+1]))
            self.net.add_module('act'+str(i+1), self.activation)
        self.net.add_module('output', nn.Linear(arch[-2], arch[-1]))

    def stats(self, x):
        return self.xi(x)
    
    def print(self):
        xi = self.xi.weight.detach().clone().t().numpy()
        features_name = self.phi.get_feature_names()
        pr = chr(8242)
        for j in range(xi.shape[1]):
            str_eqn = f"[x{j}]"+ pr+ " = "
            for i in range(xi.shape[0]):
                if np.abs(xi[i, j]) > 1e-10:
                    str_eqn = str_eqn.__add__(f'{xi[i, j]:.3f} {features_name[i]} + ')
                    # str_eqn = str_eqn.__add__('{0:.3f}'.format(self.xi.weight[i, j]) + ' ' + features_name[i] + ' + ')
            print(str_eqn[:-2])

    def forward(self, x):
        return self.net(x)

#################### IRK stepping function for deep IRK-SINDy ####################

def irk_step(phi, xi, X, dtk, params, butcher):
    phixi = lambda x: xi(phi.transform_torch(x))
    s, A, b, c = butcher['s'], butcher['A'], butcher['b'], butcher['c']
    d = params['dim']  # the dimension of the ode system
    m = params['number-of-data']
    Id = torch.eye(d)
    bAId = torch.kron(b.T - A, Id)
    AId = torch.kron(A, Id)

    F = phixi(X.reshape(s * (m - 1), d)).reshape(m - 1, d * s)
    x_f_rec = X + torch.matmul(dtk*F, bAId.T)
    x_b_rec = X - torch.matmul(dtk*F, AId.T)
    return x_f_rec, x_b_rec

#################### Training function for deep IRK-SINDy ####################

def train_deepirk(model, dataloader, params, butcher):
    lr_coefs = params['lr-coefs']
    lr_net = params['lr-net']
    alpha = params['alpha']
    thresh = params['thresh']
    loss_fn = torch.nn.MSELoss()
    loss_hist = np.zeros((params['n-iters']-1, params['n-epochs']))

    epochs = params['n-first-epochs']

    for i in range(params['n-iters']):
        model_params = [
            {'params': model.xi.parameters(), 'lr': lr_coefs},
            {'params': model.net.parameters(), 'lr': lr_net}
        ]
        optim = torch.optim.Adam(params=model_params, weight_decay=0)
        if i == 1:
            epochs = params['n-epochs']
        for epoch in range(epochs):
            model.train()

            for data in dataloader:
                optim.zero_grad()

                loss = 0
                for idx in range(data[0].shape[0]):
                    data_x = data[0][idx]
                    data_t = data[1][idx]

                    dt = data_t[1:, :] - data_t[0:-1, :]

                    x_f = data_x[1:, :]
                    x_b = data_x[:-1, :]

                    mid_x = model(torch.hstack((data_t[:-1,:], data_x[:-1,:])))

                    x_f_rec, x_b_rec = irk_step(model.phi, model.stats, mid_x, dt, params, butcher)

                    loss_forward = loss_fn(x_f_rec, x_f.repeat(1,butcher['s']))
                    loss_backward = loss_fn(x_b_rec, x_b.repeat(1,butcher['s']))

                    loss += alpha * loss_forward + (1-alpha) * loss_backward

                loss /= data[0].shape[0]
                if i >= 1:
                    loss_hist[i-1, epoch] += loss.item()
                loss.backward()
                optim.step()

            sys.stdout.write(f"\r [Iter: {i + 1}/{params['n-iters']}] "
                             f"[Epoch: {epoch + 1}/{epochs}] "
                             f"[Train loss: {loss.item():.3e}] "
                             f"[nn learning rate: {lr_net:.3e}]"
                             f"[Coefs learning rate: {lr_coefs:.3e}]")

        ws = model.xi.weight.detach().clone()
        idx_ws = (ws.abs() > thresh).type(torch.float32)
        model.xi.weight = nn.Parameter(ws * idx_ws)

        print(f"\nXi in iteration: {i + 1} after thresholding:")
        print(model.xi.weight.detach().numpy().round(3))
        print('\n' + '=' * 116)

        model.xi.weight.register_hook(lambda grad: grad.mul_(idx_ws))

        lr_coefs *= params['rlr']
        lr_net *= params['rlr']

    return model.xi.weight.detach().clone().t().numpy(), loss_hist

#################### IRK stepping function for IRK-SINDy-fixed-point ####################

def irk_step_fp(phi, xi, xtk, xtk1, dtk, params, butcher):
    phixi = lambda x: xi(phi.transform_torch(x))
    s, A, b, c = butcher['s'], butcher['A'], butcher['b'], butcher['c']
    d = params['dim']  # the dimension of the ode system
    m = params['number-of-data']
    e = torch.ones((s, 1))
    Id = torch.eye(d)
    eId = torch.kron(e, Id)
    AId = torch.kron(A, Id)
    bId = torch.kron(b.T, Id)

    X = torch.matmul(eId, xtk.T).T # Initial guess for stage values in fixed-point iterations
    for i in range(4):
        F = phixi(X.reshape(s * (m - 1), d)).reshape(m - 1, d * s)
        X = torch.matmul(eId, xtk.T).T + torch.matmul(AId, (dtk*F).T).T

    F = phixi(X.reshape(s * (m - 1), d)).reshape(m - 1, d * s)
    xf = xtk + torch.matmul(bId, (dtk*F).T).T
    xb = xtk1 - torch.matmul(bId, (dtk*F).T).T
    return xf, xb

#################### IRK stepping function for IRK-SINDy-Newton ####################

def irk_step_n(phi, xi, xtk, xtk1, dtk, params, butcher):
    phixi = lambda x: xi(phi.transform_torch(x))
    s, A, b, c = butcher['s'], butcher['A'], butcher['b'], butcher['c']
    d = params['dim']  # the dimension of the ode system
    m = params['number-of-data']
    e = torch.ones((s, 1))
    Id = torch.eye(d)
    eId = torch.kron(e, Id)
    AId = torch.kron(A, Id)
    bId = torch.kron(b.T, Id)
    Isd = torch.kron(torch.eye(s), torch.eye(d))
    X = torch.matmul(eId, xtk.T).T # Initial guess for stage values in Newton iterations

    for i in range(3):
        F = xi(phi.transform_torch(X.reshape(s * (m - 1), d))).reshape(m - 1, d * s)
        G = X.T - torch.matmul(eId, xtk.T) - torch.matmul(AId, (dtk*F).T)

        for k in range(0, m-1):
            JF = torch.autograd.functional.jacobian(phixi, X[k, 0:d].unsqueeze(dim=0)).squeeze()
            for j in range(1, s):
                JF = torch.block_diag(JF, torch.autograd.functional.jacobian(phixi, X[k, j * d:(j + 1) * d].unsqueeze(
                    dim=0)).squeeze())
            JG = Isd - dtk[k] * torch.matmul(AId, JF)

            D = torch.linalg.solve(JG, -G[:, k])

            X[k,:] += D.T

    F = xi(phi.transform_torch(X.reshape(s * (m - 1), d))).reshape(m - 1, d * s)
    xf = xtk + torch.matmul(bId, (dtk*F).T).T
    xb = xtk1 - torch.matmul(bId, (dtk*F).T).T
    return xf, xb

#################### Training function for IRK-SINDy, both fixed-point and Newton ####################

def train_irk_solve(model, dataloader, params, butcher, method='newton'):
    lr_coefs = params['lr-coefs']
    alpha = params['alpha']
    thresh = params['thresh']
    loss_fn = torch.nn.MSELoss()
    loss_hist = np.zeros((params['n-iters'], params['n-epochs']))

    for i in range(params['n-iters']):
        optim = torch.optim.Adam(params=model.parameters(), lr=lr_coefs, weight_decay=0)
        for epoch in range(params['n-epochs']):
            model.train()
            for data in dataloader:
                optim.zero_grad()

                loss = 0
                for idx in range(data[0].shape[0]):
                    data_x = data[0][idx]
                    data_t = data[1][idx]

                    dt = data_t[1:, :] - data_t[0:-1, :]

                    x_f = data_x[1:, :]
                    x_b = data_x[:-1, :]
                    if method == 'fixed-point':
                        x_forward, x_backward = irk_step_fp(model.phi, model.stats, x_b, x_f, dt, params, butcher)

                    if method == 'newton':
                        x_forward, x_backward = irk_step_n(model.phi, model.stats, x_b, x_f, dt, params, butcher)

                    loss_forward = loss_fn(x_forward, x_f)
                    loss_backward = loss_fn(x_backward, x_b)

                    loss += alpha * loss_forward + (1-alpha) * loss_backward

                loss /= data[0].shape[0]
                loss_hist[i, epoch] += loss.item()
                loss.backward()
                optim.step()

            sys.stdout.write(f"\r [Iter: {i + 1}/{params['n-iters']}] "
                             f"[Epoch: {epoch + 1}/{params['n-epochs']}] "
                             f"[Train loss: {loss_hist[i, epoch]:.3e}] "
                             f"[Coefs learning rate: {lr_coefs:.3e}]")

        ws = model.xi.weight.detach().clone()
        idx_ws = (ws.abs() > thresh).type(torch.float32)
        model.xi.weight = nn.Parameter(ws * idx_ws)

        print(f"\nXi in iteration: {i + 1} after thresholding:")
        print(model.xi.weight.detach().numpy().round(3))
        print('\n' + '=' * 87)

        model.xi.weight.register_hook(lambda grad: grad.mul_(idx_ws))

        lr_coefs *= params['rlr']

    return model.xi.weight.detach().clone().t().numpy(), loss_hist

#################### RK4 stepping function for RK4-SINDy ####################
def rk4_step(phi, xi, x_b, x_f, dtk, t=None):
    phixi = lambda x: xi(phi.transform_torch(x))
    k1 = phixi(x_b) #     i.e.       phi(x_tk)*xi
    k2 = phixi(x_b + k1 * dtk/2)
    k3 = phixi(x_b + k2*dtk/2)
    k4 = phixi(x_b + k3*dtk)
    xf = x_b + (k1 + 2*k2 + 2*k3 + k4) * dtk/6

    k1 = phixi(x_f)
    k2 = phixi(x_f - k1 * dtk / 2)
    k3 = phixi(x_f - k2 * dtk / 2)
    k4 = phixi(x_f - k3 * dtk)
    xb = x_f - (k1 + 2*k2 + 2*k3 + k4) * dtk/6

    return xf, xb

#################### Training function for RK4-SINDy ####################

def train_rk4(model, dataloader, params):
    lr_coefs = params['lr-coefs']
    alpha = params['alpha']
    thresh = params['thresh']
    loss_fn = torch.nn.MSELoss()
    loss_hist = np.zeros((params['n-iters'], params['n-epochs']))

    for i in range(params['n-iters']):
        optim = torch.optim.Adam(params=model.parameters(), lr=lr_coefs, weight_decay=0)
        for epoch in range(params['n-epochs']):
            model.train()
            for data in dataloader:
                optim.zero_grad()

                loss = 0
                for idx in range(data[0].shape[0]):
                    data_x = data[0][idx]
                    data_t = data[1][idx]

                    dt = data_t[1:, :] - data_t[0:-1, :]

                    x_f = data_x[1:, :]
                    x_b = data_x[:-1, :]

                    x_forward, x_backward = rk4_step(model.phi, model.stats, x_b, x_f, dt)

                    loss_forward = loss_fn(x_forward, x_f)
                    loss_backward = loss_fn(x_backward, x_b)

                    loss += alpha * loss_forward + (1 - alpha) * loss_backward

                loss /= data[0].shape[0]
                loss_hist[i, epoch] += loss.item()
                loss.backward()
                optim.step()

            sys.stdout.write(f"\r [Iter: {i + 1}/{params['n-iters']}] "
                             f"[Epoch: {epoch + 1}/{params['n-epochs']}] "
                             f"[Train loss: {loss_hist[i, epoch]:.3e}] "
                             f"[Coefs learning rate: {lr_coefs:.3e}]")

        ws = model.xi.weight.detach().clone()
        idx_ws = (ws.abs() > thresh).type(torch.float32)
        model.xi.weight = nn.Parameter(ws * idx_ws)

        print(f"\nXi in iteration: {i + 1} after thresholding:")
        print(model.xi.weight.detach().numpy().round(3))
        print('\n' + '=' * 87)

        model.xi.weight.register_hook(lambda grad: grad.mul_(idx_ws))

        lr_coefs *= params['rlr']

    return model.xi.weight.detach().clone().t().numpy(), loss_hist