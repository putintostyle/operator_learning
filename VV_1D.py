import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ── model ─────────────────────────────────────────────────────────────────────

class SirenLayer(nn.Module):
    def __init__(self, in_f, out_f, omega_0=30.0, is_first=False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear  = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1 / in_f, 1 / in_f)
            else:
                bound = np.sqrt(6 / in_f) / omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


def build_model(num_in, num_hidden, num_out, num_layers, activation, omega_0=1.0):
    if activation == 'silu':
        layers = [nn.Linear(num_in, num_hidden), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(num_hidden, num_hidden), nn.SiLU()]
        layers.append(nn.Linear(num_hidden, num_out))
    elif activation == 'siren':
        layers = [SirenLayer(num_in, num_hidden, omega_0, is_first=True)]
        for _ in range(num_layers - 1):
            layers.append(SirenLayer(num_hidden, num_hidden, omega_0))
        layers.append(nn.Linear(num_hidden, num_out))
        with torch.no_grad():
            bound = np.sqrt(6 / num_hidden) / omega_0
            layers[-1].weight.uniform_(-bound, bound)
    else:
        raise ValueError(f'unknown activation {activation!r}')
    return nn.Sequential(*layers)


# ── physics ───────────────────────────────────────────────────────────────────

def semi_norm(p, q, c_vec, dx):
    p = p.reshape(-1, 1)
    q = q.reshape(-1, 1)
    c_vec = c_vec.reshape(-1, 1)
    p_x = (torch.roll(p, -1, 0) - torch.roll(p, 1, 0)) / (2 * dx)
    return torch.sqrt(torch.sum((q ** 2 + c_vec ** 2 * p_x ** 2) * dx))


def H_pq(p, q, c_vec, dx):
    dp = q
    dq = c_vec ** 2 * (torch.roll(p, -1, 0) - 2 * p + torch.roll(p, 1, 0)) / dx ** 2
    return dp, dq


# ── training ──────────────────────────────────────────────────────────────────

def train_one_step(model, optimizer, p, q, c_vec, Nx, dx, dt, steps_per_epoch):
    optimizer.zero_grad()
    loss_acc = 0.0
    for _ in range(steps_per_epoch):
        feat = torch.vstack([p.reshape(-1), q.reshape(-1), c_vec.reshape(-1)]).reshape(1, -1)
        out  = model(feat)
        p_nn = out[:, :Nx].reshape(-1, 1)
        q_nn = out[:, Nx:].reshape(-1, 1)

        # VV forward (mid-point)
        dp, _    = H_pq(p.reshape(-1, 1), q.reshape(-1, 1), c_vec, dx)
        p_vv_mid = p.reshape(-1, 1) + 0.5 * dt * dp

        _, dq    = H_pq(p_vv_mid, q, c_vec, dx)
        # (q_vv_mid unused directly but defines the symmetry target)

        # VV backward (reconstruct mid from next)
        dp, _    = H_pq(p_nn, q_nn, c_vec, dx)
        p_vv_end = p_nn - 0.5 * dt * dp
        q_vv_end = q_nn

        loss = (torch.mean((p_vv_end - p_vv_mid) ** 2) +
                torch.mean((q_vv_end - q.reshape(-1, 1)) ** 2))
        loss_acc += loss

        p = p_nn.detach()
        q = q_nn.detach()

    (loss_acc / steps_per_epoch).backward()
    optimizer.step()
    return loss_acc.item() / steps_per_epoch, semi_norm(p, q, c_vec, dx)


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='1-D wave equation learned Verlet–Velocity integrator')

    # domain
    p.add_argument('--dx',    type=float, default=1e-2,  help='spatial step (default: 0.01)')
    p.add_argument('--c',     type=float, default=0.3,   help='wave speed (default: 0.3)')
    p.add_argument('--L',     type=float, default=1.0,   help='domain length (default: 1.0)')
    p.add_argument('--T',     type=float, default=2.4,   help='total time (default: 2.4)')
    p.add_argument('--cfl',   type=float, default=0.9,   help='CFL number (default: 0.9)')

    # initial condition
    p.add_argument('--tau',   type=float, default=0.5,   help='pulse centre (default: 0.5)')
    p.add_argument('--sigma', type=float, default=0.05,  help='pulse width   (default: 0.05)')

    # model
    p.add_argument('--hidden',      type=int,   default=500,    help='hidden width (default: 500)')
    p.add_argument('--layers',      type=int,   default=2,      help='hidden layers (default: 2)')
    p.add_argument('--activation',  type=str,   default='silu', choices=['silu', 'siren'],
                   help='activation function (default: silu)')
    p.add_argument('--omega0',      type=float, default=1.0,    help='SIREN omega_0 (default: 1.0)')

    # training
    p.add_argument('--epochs',          type=int,   default=10000, help='training epochs (default: 10000)')
    p.add_argument('--steps-per-epoch', type=int,   default=200,   help='VV steps per epoch (default: 200)')
    p.add_argument('--lr',              type=float, default=1e-3,  help='Adam learning rate (default: 1e-3)')
    p.add_argument('--weight-decay',    type=float, default=1e-5,  help='Adam weight decay (default: 1e-5)')
    p.add_argument('--lr-step',         type=int,   default=1000,  help='LR scheduler step size (default: 1000)')
    p.add_argument('--lr-gamma',        type=float, default=0.5,   help='LR scheduler gamma (default: 0.5)')
    p.add_argument('--log-every',       type=int,   default=100,   help='print every N epochs (default: 100)')

    # misc
    p.add_argument('--device', type=str, default='cuda',
                   help='device: auto | cpu | mps | cuda (default: cuda)')
    p.add_argument('--plot',   action='store_true', help='plot p0 vs p_final after reference VV run')

    return p.parse_args()


def main():
    args = parse_args()

    # device
    if args.device == 'auto':
        if torch.backends.mps.is_available():
            device = torch.device('mps')
        elif torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    print(f'device: {device}')

    # grid
    dx = args.dx
    c  = args.c
    dt = args.cfl * dx / c
    print(f'dx={dx}  dt={dt:.6f}')

    xx = torch.linspace(0, args.L, int(args.L / dx))
    tt = torch.linspace(0, args.T, int(args.T / dt))
    Nx = xx.size(0)

    # initial condition
    p0    = torch.exp(-((xx - args.tau) ** 2) / (2 * args.sigma ** 2))
    q0    = torch.zeros_like(p0)
    c_vec = c * torch.ones_like(p0)

    # reference VV trajectory
    p_ref, q_ref = p0.clone().reshape(-1, 1), q0.clone().reshape(-1, 1)
    c_ref = c_vec.reshape(-1, 1)
    for _ in range(1, len(tt)):
        dp, _   = H_pq(p_ref, q_ref, c_ref, dx)
        p_h     = p_ref + dp * dt / 2
        _, dq   = H_pq(p_h,   q_ref, c_ref, dx)
        q_n     = q_ref + dq * dt
        dp, _   = H_pq(p_h,   q_n,   c_ref, dx)
        p_ref   = p_h + dp * dt / 2
        q_ref   = q_n
    print(f'reference energy: {semi_norm(p_ref, q_ref, c_ref, dx).item():.4f}  '
          f'(initial: {semi_norm(p0.reshape(-1,1), q0.reshape(-1,1), c_ref, dx).item():.4f})')

    if args.plot:
        plt.figure(figsize=(10, 4))
        plt.plot(xx, p0.numpy(), label='p0')
        plt.plot(xx, p_ref.cpu().reshape(-1).numpy(), label='p_ref')
        plt.title('Reference VV trajectory'); plt.legend(); plt.tight_layout(); plt.show()

    # move to device
    p0    = p0.to(device)
    q0    = q0.to(device)
    c_vec = c_vec.to(device)

    # model
    model     = build_model(3 * Nx, args.hidden, 2 * Nx, args.layers,
                             args.activation, args.omega0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                 step_size=args.lr_step, gamma=args.lr_gamma)

    # training loop
    for epoch in range(args.epochs):
        loss, energy = train_one_step(
            model, optimizer,
            p0.reshape(-1, 1), q0.reshape(-1, 1), c_vec.reshape(-1, 1),
            Nx, dx, dt, args.steps_per_epoch,
        )
        scheduler.step()
        if epoch % args.log_every == 0:
            print(f'epoch {epoch:5d}   loss {loss:.4e}   energy {energy.item():.4e}')


if __name__ == '__main__':
    main()