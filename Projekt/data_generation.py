import numpy as np
from scipy.integrate import solve_ivp
import torch
from torch.utils.data import Dataset, DataLoader



def van_der_pol(t, y, mu=1.0):

    x, xdot = y
    return [xdot, mu * (1.0 - x**2) * xdot - x]


def duffing(t, y, delta=0.2, alpha=-1.0, beta=1.0, gamma=0.3, omega=1.2):

    x, xdot = y
    return [xdot, gamma * np.cos(omega * t) - delta * xdot - alpha * x - beta * x**3]

def lorenz(t, y, sigma=10.0, rho=28.0, beta=8.0/3.0):

    x, y_var, z = y
    dx = sigma * (y_var - x)
    dy = x * (rho - z) - y_var
    dz = x * y_var - beta * z
    return [dx, dy, dz]



def generate_trajectory(system_fn, y0, t_span, dt=0.01, **kwargs):

    t_eval = np.arange(t_span[0], t_span[1], dt)
    sol = solve_ivp(
        fun=lambda t, y: system_fn(t, y, **kwargs),
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        method='RK45',
        rtol=1e-8,
        atol=1e-10
    )
    return sol.t, sol.y.T 

#Generuje zestaw trajektorii z losowymi warunkami początkowymi.
def generate_dataset(system_name='van_der_pol', n_trajectories=20,
                     t_span=(0, 50), dt=0.01,
                     noise_std=0.0):

    rng = np.random.default_rng()
    trajectories = []

    for _ in range(n_trajectories):
        if system_name == 'van_der_pol':
            y0 = rng.uniform(-3, 3, size=2).tolist()
            t, y = generate_trajectory(van_der_pol, y0, t_span, dt, mu=1.5)

        elif system_name == 'duffing':
            y0 = rng.uniform(-1, 1, size=2).tolist()
            t, y = generate_trajectory(duffing, y0, t_span, dt,
                                       delta=0.2, alpha=-1.0, beta=1.0,
                                       gamma=0.3, omega=1.2)

        elif system_name == 'lorenz':
            y0 = rng.uniform(-10, 10, size=3).tolist()
            t, y = generate_trajectory(
                lorenz, y0, t_span, dt,
                sigma=10.0, rho=28.0, beta=8.0/3.0
            )

        else:
            raise ValueError(f"Nieznany system: {system_name}")

        if noise_std > 0:
            y = y + rng.normal(0, noise_std, size=y.shape)

        trajectories.append(y)

    return trajectories, t



class TimeSeriesDataset(Dataset):
    """
    Zamienia trajektorie na pary (X, y) metodą okna przesuwneg
    dla każdej trajektorii:
        X[i] = trajektoria[i : i+seq_len]  shape (seq_len, n_features)
        y[i] = trajektoria[i+seq_len : i+seq_len+pred_len]  shape (pred_len, n_features)
    """

    def __init__(self, trajectories, seq_len=50, pred_len=1, normalize=True, mean=None, std=None):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.samples_X = []
        self.samples_y = []

        # Normalizacja globalna
        # Dla zbioru treningowego mean/std są liczone z danych treningowych.
        # Dla walidacji można przekazać mean/std z treningu.
        if mean is not None and std is not None:
            self.mean = mean
            self.std = std
        elif normalize:
            all_data = np.concatenate(trajectories, axis=0)
            self.mean = all_data.mean(axis=0)
            self.std  = all_data.std(axis=0) + 1e-8
        else:
            self.mean = np.zeros(trajectories[0].shape[1])
            self.std  = np.ones(trajectories[0].shape[1])

        for traj in trajectories:
            traj_norm = (traj - self.mean) / self.std
            T = len(traj_norm)
            for i in range(T - seq_len - pred_len + 1):
                X = traj_norm[i : i + seq_len]
                y = traj_norm[i + seq_len : i + seq_len + pred_len]
                self.samples_X.append(X)
                self.samples_y.append(y)

        self.samples_X = np.array(self.samples_X, dtype=np.float32)
        self.samples_y = np.array(self.samples_y, dtype=np.float32)

    def __len__(self):
        return len(self.samples_X)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.samples_X[idx]),
            torch.from_numpy(self.samples_y[idx])
        )

    def denormalize(self, y_norm):        
        mean = torch.tensor(self.mean, dtype=torch.float32)
        std  = torch.tensor(self.std,  dtype=torch.float32)
        return y_norm * std + mean


def build_dataloaders(system_name, seq_len=50, pred_len=1,
                      batch_size=64, train_split=0.8):
    """
    Buduje DataLoadery treningowy i walidacyjny dla danego systemu.
    """
    print(f"\n[DATA] Generuję trajektorie dla systemu: {system_name.upper()}")
    trajectories, t = generate_dataset(
        system_name=system_name,
        n_trajectories=30,
        t_span=(0, 60),
        dt=0.01,
        noise_std=0.02   #mały szum
    )
    n_train = int(len(trajectories) * train_split)
    train_traj = trajectories[:n_train]
    val_traj   = trajectories[n_train:]

    train_ds = TimeSeriesDataset(
        train_traj,
        seq_len=seq_len,
        pred_len=pred_len
    )

    val_ds = TimeSeriesDataset(
        val_traj,
        seq_len=seq_len,
        pred_len=pred_len,
        mean=train_ds.mean,
        std=train_ds.std
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)

    print(f"  Próbki treningowe: {len(train_ds)}")
    print(f"  Próbki walidacyjne: {len(val_ds)}")
    return train_loader, val_loader, train_ds


