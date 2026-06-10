import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch



# Konfiguracja stylu wykresów

COLORS = {
    'ground_truth': '#2d2d2d',
    'LSTM': '#e63946',
    'GRU':  '#457b9d',
    'train': '#2a9d8f',
    'val':   '#e9c46a',
}

plt.rcParams.update({
    'figure.facecolor': '#fafafa',
    'axes.facecolor':   '#f0f0f0',
    'axes.grid':        True,
    'grid.alpha':       0.4,
    'font.family':      'monospace',
})



#Krzywe uczenia
def plot_learning_curves(histories, system_name, save_path=None):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Krzywe uczenia – {system_name.replace("_", " ").title()}',
                 fontsize=14, fontweight='bold')

    for i, (model_name, history) in enumerate(histories.items()):
        ax = axes[i]
        epochs = range(1, len(history['train_loss']) + 1)
        ax.plot(epochs, history['train_loss'],
                color=COLORS['train'], label='Train MSE', linewidth=1.5)
        ax.plot(epochs, history['val_loss'],
                color=COLORS['val'], label='Val MSE', linewidth=1.5)
        ax.set(title=f'{model_name}', xlabel='Epoka', ylabel='MSE Loss')
        ax.legend()
        ax.set_yscale('log')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Zapisano: {save_path}")
    return fig



#Predykcja wielokrokowa vs ground truth, czyli no tutaj bieremy okno startowe a nastepnie predykcja krokow


def evaluate_multistep(models, dataset, trajectories_val, t_val,
                        seq_len=50, n_predict=300, device=None):
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Wybierz trajektorię startową (ostatnią z walidacji)
    traj = trajectories_val[-1]
    traj_norm = (traj - dataset.mean) / dataset.std

    # Okno startowe
    x_init = torch.tensor(
        traj_norm[:seq_len], dtype=torch.float32
    ).unsqueeze(0)   # (1, seq_len, 2)

    ground_truth = traj[seq_len: seq_len + n_predict]   # w oryginalnej skali

    results = {}
    for model_name, model in models.items():
        model.eval()
        pred_norm = model.predict_sequence(x_init, n_predict, device)
        # Odwróć normalizację
        mean = torch.tensor(dataset.mean, dtype=torch.float32)
        std  = torch.tensor(dataset.std,  dtype=torch.float32)
        pred = (pred_norm.cpu() * std + mean).numpy()
        results[model_name] = pred

    return results, ground_truth

#wykresy dla ukladow 2d: x(t), x'(t), portret fazowy, dla lorenza: x(t), y(t), portret fazowy
def plot_predictions(results, ground_truth, t, system_name,
                     seq_len=50, save_path=None):

    t_pred = t[seq_len: seq_len + len(ground_truth)]
    n = len(t_pred)
    n_features = ground_truth.shape[1]

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        f'Predykcja wielokrokowa – {system_name.replace("_", " ").title()}',
        fontsize=14, fontweight='bold'
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    ax_top = fig.add_subplot(gs[0, :2])
    ax_bottom = fig.add_subplot(gs[1, :2])
    ax_phase = fig.add_subplot(gs[:, 2])


    # UKŁADY 2D: Van derPol,Duffing
    if n_features == 2:
        # x(t)
        ax_top.plot(
            t_pred[:n], ground_truth[:, 0],
            color=COLORS['ground_truth'], lw=2,
            label='ODE solver (ground truth)', zorder=3
        )
        for model_name, pred in results.items():
            ax_top.plot(
                t_pred[:n], pred[:n, 0],
                color=COLORS[model_name], lw=1.5,
                linestyle='--', label=model_name, alpha=0.85
            )
        ax_top.set(xlabel='t', ylabel='x(t)', title='Pozycja x(t)')
        ax_top.legend(loc='upper right')

        # x'(t)
        ax_bottom.plot(
            t_pred[:n], ground_truth[:, 1],
            color=COLORS['ground_truth'], lw=2,
            label='ODE solver', zorder=3
        )
        for model_name, pred in results.items():
            ax_bottom.plot(
                t_pred[:n], pred[:n, 1],
                color=COLORS[model_name], lw=1.5,
                linestyle='--', label=model_name, alpha=0.85
            )
        ax_bottom.set(xlabel='t', ylabel="x'(t)", title="Prędkość x'(t)")
        ax_bottom.legend(loc='upper right')

        # portret fazowy x-x'
        ax_phase.plot(
            ground_truth[:, 0], ground_truth[:, 1],
            color=COLORS['ground_truth'], lw=2,
            label='ODE solver', zorder=3
        )
        for model_name, pred in results.items():
            ax_phase.plot(
                pred[:n, 0], pred[:n, 1],
                color=COLORS[model_name], lw=1.5,
                linestyle='--', label=model_name, alpha=0.85
            )
        ax_phase.set(xlabel='x', ylabel="x'", title='Portret fazowy')


    # UKŁAD 3D:Lorenz
    elif n_features == 3:
        # x(t)
        ax_top.plot(
            t_pred[:n], ground_truth[:, 0],
            color=COLORS['ground_truth'], lw=2,
            label='ODE solver (ground truth)', zorder=3
        )
        for model_name, pred in results.items():
            ax_top.plot(
                t_pred[:n], pred[:n, 0],
                color=COLORS[model_name], lw=1.5,
                linestyle='--', label=model_name, alpha=0.85
            )
        ax_top.set(xlabel='t', ylabel='x(t)', title='Składowa x(t)')
        ax_top.legend(loc='upper right')

        # y(t)
        ax_bottom.plot(
            t_pred[:n], ground_truth[:, 1],
            color=COLORS['ground_truth'], lw=2,
            label='ODE solver', zorder=3
        )
        for model_name, pred in results.items():
            ax_bottom.plot(
                t_pred[:n], pred[:n, 1],
                color=COLORS[model_name], lw=1.5,
                linestyle='--', label=model_name, alpha=0.85
            )
        ax_bottom.set(xlabel='t', ylabel='y(t)', title='Składowa y(t)')
        ax_bottom.legend(loc='upper right')

        # portret fazowy x-y
        ax_phase.plot(
            ground_truth[:, 0], ground_truth[:, 1],
            color=COLORS['ground_truth'], lw=2,
            label='ODE solver', zorder=3
        )
        for model_name, pred in results.items():
            ax_phase.plot(
                pred[:n, 0], pred[:n, 1],
                color=COLORS[model_name], lw=1.5,
                linestyle='--', label=model_name, alpha=0.85
            )
        ax_phase.set(xlabel='x', ylabel='y', title='Portret fazowy (x, y)')

    else:
        raise ValueError(f"Nieobsługiwana liczba cech: {n_features}")

    ax_phase.legend()
    ax_phase.set_aspect('auto')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Zapisano: {save_path}")
    return fig


#Błąd jako funkcja horyzontu,jak szybko błąd narasta w czasie, RMSE

def plot_error_horizon(results, ground_truth, system_name, save_path=None):

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(
        f'Błąd predykcji vs horyzont – {system_name.replace("_", " ").title()}',
        fontsize=13, fontweight='bold'
    )
    n = len(ground_truth)
    steps = np.arange(1, n + 1)

    for model_name, pred in results.items():
        rmse_per_step = np.sqrt(
            np.mean((pred[:n] - ground_truth[:n])**2, axis=1)
        )
        ax.plot(steps, rmse_per_step,
                color=COLORS[model_name], lw=2, label=model_name)

    ax.set(xlabel='Krok predykcji', ylabel='RMSE', title='Narastanie błędu w czasie')
    ax.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Zapisano: {save_path}")
    return fig



#Tabela porównawcza
def print_comparison_table(all_results):

    print(f"\n{'═'*70}")
    print(f"  TABELA PORÓWNAWCZA – LSTM vs GRU")
    print(f"{'═'*70}")
    print(f"  {'System':<20} {'Model':<8} {'Val MSE':>10} "
          f"{'Val RMSE':>10} {'Val MAE':>10} {'Epoki':>7}")
    print(f"{'─'*70}")

    for system_name, model_results in all_results.items():
        for model_name, data in model_results.items():
            metrics = data['metrics']
            n_epochs = len(data['history']['train_loss'])
            print(f"  {system_name:<20} {model_name:<8} "
                  f"{metrics['mse']:>10.6f} "
                  f"{metrics['rmse']:>10.6f} "
                  f"{metrics['mae']:>10.6f} "
                  f"{n_epochs:>7}")
    print(f"{'═'*70}")
