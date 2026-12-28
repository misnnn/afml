from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


def plot_last_trade(
    df: pl.DataFrame,
    df_eval: pl.DataFrame,
    prob_thr: float = 0.55,
    only_side: int | None = None,
    fee_rate: float = 0.0011,
    pad_bars: int = 15,
    trade_idx: int = -1,
) -> None:
    """Plot candlestick chart for a sequential trade with entry, Take-Profit, and Stop-Loss levels."""
    sub = df_eval.sort('bar_id')
    if only_side is not None:
        sub = sub.filter(pl.col('side') == only_side)
    sub = sub.filter(pl.col('prob') >= prob_thr)

    taken_rows = []
    free_at_bar = -1
    for row in sub.iter_rows(named=True):
        if row['bar_id'] > free_at_bar:
            taken_rows.append(row)
            free_at_bar = int(row['first_touch_id'])

    if not taken_rows:
        print('No trades match the specified probability threshold and direction.')
        return

    trade = taken_rows[trade_idx]
    entry_id = int(trade['entry_bar_id']) if 'entry_bar_id' in trade else int(trade['bar_id'])
    exit_id = min(int(trade['first_touch_id']), len(df) - 1)
    side = int(trade['side'])
    prob = float(trade['prob'])
    gross_ret = float(trade['gross_ret'])
    net_ret_pct = (gross_ret - fee_rate) * 100

    start_view = max(0, entry_id - pad_bars)
    end_view = min(len(df) - 1, exit_id + pad_bars)
    window = df.slice(start_view, end_view - start_view + 1)

    ts = window['timestamp'].to_list()
    opens = window['open'].to_numpy()
    highs = window['high'].to_numpy()
    lows = window['low'].to_numpy()
    closes = window['close'].to_numpy()
    bar_ids = window['bar_id'].to_numpy()

    entry_pos = int(np.where(bar_ids == entry_id)[0][0])
    exit_pos = int(np.where(bar_ids == exit_id)[0][0])

    entry_price = float(trade['entry_price']) if 'entry_price' in trade else float(closes[entry_pos])
    pt_level = entry_price + side * float(trade['pt_diff'])
    sl_level = entry_price - side * float(trade['sl_diff'])

    b = int(trade['bin'])
    exit_price = pt_level if b == 1 else (sl_level if b == -1 else float(closes[exit_pos]))

    BG, PANEL, GRID_C = '#0d1117', '#161b22', '#21262d'
    TEXT, TEXT_DIM = '#c9d1d9', '#8b949e'
    UP, DOWN = '#3fb950', '#f85149'
    TP_COL, SL_COL, ENTRY_COL = '#3fb950', '#f85149', '#58a6ff'

    n = len(window)
    price_range = float(highs.max() - lows.min()) or 1.0
    offset = price_range * 0.06
    min_body = price_range * 0.0008
    body_w = 0.62

    fig, ax = plt.subplots(figsize=(14, 7), dpi=120)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    trade_x1 = min(entry_pos, exit_pos) - 0.5
    trade_x2 = max(entry_pos, exit_pos) + 0.5

    ax.axvspan(trade_x1, trade_x2, color=ENTRY_COL, alpha=0.08, zorder=0)
    ax.fill_between(
        [trade_x1, trade_x2],
        [entry_price, entry_price],
        [pt_level, pt_level],
        color=TP_COL,
        alpha=0.10,
        zorder=1,
        linewidth=0,
    )
    ax.fill_between(
        [trade_x1, trade_x2],
        [entry_price, entry_price],
        [sl_level, sl_level],
        color=SL_COL,
        alpha=0.10,
        zorder=1,
        linewidth=0,
    )

    for i in range(n):
        color = UP if closes[i] >= opens[i] else DOWN
        ax.plot([i, i], [lows[i], highs[i]], color=color, linewidth=1.0, zorder=2, solid_capstyle='round')
        body_low = min(opens[i], closes[i])
        body_h = max(abs(closes[i] - opens[i]), min_body)
        ax.add_patch(
            Rectangle(
                (i - body_w / 2, body_low),
                body_w,
                body_h,
                facecolor=color,
                edgecolor=color,
                linewidth=0.6,
                zorder=3,
            )
        )

    line_x1 = max(-1, entry_pos - 2)
    line_x2 = min(n, exit_pos + 2)
    ax.hlines(pt_level, line_x1, line_x2, colors=TP_COL, linestyles='--', linewidth=1.4, label=f'Take-Profit  {pt_level:.5f}', zorder=4)
    ax.hlines(sl_level, line_x1, line_x2, colors=SL_COL, linestyles='--', linewidth=1.4, label=f'Stop-Loss    {sl_level:.5f}', zorder=4)
    ax.hlines(entry_price, line_x1, line_x2, colors=ENTRY_COL, linestyles=(0, (2, 2)), linewidth=1.1, label=f'Entry        {entry_price:.5f}', zorder=4)

    marker_in = '^' if side == 1 else 'v'
    ax.scatter(entry_pos, entry_price, color=ENTRY_COL, s=180, marker=marker_in, zorder=6, edgecolors='white', linewidths=1.0)
    exit_col = UP if net_ret_pct > 0 else DOWN
    ax.scatter(exit_pos, exit_price, color=exit_col, s=180, marker='X', zorder=6, edgecolors='white', linewidths=1.0)

    entry_dy = -offset * 1.8 if side == 1 else offset * 1.8
    exit_dy = offset * 1.8 if exit_price >= entry_price else -offset * 1.8

    ax.annotate(
        f'ENTRY\n{entry_price:.5f}\nprob={prob:.3f}',
        xy=(entry_pos, entry_price),
        xytext=(entry_pos, entry_price + entry_dy),
        ha='center',
        va='center',
        color=TEXT,
        fontsize=8.5,
        bbox=dict(boxstyle='round,pad=0.35', facecolor=PANEL, edgecolor=ENTRY_COL, alpha=0.95),
        zorder=7,
    )
    ax.annotate(
        f'EXIT\n{exit_price:.5f}\n{net_ret_pct:+.2f}%',
        xy=(exit_pos, exit_price),
        xytext=(exit_pos, exit_price + exit_dy),
        ha='center',
        va='center',
        color=TEXT,
        fontsize=8.5,
        bbox=dict(boxstyle='round,pad=0.35', facecolor=PANEL, edgecolor=exit_col, alpha=0.95),
        zorder=7,
    )

    step = max(1, n // 8)
    ticks = list(range(0, n, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([ts[i].strftime('%m-%d %H:%M') for i in ticks], color=TEXT_DIM, fontsize=8.5)
    ax.tick_params(axis='x', colors=TEXT_DIM, length=0, pad=4)
    ax.tick_params(axis='y', colors=TEXT_DIM, labelsize=8.5, length=0, pad=4)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.5f}'))

    ax.grid(True, color=GRID_C, linestyle='-', linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color(GRID_C)

    y_vals = [lows.min(), highs.max(), pt_level, sl_level, exit_price]
    y_min, y_max = min(y_vals), max(y_vals)
    y_span = (y_max - y_min) or 1.0
    ax.set_ylim(y_min - y_span * 0.12, y_max + y_span * 0.12)
    ax.set_xlim(-1, n)

    direction = 'LONG' if side == 1 else 'SHORT'
    outcome = 'TAKE-PROFIT' if b == 1 else ('STOP-LOSS' if b == -1 else 'TIME EXIT')
    ticker = df['ticker'][0]

    fig.suptitle(f'{ticker}   ·   {direction}   ·   {outcome}', color='white', fontsize=14, fontweight='bold', y=0.975)
    ax.set_title(
        f'Net Return: {net_ret_pct:+.2f}%    ·    prob = {prob:.3f}',
        color=exit_col,
        fontsize=11,
        fontweight='semibold',
        pad=10,
    )

    tp_dist = abs(pt_level - entry_price)
    sl_dist = abs(sl_level - entry_price)
    rr = tp_dist / sl_dist if sl_dist > 0 else float('nan')
    duration = exit_pos - entry_pos + 1

    stats = (
        f'RR (Plan)  : {rr:>5.2f}\n'
        f'Duration   : {duration:>3} bars\n'
        f'Gross      : {gross_ret * 100:>+6.2f}%\n'
        f'Fee        : {fee_rate * 100:>5.3f}%'
    )
    ax.text(
        0.987,
        0.03,
        stats,
        transform=ax.transAxes,
        color=TEXT_DIM,
        fontsize=8.5,
        ha='left',
        va='bottom',
        family='monospace',
        bbox=dict(boxstyle='round,pad=0.5', facecolor=PANEL, edgecolor=GRID_C, alpha=0.9),
    )

    ax.legend(
        loc='upper left',
        facecolor=PANEL,
        edgecolor=GRID_C,
        labelcolor=TEXT,
        fontsize=8.5,
        framealpha=0.95,
        borderpad=0.6,
        handlelength=2.2,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.show()


def plot_cpcv_report(cpcv_res: dict, ticker: str = '') -> None:
    """Plot combinatorial OOS equity trajectories and Sharpe ratio distribution from CPCV (AFML Ch. 12)."""
    equities = cpcv_res['equities']
    sharpes = cpcv_res['sharpes']
    pbo = cpcv_res['pbo']

    BG, PANEL, GRID_C, TEXT = '#0d1117', '#161b22', '#21262d', '#c9d1d9'
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=120, gridspec_kw={'width_ratios': [1.6, 1.0]})
    fig.patch.set_facecolor(BG)

    for ax in (ax1, ax2):
        ax.set_facecolor(PANEL)
        ax.grid(True, color=GRID_C, linewidth=0.6, alpha=0.7)
        ax.tick_params(colors=TEXT, labelsize=9)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        for sp in ('left', 'bottom'):
            ax.spines[sp].set_color(GRID_C)

    for i, eq in enumerate(equities):
        ax1.plot(eq * 100, linewidth=1.6, alpha=0.85, label=f'Path {i+1} (SR={sharpes[i]:.2f})')
    ax1.axhline(0.0, color='#8b949e', linestyle='--', linewidth=1.0)
    ax1.set_title(f'{ticker} — Combinatorial OOS Equity Paths (CPCV)', color='white', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Trade #', color=TEXT)
    ax1.set_ylabel('Cumulative Net Return, %', color=TEXT)
    ax1.legend(facecolor=BG, edgecolor=GRID_C, labelcolor=TEXT, fontsize=8.5, loc='upper left')

    ax2.hist(sharpes, bins=max(5, len(sharpes)), color='#58a6ff', edgecolor='white', alpha=0.85)
    ax2.axvline(
        np.median(sharpes),
        color='#3fb950',
        linestyle='--',
        linewidth=1.8,
        label=f'Median SR: {np.median(sharpes):.2f}',
    )
    ax2.axvline(0.0, color='#f85149', linestyle='-', linewidth=1.5, label=f'Zero SR (PBO: {pbo:.1f}%)')
    ax2.set_title('OOS Sharpe Ratio Distribution', color='white', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Annualized Sharpe Ratio', color=TEXT)
    ax2.set_ylabel('Path Count', color=TEXT)
    ax2.legend(facecolor=BG, edgecolor=GRID_C, labelcolor=TEXT, fontsize=8.5)

    plt.tight_layout()
    plt.show()
