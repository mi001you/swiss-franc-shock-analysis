import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def load_axiory_csv(filepath: str, split_hm: bool = False) -> pd.DataFrame:
    """Load headerless MT4/Axiory M1 CSV and normalize Datetime (Server Time, UTC+2)."""
    if split_hm:
        cols = ["Date", "Hour", "Minute", "Open", "High", "Low", "Close", "Volume"]
        df = pd.read_csv(filepath, header=None, names=cols)
        t_str = (
            df["Hour"].astype(str).str.zfill(2)
            + ":"
            + df["Minute"].astype(str).str.zfill(2)
        )
        df["Datetime"] = pd.to_datetime(df["Date"] + " " + t_str)
    else:
        cols = ["Date", "Time", "Open", "High", "Low", "Close", "Volume"]
        df = pd.read_csv(filepath, header=None, names=cols)
        df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"])

    return (
        df[["Datetime", "Date", "Open", "High", "Low", "Close", "Volume"]]
        .sort_values("Datetime")
        .reset_index(drop=True)
    )


def analyze_jan15(df: pd.DataFrame, pair: str, is_chf_base: bool = False) -> dict:
    """Compute pre-shock baseline (11:29 server) vs. Jan 15 intraday extreme and close."""
    jan15 = df[df["Date"] == "2015.01.15"].copy()
    pre_shock = jan15.loc[
        jan15["Datetime"] == "2015-01-15 11:29:00", "Close"
    ].values[0]
    day_close = jan15.iloc[-1]["Close"]

    if not is_chf_base:
        extreme_idx = jan15["Low"].idxmin()
        extreme_price = jan15.loc[extreme_idx, "Low"]
        extreme_type = "Intraday Low"
        chf_gain_pct = (((1.0 / extreme_price) - (1.0 / pre_shock)) / (1.0 / pre_shock)) * 100
    else:
        extreme_idx = jan15["High"].idxmax()
        extreme_price = jan15.loc[extreme_idx, "High"]
        extreme_type = "Intraday High"
        chf_gain_pct = ((extreme_price - pre_shock) / pre_shock) * 100

    extreme_time = jan15.loc[extreme_idx, "Datetime"].strftime("%H:%M")
    max_move_pct = ((extreme_price - pre_shock) / pre_shock) * 100
    close_move_pct = ((day_close - pre_shock) / pre_shock) * 100

    return {
        "Pair": pair,
        "Pre_Shock_Close_1129": pre_shock,
        "Extreme_Type": extreme_type,
        "Extreme_Price": extreme_price,
        "Extreme_Time_Server_UTC2": extreme_time,
        "Max_Pair_Move_Pct": round(max_move_pct, 2),
        "Max_CHF_Purchasing_Power_Gain_Pct": round(chf_gain_pct, 2),
        "Jan15_Close_2359": day_close,
        "Close_vs_PreShock_Pct": round(close_move_pct, 2),
    }


def make_eurchf_15m_chart(eurchf_m1: pd.DataFrame, output_path: str) -> None:
    """Generate the annotated EUR/CHF 15-minute candlestick chart for Jan 15, 2015."""
    m15 = (
        eurchf_m1.set_index("Datetime")
        .resample("15min", label="left", closed="left")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
        .reset_index()
    )
    sub = m15[
        (m15["Datetime"] >= "2015-01-15 09:00:00")
        & (m15["Datetime"] <= "2015-01-15 15:00:00")
    ].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
    ax.set_facecolor("white")
    ax.grid(True, color="#e5e7eb", linestyle="-", linewidth=0.7, zorder=0)

    width = 0.55
    for i, row in sub.iterrows():
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
        up = c >= o
        color = "#10b981" if up else "#ef4444"
        edge = "#059669" if up else "#dc2626"
        ax.plot([i, i], [l, h], color=color, linewidth=1.0, zorder=2)
        bot = min(o, c)
        ht = abs(c - o)
        if ht == 0:
            ax.plot([i - width / 2, i + width / 2], [c, c], color=color, linewidth=1.3, zorder=3)
        else:
            ax.add_patch(
                Rectangle((i - width / 2, bot), width, ht, facecolor=color, edgecolor=edge, linewidth=0.7, zorder=3)
            )

    ax.axhline(1.2000, color="#374151", linestyle="--", linewidth=1.0, label="SNB 1.2000 Floor")
    idx_1130 = sub.index[sub["Datetime"] == pd.Timestamp("2015-01-15 11:30:00")][0]
    ax.axvline(idx_1130, color="#6b7280", linestyle=":", linewidth=1.2, label="11:30 Server (09:30 UTC / 18:30 JST)")

    ax.yaxis.tick_right()
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.4f"))
    tick_idx = np.linspace(0, len(sub) - 1, 7, dtype=int)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([sub.loc[k, "Datetime"].strftime("%H:%M") for k in tick_idx], fontsize=8.5)
    ax.set_xlabel("Time on January 15, 2015 — Axiory Server Time (UTC+2)", fontsize=8.5)
    ax.set_title("EUR/CHF 15-Minute Chart (Jan 15, 2015) — Axiory Historical Feed", loc="left", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def make_indexed_comparison_chart(datasets: dict, output_path: str) -> None:
    """Generate the 4-pair indexed CHF strength chart (Jan 2, 2015 open = 100)."""
    hourly = {}
    for pair, df in datasets.items():
        hourly[pair] = df.set_index("Datetime").resample("1h").agg({"Close": "last"}).dropna()["Close"]

    common_idx = hourly["EURCHF"].index
    for k in ["USDCHF", "GBPCHF", "CHFJPY"]:
        common_idx = common_idx.intersection(hourly[k].index)

    start_ts = common_idx[0]
    norm = pd.DataFrame(index=common_idx)
    norm["EURO"] = ((1.0 / hourly["EURCHF"].loc[common_idx]) / (1.0 / hourly["EURCHF"].loc[start_ts])) * 100
    norm["USD"] = ((1.0 / hourly["USDCHF"].loc[common_idx]) / (1.0 / hourly["USDCHF"].loc[start_ts])) * 100
    norm["POUND"] = ((1.0 / hourly["GBPCHF"].loc[common_idx]) / (1.0 / hourly["GBPCHF"].loc[start_ts])) * 100
    norm["YEN"] = (hourly["CHFJPY"].loc[common_idx] / hourly["CHFJPY"].loc[start_ts]) * 100

    fig, ax = plt.subplots(figsize=(8.0, 5.8), dpi=200)
    ax.set_facecolor("white")
    ax.grid(True, axis="y", linestyle=":", color="#9ca3af", linewidth=0.9)

    x = np.arange(len(norm))
    styles = [
        ("EURO", "#15803d", "EURO (1 / EUR/CHF)"),
        ("USD", "#1d4ed8", "US DOLLAR (1 / USD/CHF)"),
        ("POUND", "#4b5563", "POUND (1 / GBP/CHF)"),
        ("YEN", "#b45309", "YEN (CHF/JPY)"),
    ]
    for col, color, label in styles:
        ax.plot(x, norm[col], color=color, linewidth=2.0, label=label)
        ax.scatter(x[-1], norm[col].iloc[-1], color=color, s=40)

    shock_pos = norm.index.get_loc(pd.Timestamp("2015-01-15 12:00:00"))
    ax.axvline(shock_pos, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.75)

    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.set_ylim(92, 132)
    tick_dates = ["2015-01-02", "2015-01-08", "2015-01-15", "2015-01-22", "2015-01-29"]
    tick_positions = [np.argmin(np.abs(norm.index - pd.Timestamp(td))) for td in tick_dates]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([pd.Timestamp(td).strftime("Jan '%d") for td in tick_dates])
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    plt.suptitle("CHF Surge Across Major Currency Pairs (January 2015)", x=0.04, y=0.96, ha="left", fontsize=13.5, fontweight="bold")
    ax.set_title("Value of 1 Swiss franc indexed to Jan 2, 2015 = 100 (Hourly Close)", loc="left", fontsize=9.5, color="#374151")
    plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.92])
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    os.makedirs("output", exist_ok=True)
    datasets = {
        "EURCHF": load_axiory_csv("data/EURCHF_2015_Jan.csv", split_hm=True),
        "USDCHF": load_axiory_csv("data/USDCHF_2015_Jan.csv", split_hm=False),
        "GBPCHF": load_axiory_csv("data/GBPCHF_2015_Jan.csv", split_hm=False),
        "CHFJPY": load_axiory_csv("data/CHFJPY_2015_Jan.csv", split_hm=False),
    }

    results = [
        analyze_jan15(datasets["EURCHF"], "EUR/CHF", is_chf_base=False),
        analyze_jan15(datasets["USDCHF"], "USD/CHF", is_chf_base=False),
        analyze_jan15(datasets["GBPCHF"], "GBP/CHF", is_chf_base=False),
        analyze_jan15(datasets["CHFJPY"], "CHF/JPY", is_chf_base=True),
    ]
    summary_df = pd.DataFrame(results)
    summary_df.to_csv("output/summary_metrics.csv", index=False)
    print(summary_df.to_string(index=False))

    make_eurchf_15m_chart(datasets["EURCHF"], "output/set1_EURCHF_15m.png")
    make_indexed_comparison_chart(datasets, "output/chf_surge_editorial_jan2015.png")


if __name__ == "__main__":
    main()
