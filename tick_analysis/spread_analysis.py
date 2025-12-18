import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 把这个路径添加到系统路径中，这样就可以直接import future_speculate.functions.py
if ROOT_PATH not in sys.path:
    sys.path.append(ROOT_PATH)
from future_speculate.functions import setting_font

setting_font()

def calc_spread(df_tar, df_maj, target, major):
    df_tar.reset_index(inplace=True)
    df_maj.reset_index(inplace=True)
    df_tar['in_tick_vol'] = df_tar['市场成交量'].diff().fillna(0)
    df_maj['in_tick_vol'] = df_maj['市场成交量'].diff().fillna(0)
    df_tar.rename(columns={"index": "datetime_"}, inplace=True)
    df_maj.rename(columns={"index": "datetime_"}, inplace=True)
    cols_to_rename = df_tar.columns.difference(["datetime_"])
    df_tar.rename(columns={col: col + f"_{target}" for col in cols_to_rename}, inplace=True)
    df_maj.rename(columns={col: col + f"_{major}" for col in cols_to_rename}, inplace=True)
    df_tar["mid_price_" + target] = round((df_tar["市场bid1价_" + target] + df_tar["市场ask1价_" + target]) / 2, 0)
    df_maj["mid_price_" + major] = round((df_maj["市场bid1价_" + major] + df_maj["市场ask1价_" + major]) / 2, 0)
    df = pd.merge(df_tar, df_maj, on='datetime_')
    df["mid_spread"] = df["mid_price_" + target] - df["mid_price_" + major]
    df["bid1_spread"] = df["市场bid1价_" + target] - df["市场bid1价_" + major]
    df["ask1_spread"] = df["市场ask1价_" + target] - df["市场ask1价_" + major]
    df["last_spread"] = df["最新价_" + target] - df["最新价_" + major]
    return df, ["mid_spread", "bid1_spread", "ask1_spread", "last_spread"]


def plot_spread_single(df, column_name, date):
    """
    Plot the trend of the specified column against the datetime column and the histogram of the column.
    """
    # Check if the dataframe has the required columns
    if column_name not in df.columns:
        print("The dataframe does not have the required columns.")
        return

    # Plot the trend
    plt.figure(figsize=(10, 6))
    plt.plot(df["datetime_"], df[column_name], label=column_name)
    plt.xlabel('Datetime')
    plt.ylabel('Value')
    plt.title(f'Trend of {column_name} against Datetime')
    plt.legend()
    plt.grid(True)
    if not os.path.exists('spread_plots'):
        os.mkdir('spread_plots')
    plt.savefig(f'spread_plots/trend_{column_name}_{date}.png', dpi=300)
    plt.show()

    # Plot the histogram with detailed x-axis
    plt.figure(figsize=(10, 6))
    counts, bins, patches = plt.hist(df[column_name], bins=20, density=True, alpha=0.7, label=f'{column_name} values')

    # 设置x轴的刻度值为bin的边界值
    plt.xticks(bins)

    plt.xlabel('Value')
    plt.ylabel('Probability')
    plt.title(f'Frequency of {column_name} with Probability')
    plt.legend()
    plt.grid(True)
    if not os.path.exists('spread_plots'):
        os.mkdir('spread_plots')
    plt.savefig(f'spread_plots/histogram_{column_name}_{date}.png', dpi=300)
    plt.show()


def plot_trend(df, columns, date):
    """
    Plot the specified columns against the LocalTime_target column.

    Parameters:
    - df: The dataframe containing the data
    - columns: List of column names to be plotted
    - target: Target string to construct the 'LocalTime_target' column name
    """

    local_time_col = 'datetime_'

    # Plot each specified column against the LocalTime_target column
    for column in columns:
        plt.plot(df[local_time_col], df[column], label=column)

    plt.xlabel(local_time_col)
    plt.ylabel('Value')
    plt.title(f'Trend of columns against {local_time_col}')
    plt.legend()
    plt.grid(True)
    if not os.path.exists('spread_plots'):
        os.mkdir('spread_plots')
    plt.savefig(f'spread_plots/trend_against_{local_time_col}_{date}.png', dpi=300)
    plt.show()



