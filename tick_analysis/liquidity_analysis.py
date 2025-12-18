import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
from datetime import time, datetime
import re
import sys


# 针对macOS和Windows设置不同的字体
def is_font_available(font_name):
    available_fonts = set(f.name for f in font_manager.fontManager.ttflist)
    return font_name in available_fonts


plt.rcParams['axes.unicode_minus'] = False
font_name = 'SimHei'
if is_font_available(font_name):
    plt.rcParams['font.sans-serif'] = 'SimHei'
else:
    plt.rcParams['font.family'] = ['Heiti TC']
# Get the current working directory

# 构建functions.py的通用绝对路径
## 确保这个脚本 functions.py 在这个路径下： ~/projects/analysis_tools/future_speculate/
ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# 把这个路径添加到系统路径中，这样就可以直接import future_speculate.functions.py
if ROOT_PATH not in sys.path:
    sys.path.append(ROOT_PATH)
from future_speculate.functions import tick_size, get_trade_size


# 定义 parse_trade_list 函数
def liquidity_summary(df_, date, contract):
    # 计算tick_size
    trade_size = get_trade_size(contract)
    ts = tick_size(contract)
    total_ticks = df_.shape[0]
    df_['spread'] = ((df_['市场ask1价'] - df_['市场bid1价']) / ts).astype(int)
    min_spread = df_['spread'].min()
    desc = df_['spread'].describe(percentiles=list(np.arange(0, 1, 0.05))).to_frame()
    desc.rename(columns={'spread': date}, inplace=True)
    desc = desc.T
    desc.index_name = 'date'
    desc.reset_index(drop=False, inplace=True)
    max_spread = min(30, df_['spread'].max())
    df_tmp = pd.DataFrame({"spread": list(range(min_spread, max_spread + 1))})
    df_ = pd.concat([df_, df_tmp], ignore_index=True)
    df_ = df_.dropna(subset=['instrumentid'])
    in_ten_ticks_ratio = round((df_['spread'] <= 10).sum() / total_ticks, 3) * 100
    bid_1_vol_10 = df_[df_['spread'] <= 10]['市场bid1量'].mean()
    ask_1_vol_10 = df_[df_['spread'] <= 10]['市场ask1量'].mean()
    ten_ticks_ratio = round((df_['spread'] == 10).sum() / total_ticks, 3) * 100
    mean_spread = df_['spread'].mean().round(3)
    # plotting trends of spreads
    # plot_trend(df_, contract, date, ten_ticks_ratio)
    df_['in_tick_vol'] = df_['市场成交量'].diff().fillna(0)
    # 统计价差在10ticks以内且有成交的切片数量
    mask_traded = ((df_['spread'] <= 10) & (df_['in_tick_vol'] >= 1))
    df_['trade_within_10t'] = 0
    df_.loc[mask_traded, 'trade_within_10t'] = 1
    df_['in_tick_turnover'] = df_['市场成交金额'].diff().fillna(0)
    df_['tick_avgp'] = np.where(
        df_['in_tick_vol'] == 0,
        0,
        (df_['in_tick_turnover'] / df_['in_tick_vol'] / trade_size).round(2)
    )

    ten_ticks_trade_ratio = np.where((df_['spread'] <= 10).sum() > 0,
                                     df_['trade_within_10t'].sum() / (df_['spread'] <= 10).sum() * 100, 0).round(2)
    df_['vol%'] = df_['in_tick_vol'] / (df_[['市场ask1量', '市场bid1量']].mean(axis=1).shift(1)) * 100
    df_groups = df_.groupby('spread')
    df_tick = pd.DataFrame(df_groups['trading_date'].count() / total_ticks * 100).round(4)  # 每种spread 占总理论切片的百分比
    df_tick.columns = ['切片数量占比%']
    df_vol = df_groups[['市场ask1量', '市场bid1量', 'in_tick_vol']].mean().round(4)  # 每种spread 平均挂单量
    df_vol.rename(
        columns={'市场ask1量': '卖一平均挂单量', '市场bid1量': '买一平均挂单量', 'in_tick_vol': '切片内平均成交量'},
        inplace=True)
    df_in_vol = pd.DataFrame(df_groups['vol%'].mean().round(4))  # 成交量占上一tick 挂单量的%
    df_in_vol.columns = ['切片内成交量占上个切片挂单量比值']
    df_analysis = pd.concat([df_tick, df_vol, df_in_vol], axis=1)
    df_analysis = df_analysis.reset_index().sort_values(by='spread', ascending=True)
    df_analysis['spread_id'] = '盘口' + df_analysis['spread'].astype(str) + '跳'
    df_analysis.set_index('spread_id', inplace=True)
    df_analysis.drop('spread', axis=1, inplace=True)
    df_analysis.fillna(0, inplace=True)
    data_dict = df_analysis.to_dict(orient='index')
    merged_dict = {}
    merged_dict['contract'] = contract
    merged_dict['date'] = date
    merged_dict['总切片数'] = total_ticks
    merged_dict["in_ten_ticks_ratio"] = in_ten_ticks_ratio
    merged_dict["ten_ticks_ratio"] = ten_ticks_ratio
    merged_dict['盘口10跳以内买一平均挂单量'] = bid_1_vol_10
    merged_dict['盘口10跳以内卖一平均挂单量'] = ask_1_vol_10
    merged_dict['盘口10跳成交的切片占比'] = ten_ticks_trade_ratio
    merged_dict['平均价差'] = mean_spread
    print(df_['trade_within_10t'].sum())
    merged_dict['10t_成交量占市场比'] = np.where(df_.loc[df_.index[-1], "市场成交量"] > 0,
                                                 df_['trade_within_10t'].sum() / df_.loc[df_.index[-1], "市场成交量"] * 100,
                                                 0).round(4)
    # 遍历原始字典的键和值
    for key, value in data_dict.items():
        # 使用嵌套的键来构建新的键
        for inner_key, inner_value in value.items():
            new_key = f'{key}_{inner_key}'
            merged_dict[new_key] = inner_value

    return df_, merged_dict, desc


def plot_trend_single(df, column, date):
    """
    Plot the specified columns against the LocalTime_target column.

    Parameters:
    - df: The dataframe containing the data
    - columns: List of column names to be plotted
    - target: Target string to construct the 'LocalTime_target' column name
    """

    local_time_col = 'datetime'
    # df = df[df['tick_avgp'] > 0]

    # Plot each specified column against the LocalTime_target column
    # condition = df['spread'] <= 10
    condition = df['in_tick_vol'] > 0
    plt.scatter(df[local_time_col], df[column], label=column, color='blue')
    plt.scatter(df[local_time_col][condition], df[column][condition], label=column, color='red')

    plt.xlabel(local_time_col)
    plt.ylabel('Value')
    plt.title(f'Trend of {column} against {local_time_col}')
    plt.legend()
    plt.grid(False)
    if not os.path.exists('liquidity_plots'):
        os.mkdir('liquidity_plots')
    # plt.savefig(f'liquidity_plots/{column}_against_{local_time_col}_{date}.png', dpi=300)
    plt.show()
    return None
