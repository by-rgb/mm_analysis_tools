import numpy as np
import pandas as pd
import yaml
import os
import sys
import plotly.graph_objects as go

import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager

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
cwd = os.getcwd()

# 构建functions.py的通用绝对路径
## 确保这个脚本 functions.py 在这个路径下： ~/projects/analysis_tools/future_speculate/
ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# 把这个路径添加到系统路径中，这样就可以直接import future_speculate.functions.py
if ROOT_PATH not in sys.path:
    sys.path.append(ROOT_PATH)
from future_speculate.functions import preprocess_data, get_trade_hours


"""
param_1 = 30s滑动窗口内的市场成交量 / 10分钟滑动窗口内平均每30s成交量
param_2 = (high_price - low_price) / 最小价格变动单位
qwin_param_1 = 30s滑动窗口内的亏损

当前有三种模式：
A: 激进
B: 保守
C: 暂停


统计param_1, param_2, qwin_param_1的分布情况，画图，看看如何调节阈值。

要求：
    先画出图，看看行情切换的情况
"""
# 解析yaml文件
def parse_yaml(yaml_file):
    with open(yaml_file, 'r', encoding='utf-8') as f:
        params = yaml.load(f, Loader=yaml.FullLoader)
    return params

# 计算成交量比值
def trade_vol_ratio(df, contract, param_1_window, param_1_window_long):
    # 一秒两个切片，所以periods = param_1_window * 2
    periods = param_1_window * 2
    param_1_window = str(param_1_window) + 's'
    df[f'{param_1_window}_vol_{contract}'] = df[f'in_tick_vol_{contract}'].rolling(window=param_1_window, min_periods=periods).sum()
    df[f'{param_1_window_long}min_vol_{contract}'] = df[f'{param_1_window}_vol_{contract}'].rolling(window=param_1_window_long, min_periods=1).mean()
    df[f'trade_vol_ratio_{contract}'] = df[f'{param_1_window}_vol_{contract}'] / df[f'{param_1_window_long}min_vol_{contract}']
    return df

# 计算滑动窗口内价格变动tick数
def calc_price_change(df, contract, param_2_window):
    df[f'high_price_{contract}'] = df[f'last_price_{contract}'].rolling(param_2_window, min_periods=1).max()
    df[f'low_price_{contract}'] = df[f'last_price_{contract}'].rolling(param_2_window, min_periods=1).min()
    df[f'price_change_{contract}'] = (df[f'high_price_{contract}'] - df[f'low_price_{contract}']) / 5
    return df

# 计算滑动窗口内的新增亏损
def in_tick_pnl(df, contract, param_3_window):
    df[f'in_tick_pnl_{contract}'] = df[f'p&l_{contract}'].diff(1)
    df[f'pnl_change_{contract}'] = df[f'in_tick_pnl_{contract}'].rolling(param_3_window, min_periods=1).sum()
    return df

# 这个函数要call单独计算params_1 和params_2的函数，需要找到每个品种对应的交易时间段.
def params_in_sessions(df,
                       contract,
                       param_1_window,
                       param_1_window_long,
                       param_2_window,
                       param_3_window,
                       hours):
    df_list = []
    for start, end in hours:
        df_temp = df.between_time(start, end)
        # 计算params_1和params_2
        df_temp = trade_vol_ratio(df_temp, contract, param_1_window, param_1_window_long)
        df_temp = calc_price_change(df_temp, contract, param_2_window)
        try:
            df_temp = in_tick_pnl(df_temp, contract, param_3_window)
        except KeyError:
            pass
        df_list.append(df_temp)
    df_ = pd.concat(df_list)
    return df_

# 对每个切片的行情打上A\B\C标签
def adding_label(df,
                 contract,
                 param_1_ratio_upper,
                 param_2_change_upper,
                 param_3_loss_lower=None,
                 param_3_loss_upper=None):
    if f'pnl_change_{contract}' in df.columns:
        condition_a = ((df[f'trade_vol_ratio_{contract}'] <= param_1_ratio_upper) &
                  (df[f'price_change_{contract}'] <= param_2_change_upper) &
                  (df[f'pnl_change_{contract}'] <= param_3_loss_lower))

        condition_c = (((df[f'trade_vol_ratio_{contract}'] > param_1_ratio_upper) &
                   (df[f'pnl_change_{contract}'] <= param_3_loss_upper)) |
                  (df[f'price_change_{contract}'] > param_2_change_upper) &
                  (df[f'pnl_change_{contract}'] <= param_3_loss_upper) |
                  (df[f'pnl_change_{contract}'] > param_3_loss_upper))
        condition_b = ~(condition_a | condition_c)
    else:
        condition_a = ((df[f'trade_vol_ratio_{contract}'] <= param_1_ratio_upper) &
                  (df[f'price_change_{contract}'] <= param_2_change_upper))
        condition_c = ((df[f'trade_vol_ratio_{contract}'] > param_1_ratio_upper) |
                  (df[f'price_change_{contract}'] > param_2_change_upper))
        condition_b = ~(condition_a | condition_c)
    choices = ["A", "B", "C"]
    conditions = [condition_a, condition_b, condition_c]
    df[f'label_{contract}'] = np.select(conditions, choices, default="B")
    return df

def plot_prices_with_labels(df1, price_col1, label_col1, df2, price_col2, label_col2):

    fig = go.Figure()

    # Define colors for labels
    colors = {'A': 'green', 'B': 'yellow', 'C': 'red'}

    # Plotting price_1 from df1 with colors based on label_1
    for label in df1[label_col1].unique():
        filtered_df = df1[df1[label_col1] == label]
        fig.add_trace(go.Scatter(x=filtered_df.index, y=filtered_df[price_col1],
                                 mode='lines', name=f'Price 1 Label {label}',
                                 line=dict(color=colors[label])))

    # Plotting (price_2 + 10) from df2 with colors based on label_2 as dashed line
    for label in df2[label_col2].unique():
        filtered_df = df2[df2[label_col2] == label]
        fig.add_trace(go.Scatter(x=filtered_df.index, y=filtered_df[price_col2] + 10,
                                 mode='lines', name=f'Price 2 Label {label} + 10',
                                 line=dict(color=colors[label], dash='dash')))

    # Layout settings
    fig.update_layout(title='Price 1 and Price 2 (Price 1 + 10) Plot with Different Labels',
                      xaxis_title='Timestamp', yaxis_title='Price')

    # Show the plot
    fig.show()

    return fig


# 定义main函数
def main():
    # 读取yaml文件
    yaml_file = os.path.abspath(os.path.join(cwd, 'params.yaml'))
    params = parse_yaml(yaml_file)
    date = str(params['date'])
    target = params['target']
    major = params['major']
    exchange_id = params['exchange_id']
    # 以下window在计算各个参数值时需要用到
    param_1_window = params['param_1_window']
    param_1_window_long = params['param_1_window_long']
    param_1_ratio_lower = params['param_1_ratio_lower']
    param_1_ratio_upper = params['param_1_ratio_upper']
    param_2_window = params['param_2_window']
    param_2_change_lower = params['param_2_change_lower']
    param_2_change_upper = params['param_2_change_upper']
    tar_strat_num = params['tar_strat_num']
    maj_strat_num = params['maj_strat_num']
    param_3_window = params['param_3_window']
    param_3_loss_lower = params['param_3_loss_lower']
    param_3_loss_upper = params['param_3_loss_upper']

    # 获取当前品种的交易时段，目标合约和主力合约是同一品种
    trading_sessions = get_trade_hours(target)

    # 处理目标合约的数据
    df_target_list = preprocess_data(date, target, exchange_id, tar_strat_num, if_add_trade=True, if_add_period=True)
    df_tar_total = df_target_list[0]
    df_tar_total.columns = [f'{col}_{target}' for col in df_tar_total.columns]
    df_tar_total.rename(columns={f'最新价_{target}': f'last_price_{target}'}, inplace=True)
    df_tar_total = params_in_sessions(df_tar_total, target, param_1_window, param_1_window_long, param_2_window, param_3_window, trading_sessions)

    # 给每一个切片打上A\B\C标签
    df_tar_total = adding_label(df_tar_total, target, param_1_ratio_upper, param_2_change_upper, param_3_loss_lower, param_3_loss_upper)

    # 处理主力合约的数据
    df_maj_list = preprocess_data(date, major, exchange_id, maj_strat_num)
    df_maj_total = df_maj_list[0]
    df_maj_total.columns = [f'{col}_{major}' for col in df_maj_total.columns]
    df_maj_total.rename(columns={f'最新价_{major}': f'last_price_{major}'}, inplace=True)
    df_maj_total = params_in_sessions(df_maj_total, major, param_1_window, param_1_window_long, param_2_window, param_3_window, trading_sessions)

    # 给每一个切片打上A\B\C标签
    df_maj_total = adding_label(df_maj_total, major, param_1_ratio_upper, param_2_change_upper, param_3_loss_lower=None, param_3_loss_upper=None)

    df_maj_total['last_price_2'] = df_tar_total[f'last_price_{target}'] + 10

    plot_prices_with_labels(df_tar_total, f'last_price_{target}', f'label_{target}',
                            df_maj_total, f'last_price_2', f'label_{major}')


if __name__ == '__main__':
    main()