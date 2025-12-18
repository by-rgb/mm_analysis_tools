# -*- coding: utf-8 -*-
"""
Created on Tue Nov  7 17:55:33 2023

@author: admin
"""
import numpy as np
import pandas as pd
import os
import re
import yaml

from datetime import datetime, time, timedelta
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

import warnings

warnings.filterwarnings('ignore')

import plotly.graph_objects as go
from plotly.subplots import make_subplots

# import plotly.offline as pyo

"""时间差建模"""
from sklearn.linear_model import LinearRegression

# from statsmodels.tsa.arima.model import ARIMA
# from statsmodels.tsa.stattools import adfuller, acf, pacf
# from statsmodels.graphics.tsaplots import plot_acf, plot_pacf, plot_predict

# 交易时间段
Night_0230_trading_hours = [
    (time(21, 0), time(23, 59, 59, 500000)),
    (time(0, 0), time(2, 30)),
    (time(9, 0), time(10, 15)),
    (time(10, 30), time(11, 30)),
    (time(13, 30), time(15, 0))
]

Night_2300_trading_hours = [
    (time(21, 0), time(23, 0)),  # time(22, 59, 59, 500000)
    (time(9, 0), time(10, 15)),
    (time(10, 30), time(11, 30)),
    (time(13, 30), time(15, 0))
]

Night_0100_trading_hours = [
    (time(21, 0), time(23, 59, 59, 500000)),
    (time(0, 0), time(1, 00)),
    (time(9, 0), time(10, 15)),
    (time(10, 30), time(11, 30)),
    (time(13, 30), time(15, 0))
]

Day_trading_hours = [
    (time(9, 0), time(11, 30)),
    (time(9, 0), time(10, 15)),
    (time(10, 30), time(11, 30)),
    (time(13, 30), time(15, 0))
]

convert_plot_seconds_fun = lambda x: x.total_seconds()


def get_date_list(start: str, end: str):
    # 获取从start到end之间到所有工作日，以str格式存入date_list中
    date_list = pd.date_range(start, end, freq='B')
    date_list = [datetime.strftime(date, '%Y%m%d') for date in date_list]
    return date_list


def get_config_future(yaml_file):
    with open(yaml_file, 'r') as f:
        cfg = yaml.safe_load(f)
    start_d = str(cfg['start_date'])
    end_d = str(cfg['end_date'])
    future_list = cfg['future_list'].split(' ')
    exchange_id = cfg['exchange_id']
    strategy_num_list = cfg['strategy_num'].split(' ') if cfg['strategy_num'] else []
    date_list = get_date_list(start_d, end_d)
    return exchange_id, future_list, date_list, strategy_num_list


def get_underlying(string):
    # extract_english_part_before_digits 默认该字符串中开头的是英文部分，然后是数字部分
    pattern = r'([A-Za-z]+)\d+'
    match = re.search(pattern, string)
    if match:
        return match.group(1)
    else:
        return None


def get_trade_hours(symbol):
    # 需要把各个合约的交易时间段都写出来，当前只写了一部分
    if get_underlying(symbol) in ['c', 'ru', 'm', 'j', 'jm']:
        trade_hours = Night_2300_trading_hours
    elif get_underlying(symbol) in ['ag', 'au']:
        trade_hours = Night_0230_trading_hours
    elif get_underlying(symbol) in ['PK']:
        trade_hours = Day_trading_hours
    elif get_underlying(symbol) in ['cu']:
        trade_hours = Night_0100_trading_hours
    else:
        print('underlying not found, pls check')
        return
    return trade_hours


def get_trade_sizes(symbol):
    trade_sizes = 0
    if get_underlying(symbol) in ['c', 'OI', 'ru']:
        trade_sizes = 10
    elif get_underlying(symbol) in ['PK']:
        trade_sizes = 5
    elif get_underlying(symbol) in ['jm']:
        trade_sizes = 60
    elif get_underlying(symbol) in ['j']:
        trade_sizes = 100
    else:
        print('underlying not found, pls check')
    return trade_sizes


def convert_exchange_time(exchange_time_str):
    """
    处理交易所的行情切片时间戳
    输入：
        211201500
    输出：
        str: 21:12:01.500
    """
    exchange_time_str = str(exchange_time_str).split('.')[0]
    hours, minutes, seconds, ms = exchange_time_str[:2], exchange_time_str[2:4], exchange_time_str[
                                                                                 4:6], exchange_time_str[6:]
    ms = ms.zfill(3)
    formatted_time_str = f"{hours}:{minutes}:{seconds}.{ms}"
    try:
        return (datetime.strptime(formatted_time_str, "%H:%M:%S.%f"))
    except:
        print(exchange_time_str, hours, minutes, seconds, ms)


def convert_logtime(logtime_str):
    """
    处理本地时间戳timestamp（qwin系统的时间戳）
    输入：
        2023-10-24 20:59:00.496ms.338us
    输出：
        只保留时间部分，并且以类似格式存储：20:59:00.496338
    """
    # 处理日志的时间戳
    date_str, time_parts = logtime_str.split(' ')
    hours, minutes, seconds_and_ms_us = time_parts.split(':')
    seconds, ms, us = seconds_and_ms_us.split('.')
    milliseconds = ms[:-2]
    microseconds = us[:-2]
    formatted_time_str = f"{hours}:{minutes}:{seconds}.{milliseconds}{microseconds}"
    return datetime.strptime(formatted_time_str, "%H:%M:%S.%f")


def convert_exchange_time_to_datetime(date_str, exchange_time_str):
    """
    将转换之后的行情切片时间戳加上交易日，输出的时间部分只精确到毫秒
    """
    exchange_time_str = str(exchange_time_str).split('.')[0]
    hours, minutes, seconds, ms = exchange_time_str[:2], exchange_time_str[2:4], exchange_time_str[
                                                                                 4:6], exchange_time_str[6:]
    ms = ms.zfill(3)
    formatted_time_str = f"{date_str} {hours}:{minutes}:{seconds}.{ms}"
    try:
        return (datetime.strptime(formatted_time_str, "%Y-%m-%d %H:%M:%S.%f"))
    except:
        print(exchange_time_str, hours, minutes, seconds, ms)


def adjust_time(original_time, time_delta):
    """
    调整目标列的时间，调整之后的时间 - 调整前的时间 = time_delta

    :param original_time: datetime.time object to be adjusted.
    :param time_delta: datetime.timedelta object for the adjustment.
    :return: Adjusted datetime.time object.
    """
    try:
        # 使用当前日期或任意固定日期将时间转换为完整的datetime对象
        datetime_obj = datetime.combine(datetime.today(), original_time)
        # 调整时间
        new_datetime = datetime_obj + time_delta
        # 返回调整后的时间部分
        return new_datetime.time()
    except TypeError as e:
        print(f"Error adjusting time: {e}")
        return None


def convert_logtime_to_datetime(logtime_str):
    """将本地时间戳timestamp转化为日期时间格式，时间部分精确到微秒，输出为字符串"""
    date_str, time_parts = logtime_str.split(' ')
    hours, minutes, seconds_and_ms_us = time_parts.split(':')
    seconds, ms, us = seconds_and_ms_us.split('.')
    milliseconds = ms[:-2]
    microseconds = us[:-2]
    # Reformatting string to fit Python's datetime parsing
    formatted_time_str = f"{date_str} {hours}:{minutes}:{seconds}.{milliseconds}{microseconds}"
    return datetime.strptime(formatted_time_str, "%Y-%m-%d %H:%M:%S.%f")


def list_all_files(directory):
    """获得交易日对应的文件夹下所有文件的路径"""
    file_list = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            file_list.append(os.path.join(root, file))
    return (file_list)


def get_file_list(all_files, symbol, strategy_num):
    """
    获取md文件的路径和OnRtnTrade的文件路径
    根据qwin日志解析的文件夹下，找指定期货合约市场数据和交易数据的文件,行情数据优先找 ru2403_md.csv,期货合约_md.csv文件
    如果某个期货合约没有这种整理合并好的文件，随便取一个策略收取的行情文件 
    """
    file_md_pattern = symbol + '_md.csv'
    file_md = [file for file in all_files if file.endswith(file_md_pattern)]
    if not file_md:
        file_md = [file for file in all_files if (symbol in file) and file.endswith('md.csv')]
        # file_md = file_md
    file_trade_end_pattern = 'OnRtnTrade.csv'
    file_trade = [file for file in all_files if (symbol in file) and (file.endswith(file_trade_end_pattern))]
    file_trade = [file for file in file_trade if strategy_num in file] if strategy_num else []
    file_order_end_pattern = 'order.csv'
    file_order = [file for file in all_files if
                  (('闪电下单' not in file) and (file.endswith(file_order_end_pattern))) and (symbol in file)]
    file_order = [file for file in file_order if strategy_num in file] if strategy_num else []
    return (file_md, file_trade, file_order)


def read_trade_file(trade_file_list):
    """处理OnRtnTrade里的时间。增加新的一列，名为datetime，将qwin的本地时间：timestamp转化为日期时间（精确到微秒）的字符串。"""
    df_list = []
    if trade_file_list:
        for file in trade_file_list:
            df1 = pd.read_csv(file, error_bad_lines=False, warn_bad_lines=True)
            df_list.append(df1)
        df = pd.concat(df_list)
        df['datetime'] = df['timestamp'].apply(convert_logtime_to_datetime)
        df['前行情切片时间戳'] = df['前行情切片时间戳'].astype(str).str.zfill(9)
        df['后行情切片时间戳'] = df['后行情切片时间戳'].astype(str).str.zfill(9)
        df.sort_values(by='datetime', inplace=True)
        df = df.reset_index(drop=True)
    else:
        print('交易文件列表为空，没有交易')
        df = pd.DataFrame()

    return (df)


def read_md_file(md_file_list):
    """处理md，增加time_md列，将交易所的行情切片时间戳转化为精确到毫秒的时间格式"""
    df_list = []
    data_types = {'行情切片时间戳': str}
    if md_file_list:
        for file in md_file_list:
            df1 = pd.read_csv(file, error_bad_lines=False, warn_bad_lines=True, dtype=data_types)
            df_list.append(df1)
        df = pd.concat(df_list)
        df['行情切片时间戳'] = df['行情切片时间戳'].str.zfill(9)  # 补齐之后的行情切片时间戳精确到微秒
        df = df.sort_values(by=['timestamp'])
        df['datetime'] = df['timestamp'].apply(convert_logtime_to_datetime)
        df['time_md'] = df['行情切片时间戳'].apply(convert_exchange_time)
        df.reset_index(drop=True, inplace=True)
        df.set_index('time_md', inplace=True)
    else:
        print('没有该期货合约的市场数据')
        df = pd.DataFrame()
    return (df)


def read_order_file(order_file_list):
    df_list = []
    # In OnRtnOrder, logtime is as timestamp in md and OnRtnTrade
    data_types = {'logtime': str}
    if order_file_list:
        for file in order_file_list:
            df1 = pd.read_csv(file, error_bad_lines=False, warn_bad_lines=True, dtype=data_types)
            df_list.append(df1)
        df = pd.concat(df_list)
        df = df.sort_values(by=['logtime'])
        df['datetime'] = df['logtime'].apply(convert_logtime_to_datetime)
        df.reset_index(drop=True, inplace=True)
    else:
        print('没有该期货合约的报单数据')
        df = pd.DataFrame()
    return (df)


def logtime_exchange_time_diff(exchange_dt, log_dt):
    """计算交易所行情切片时间戳和本地时间戳的时间差异"""
    if log_dt and exchange_dt:
        time_dif = exchange_dt - log_dt
        return (time_dif)
    else:
        print('两个时间其中一个缺失')
        return (np.nan)


def before_open_time_adjust(start, time_delta=timedelta(minutes=-1)):
    # 晚上开盘和早上第一小节开盘的时间需要调节time_delta这么多
    # 当前time_delta = -1 minute, which, based on the location where this method is called, implies that the
    # md would include data from 20:59:00 and 08:59:00
    start = adjust_time(start, time_delta) if start == time(21, 0) or start == time(9, 0) else start
    return (start)


def add_trade_time_group(df_md, hours):
    """根据交易时间段增加一列分组，同时过滤非交易时段的数据
    输出一个标注了不同交易时段组别的行情数据df和每一个组别对应的交易起止时间的dictionary"""

    df_list = []
    group_id = 0
    trade_hour_dict = dict()
    for start, end in hours:
        start = before_open_time_adjust(start)
        group_id += 1
        temp_df = df_md.between_time(start, end)
        temp_df['分组'] = group_id
        trade_hour_dict[group_id] = (start, end)
        df_list.append(temp_df)
    df_md_temp = pd.concat(df_list)
    return (df_md_temp, trade_hour_dict)


def get_trade_date_group(df_md):
    """获取到交易日的日期。"""
    df_md['date'] = df_md['timestamp'].str[:10]
    df_md_gp = df_md.groupby(['分组']).agg({'date': get_mode})
    trade_date_dict = df_md_gp.to_dict()['date']
    return (trade_date_dict)


def get_mode(series):
    return (series.mode().iloc[0])


def add_cols_to_md(df_md, thresh_second=30):
    """增加一行，记录本地时间和行情切片时间戳的时间差，列名为log_md_time。
    再增加一行，plot_seconds，记录本地时间和交易所时间差的秒数"""
    # 本地和行情切片时间差异超过30s 的剔除
    df_md['time_md'] = df_md['行情切片时间戳'].apply(convert_exchange_time)
    df_md['time_log'] = df_md['timestamp'].apply(convert_logtime)
    df_md['log_md_time'] = df_md['time_log'] - df_md['time_md'] # log_md_time：本地时间戳 - 行情切片时间戳
    df_md['plot_seconds'] = (df_md['log_md_time']).dt.total_seconds() # 本地时间和交易所时间差的秒数
    df_md = df_md[df_md['plot_seconds'].abs() <= thresh_second]
    df_md.sort_index(inplace=True)
    return (df_md)


def time_offset_lr(df_temp_plot, strategy_name, gp_name):
    """
    构建一个线性回归模型来预测从开盘到现在的time lapsed来推测当前本地时间和交易所的时间差应该是多少。
    Parameters
    ----------
    df_temp_plot : DataFrame
        选取的一个交易时段的行情数据，多条策略对应同一个行情切片，只选取一条策略收取的行情切片

    Returns
    -------
    df和回归的模型参数
    """
    # 在get_time_offset中被调用
    lr = LinearRegression()
    df_with_prd = df_temp_plot.query(f"Strategy=='{strategy_name}'")
    df_with_prd = df_with_prd.sort_values(by=['timestamp'])
    bg_time = df_with_prd['datetime'].min() # 开盘时间。
    df_with_prd['total_seconds'] = (df_with_prd["datetime"] - bg_time).dt.total_seconds()  # apply(lambda x: x.total_seconds())
    X = df_with_prd[['total_seconds']] # 此处的total seconds是 小节 开盘到现在过去了多少秒
    y = df_with_prd['plot_seconds']
    lr.fit(X, y)
    df_with_prd['predict_seconds'] = lr.predict(X)
    df_with_prd['predict_timedelta'] = pd.to_timedelta(df_with_prd['predict_seconds'], unit='second', errors='coerce')
    print(bg_time)
    '''
    fig, ax = plt.subplots(1,1, figsize=(20,18))
    ax.plot(df_with_prd.index,y,label='Actual')
    ax.plot(df_with_prd.index,df_with_prd['predict_seconds'], label='linear_regression')
    ax.set_title(f'第{gp_name}时间偏移线性回归')
    ax.legend()
    '''
    return (df_with_prd, lr, bg_time)


def get_time_offset(df_md, trade_hour_dict, f, date, exchange_id):
    # 这个函数主要有两个主要目的：
    # 1. 调用time_offset_lr函数计算时间差，训练线性回归模型，计算
    # 2. 画图查看线性回归得到的预测值和实际值之间的差别是否是稳定的，用差值做时间的偏移。
    strategy_name = df_md['Strategy'].value_counts().idxmax()  # 取切片数最多的策略名，以防行情数据不全
    df_temp_list = []
    lr_dict = dict() # 对每个小节分开建模，key：小节编号，value：该小节对应线性回归模型
    bg_time_dict = dict() # 每个小节的开盘时间。key：小节编号，value：该小节对应的开盘时间
    print(strategy_name)

    for gp in sorted(list(df_md['分组'].unique())): # 每个小节分开建模
        print(gp)
        df_temp_plot = df_md[df_md['分组'] == gp] # df_temp_plot: 每一个小节时间内产生的行情数据
        df_temp_plot, lr, bg_time = time_offset_lr(df_temp_plot, strategy_name, gp)  # 这边会只保留一条策略收取的行情文件
        # 至此，模型训练完成，且完成了时间差的预测，预测值保存在df_temp_plot的predict_seconds和predict_seconds_timedelta中
        df_temp_list.append(df_temp_plot)
        lr_dict[gp] = lr
        bg_time_dict[gp] = bg_time
        # fig, ax = plt.subplots(2, 1, figsize=(50, 40))
        # (df_temp_plot[['plot_seconds']] * 1000).hist(ax=ax[0])
        #
        # ax[0].set_title(f + '第 {} 交易时段-时间偏移分布'.format(gp))
        # ax[0].set_xlabel('ms')
        #
        # ax[1].plot(df_temp_plot.index, df_temp_plot['plot_seconds'], label='actual')
        # ax[1].plot(df_temp_plot.index, df_temp_plot['predict_seconds'], label='linear_regression')
        # ax[1].set_xlabel('时间')
        # ax[1].set_title(f + '第 {} 交易时段-时间偏移量ts图'.format(gp))
        # plt.legend()
        # fig_dir = ''.join([exchange_id, '_', '交易时段-时间偏移分布'])
        # if not os.path.exists(fig_dir):
        #     os.makedirs(fig_dir)
        # fig_parent_dir = os.path.join(os.getcwd(), fig_dir)
        # fig_son_dir = os.path.join(fig_parent_dir, ''.join([date, '_', '时间偏移分布']))
        # plot_name = ''.join([date, '_', f, '_', '第 {} 交易时段-时间偏移分布'.format(gp)])
        # save_path = generate_save_file_path(fig_son_dir, plot_name, '.png')
        # plt.savefig(save_path)
    df_md = pd.concat(df_temp_list, axis=0)
    df_md.sort_index(inplace=True)
    return (df_md, lr_dict, bg_time_dict)


def get_combine_datetime(date_str, time_obj):
    # 把日期和时间组合起来。
    date_obj = datetime.strptime(date_str, '%Y-%m-%d').date()
    datetime_obj = datetime.combine(date_obj, time_obj)
    return datetime_obj


def inclusive_adjust(start):
    """生成完整切片行情的时间戳，开始时间的处理，包含集合竞价行情切片晚9点早9点要包括，其他时间点开始的0分0秒不包括"""
    inclusive = 'both' if start == time(21, 0) or start == time(9, 0) else 'right'
    return inclusive


def resample_ticks(df, hours, trade_date_gp, exchange_id):
    """   
    Parameters
    ----------
    df : TYPE
        DESCRIPTION.
    hours : TYPE
        DESCRIPTION.
    trade_date_gp : TYPE
        DESCRIPTION.
    exchange_id : TYPE
        DESCRIPTION.

    Returns
    -------
    None.

    """

    resample_freq_dict = {'SHFE': '500ms', 'DCE': '250ms'}
    freq = resample_freq_dict.get(exchange_id, '500ms')
    df.index.name = 'datetime_md'
    df.reset_index(inplace=True)  # 原先datetime作为索引
    # 这段代码的意思：根据行情切片时间戳，生成对应的行情切片日期时间
    if hasattr(df, 'date'):
        del df['date']
    df['date'] = df['分组'].map(trade_date_gp)
    df['datetime_md'] = df.apply(lambda row: convert_exchange_time_to_datetime(row['date'], row['行情切片时间戳']),
                                 axis=1)

    df.drop_duplicates(subset=['datetime_md'], keep='first', inplace=True)
    df.set_index('datetime_md', inplace=True) # 把交易所的行情切片时间戳加上自然日的日期之后，再把这个设置为df的index
    df_list = []
    for start, end in hours:
        # start_为集合竞价的时间
        # 首先把集合竞价的数据包含在哪，然后进行resample
        # 确保夜盘呃早盘第一小节一进入交易时间段，就已经有集合竞价的数据作为md的第一行数据
        start_ = before_open_time_adjust(start)
        df_temp = df.between_time(start_, end)
        df_temp = df_temp.sort_index()
        df_temp = df_temp.resample(freq).pad() # .pad()的作用和.ffill()的作用一样
        df_temp = df_temp.between_time(start, end) # 在确保集合竞价的数据已经包含在第一行之后，去掉开盘前的行
        df_temp.dropna(subset=['Strategy'], inplace=True)
        date = df_temp['date'].unique()[0]
        bg = get_combine_datetime(date, start)
        ed = get_combine_datetime(date, end)
        # freq is either 500ms or 250ms depending on which exchange we are on
        # datetime_index 是每个小节从开盘的一刻到收盘的最后一刻，中间每间隔freq那么多毫秒的切片都包括了，这样进行ffill()的话，
        # 只要第一个切片有数据，那后面所有的切片都会有数据（虽然可能是拷贝第一个切片的数据）
        datetime_index = pd.date_range(start=bg, end=ed, freq=freq, inclusive=inclusive_adjust(start))
        print(date, bg, ed)
        df_temp_ = pd.DataFrame(index=datetime_index, columns=df_temp.columns)
        df_temp_.loc[df_temp.index, :] = df_temp
        df_temp_.sort_index(inplace=True)
        df_temp_ = df_temp_.ffill()  # 有可能小节开头多一个时间戳
        # 处理完该小节的数据之后存到一个列表中，处理完所有的之后，再进行concatenate
        df_list.append(df_temp_)
    df_resampled = pd.concat(df_list)
    df_resampled = df_resampled.ffill()
    df_resampled = df_resampled.drop(['time_md', 'time_log', 'log_md_time', 'predict_timedelta', 'plot_seconds_plus'],
                                     axis=1)
    df_resampled = df_resampled.dropna()
    return (df_resampled)


# def add_trade_time_offset(df_trade, hours, lr_dict, bg_time_dict):
#     df_trade.set_index('datetime', inplace=True)
#     df_trade, trade_hour_gp = add_trade_time_group(df_trade, hours)
#     df_trade['lr_model'] = df_trade['分组'].map(lr_dict)
#     df_trade['bg_time'] = df_trade['分组'].map(bg_time_dict)
#     df_trade['second_to_begin'] = (df_trade.index - df_trade['bg_time']).dt.total_seconds()
#     df_trade['second_pred'] = df_trade.apply(
#         lambda row: row['lr_model'].predict(np.array(row['second_to_begin']).reshape(1, 1)), axis=1)
#     df_trade['time_delta'] = df_trade['second_pred'].apply(lambda x: timedelta(seconds=x[0]))
#
#     df_trade['datetime_plus'] = df_trade.index - df_trade['time_delta']
#     return (df_trade)

def add_time_offset(df_right, hours, lr_dict, bg_time_dict, exchange_id):
    """
        对需要merge到行情数据的dataframe（df_right, 主要是成交回报数据）的一般操作:
            1、找到df_right的时间偏移量
            2、计算出偏移后的本地时间戳对应的行情切片时间戳
    """
    df_right.set_index('datetime', inplace=True) # 本地的timestamp转换为datetime obj（包含微秒）
    df_right, hour_gp = add_trade_time_group(df_right, hours)
    df_list = []
    for gp in lr_dict.keys():
        temp = df_right.query(f"分组=={gp}")
        if not temp.empty:
            temp['bg_time'] = bg_time_dict[gp]
            temp['second_to_begin'] = (temp.index - temp['bg_time']).dt.total_seconds() # 开盘以来经历了多少second
            temp['second_pred'] = lr_dict[gp].predict(temp['second_to_begin'].values[:, None]) # 预测时间差
            temp['time_delta'] = pd.to_timedelta(temp['second_pred'], unit='seconds', errors='coerce')
            temp['datetime_plus'] = temp.index - temp['time_delta'] # 用预测的时间差来修正成交时间的local timestamp
            temp = get_merge_index(temp, exchange_id) # 完成时间偏移的计算，并将偏移后的时间列命名为datetime_md
            df_list.append(temp)
        else:
            continue
    df_right = pd.concat(df_list)
    df_right.sort_values(by='datetime_plus', inplace=True)
    return df_right


def get_merge_index(temp, exchange_id):
    """
    df_right为需要merge到行情上的表，因为之前已经根据行情数据对本地时间戳和行情切片时间戳之间的关系建模；
    找出了本地时间戳和行情切片时间戳之间的关系,对本地时间戳进行偏移，得到datetime_plus，datetime_plus和对应的行情切片时间戳近似；
    生成晚一点的行情切片时间戳
    """
    # datetime_plus是修正之后的本地时间，尽可能与行情切片时间戳接近
    timedelta_dict = {'SHFE': 500000, 'DCE': 250000}
    time_delta = timedelta_dict.get(exchange_id, 500000)
    temp['microsecond'] = temp['datetime_plus'].dt.microsecond # 本地时间修正之后的毫秒部分
    # 将毫秒部分向上取整。以上期所而言，本地时间戳不够500ms的部分，直接修正为500ms，超过500ms的部分，修正为1s+0ms
    temp['ref_microsecond'] = np.ceil(temp['microsecond'] / time_delta) * time_delta
    # 由于ref_microsecond中的值可能会从毫秒进位到秒，所以需要将这些值转换为以秒为单位，并且转换为timedelta格式，
    # 以便对本地时间的毫秒部分进行修正
    temp['ref_second'] = pd.to_timedelta(temp['ref_microsecond'] / 1000000, unit='second', errors='coerce')
    # 去掉微秒部分，并且将格式构造为精确到微秒的时间
    temp['datetime_md'] = temp['datetime_plus'].dt.strftime('%Y-%m-%d %H:%M:%S.%f').str[:-6].astype('datetime64[ns]')
    # 此处修正成交数据的行情切片时间戳
    temp['datetime_md'] = temp['datetime_md'] + temp['ref_second']
    temp = temp.drop(['microsecond', 'ref_microsecond'], axis=1)
    # temp_des = (temp['datetime_md'] -temp['datetime_plus']).dt.total_seconds().describe()
    # print('时间差统计',temp_des)
    return temp


def modify_merge_index(df_right, df_resampled, exchange_id):
    """
    Parameters
    ----------
    df_right : TYPE
        df_trade
    df_resampled : TYPE
        resample 后的行情数据
    exchange_id : TYPE
        交易所id
    
    根据df_resampled数据对应的当前行情切片时间戳，和前一个行情切片时间戳，前前行情切片时间戳，后行情切片时间戳，和df_trade的前后行情切片时间戳进行比较，比较规则：
    如果df_trade的前/后行情切片时间戳 和df_resampled 的前行情切片时间戳和 行情切片时间戳一致，那么对应的行情切片准确
    如果不一致，df_trade的前/后行情切片时间戳 和df_resampled 的前前行情切片时间戳和前行情切片时间戳 比较是否一致，如果一致，则df_trade 的datetime_md需要往前移动500ms
    否则，往后移动 500ms
    Returns
    -------
    df_right : TYPE
        行情切片时间精准对齐的 df_trade

    """
    timedelta_dict = {'SHFE': 500000, 'DCE': 250000}
    timedelta_size = timedelta_dict.get(exchange_id, 500000)  # 如果是其他别的交易所默认 500ms一个切片
    df_resampled['前行情切片时间戳'] = df_resampled['行情切片时间戳'].shift()
    df_resampled['前前行情切片时间戳'] = df_resampled['前行情切片时间戳'].shift()
    df_resampled['后行情切片时间戳'] = df_resampled['行情切片时间戳'].shift(-1)
    df_sub = df_resampled[['前前行情切片时间戳', '前行情切片时间戳', '行情切片时间戳', '后行情切片时间戳']]
    # 成交数据df_right在add_time_offset处理之后加入了一列datetime_md，即基于本地时间戳修正后的行情切片时间戳
    df_right.set_index('datetime_md', inplace=True)
    # df_sub是全量md的子集，包含各种行情切片时间戳, 所以df_right.index是df_sub.index的子集
    df_sub_ = df_sub.loc[df_right.index, :] # df_sub_是df_sub和df_right在index相同的行的df_sub的值
    df_right[['前前行情切片时间戳_md', '前行情切片时间戳_md', '行情切片时间戳_md', '后行情切片时间戳_md']] = df_sub_

    col_mask = (df_right['前行情切片时间戳'] == df_right['前行情切片时间戳_md']) & (
                df_right['后行情切片时间戳'] == df_right['行情切片时间戳_md'])
    df_right['if_right'] = np.where(col_mask, 1, np.nan)
    df_right['move'] = 0

    move_back = (df_right['前行情切片时间戳'] == df_right['前前行情切片时间戳_md']) & (
                df_right['后行情切片时间戳'] == df_right['前行情切片时间戳_md'])
    move_forward = (df_right['前行情切片时间戳'] == df_right['行情切片时间戳_md']) & (
                df_right['后行情切片时间戳'] == df_right['后行情切片时间戳_md'])
    df_right.loc[(df_right['if_right'].isna()) & move_back, 'move'] = -1
    df_right.loc[(df_right['if_right'].isna()) & move_forward, 'move'] = 1
    df_right['move_timedelta'] = pd.to_timedelta(df_right['move'] * timedelta_size / 1000000, unit='second',
                                                 errors='coerce')
    df_right['datetime_md'] = df_right.index + df_right['move_timedelta']

    df_right['total_second'] = (df_right['datetime_md'] - df_right['datetime_plus']).dt.total_seconds()
    df_right_gp = df_right.groupby('分组')['total_second'].describe()
    print(df_right_gp)

    df_right.set_index('datetime_md', inplace=True)
    df_right = df_right.drop(
        ['前前行情切片时间戳_md', '前行情切片时间戳_md', '行情切片时间戳_md', '后行情切片时间戳_md', 'total_second'],
        axis=1)

    return df_right


# def get_merge_index_old(df_left, df_right):
#     """ 左表是收集的行情表，右表是需要merge的表"""
#     find_time_dict = dict()
#     insert_time_dict = dict()
#     if not df_right.empty:
#         df_right.set_index('datetime_plus', inplace=True)
#         if df_left.index.name != 'datetime_md' and hasattr(df_left, 'datetime_md'):
#             df_left.set_index('datetime_md', inplace=True)
#         for d in df_right.index:
#             try:
#                 # 把交易的本地时间戳merge到稍后的一个行情切片时间戳
#                 idxmin_dt = df_left[(df_left.index >= d)].index.min()  # df_left[(df_left.index<=d)].index.max()
#             except:
#                 print("行情收集有误")
#             if (idxmin_dt - d) > pd.Timedelta('500ms'):
#                 insert_time_dict[d] = d  # 在行情表添加询价的时间戳，行情数据ffill
#             else:
#                 find_time_dict[d] = idxmin_dt  # 找到每个交易timestamp 后一个最近的行情切片时间戳
#     return (find_time_dict, insert_time_dict)


def group_trade(df_trade, order_type=None, filter_ordersrc='闪电下单'):
    """对应同一个行情切片时间戳的交易数据groupby"""
    # order_type用来区分不同类型的单子，比如Delta One做市单，Delta One做市反手单等，如果需要筛选，则需要传入这个参数
    if not df_trade.empty:
        # 不要闪电下单的交易信息
        df_trade = df_trade[df_trade['ordersrc'] != filter_ordersrc]
        df_trade.reset_index(inplace=True)
        # df_trade['datetime_md'] = df_trade['datetime_plus'].map(find_time_dict)
        df_trade['Direction'] = df_trade['Direction'].astype(int)
        trade_map = {1: -1, 0: 1}
        df_trade['trade_direction'] = df_trade['Direction'].map(trade_map)
        df_trade['Volume_'] = df_trade['Volume'] * df_trade['trade_direction'] # 让volume带上成交的方向符号
        df_trade['trade_cost'] = df_trade['Volume_'] * df_trade['Price'] # 成交的“成本”
        df_trade = df_trade.query(f"ordersrc=='{order_type}'") if order_type else df_trade
        df_trade_ = df_trade.groupby('datetime_md').agg({'Volume_': 'sum', 'trade_cost': 'sum'})
        df_trade_['mean_trade_price'] = df_trade_['trade_cost'] / df_trade_['Volume_']
        # 添加交易状态
        df_trade['state'] = get_trade_state(df_trade, 'Volume_')
        df_trade_open = group_trade_state(df_trade, '开仓')
        df_trade_close = group_trade_state(df_trade, '平仓')
        return df_trade_, df_trade_open, df_trade_close
    else:
        print('No trade info!')
        df_trade_ = pd.DataFrame(columns=['Volume_', 'trade_cost', 'state', 'mean_trade_price', 'direction'])
        df_trade_.index.name = 'datetime_md'
        return df_trade_, df_trade_, df_trade_


def group_trade_state(df, state_type):
    if not hasattr(df, 'state'):
        df['state'] = get_trade_state(df, 'Volume_')
    # 经过get_trade_state处理之后的df含有state列，对应的取值为“开仓”，“平仓”
    df_trade_temp = df[df['state'] == state_type] # 对“开仓”的成交和“平仓”的成交分开处理
    # 对datetime_md进行groupby是因为相同的本地时间戳或非常接近的本地时间戳一般为同一笔单子的成交，所以它们应该要么都是买进，要么都是卖出
    # 所以可以groupby之后aggregate
    df_trade_temp = df_trade_temp.groupby('datetime_md').agg({'Volume_': 'sum', 'trade_cost': 'sum', 'state': 'first'})
    df_trade_temp['mean_trade_price'] = df_trade_temp['trade_cost'] / df_trade_temp['Volume_']
    df_trade_temp['direction'] = np.where(df_trade_temp['Volume_'] > 0, '买', np.nan)
    df_trade_temp['direction'] = np.where(df_trade_temp['Volume_'] < 0, '卖', df_trade_temp['direction'])
    df_trade_temp['direction'] = np.where(df_trade_temp['Volume_'] == 0, '平出', df_trade_temp['direction'])
    return df_trade_temp


def get_trade_state(df, trade_column):
    # 此处的开仓平仓不是交易所定义的开平仓，而是净头寸的增加和减少。净头寸的绝对值变大对应开仓，变小对应平仓
    position = 0  # 初始化头寸
    df['state'] = ''  # 添加一个新列用于标记开仓或平仓

    for index, trade in enumerate(df[trade_column]):
        if position == 0:
            # 当前头寸为零，下一笔交易为开仓
            df.at[index, 'state'] = '开仓'
        else:
            # 如果当前头寸和交易方向相反，则为平仓，否则为继续开仓
            if (position > 0 and trade < 0) or (position < 0 and trade > 0):
                df.at[index, 'state'] = '平仓'
            else:
                df.at[index, 'state'] = '开仓'

        position += trade  # 更新当前头寸

    return df['state'].values


'''
def group_order(df_order, find_time_dict_order):
    df_order.reset_index(inplace=True)
    df_order['datetime_md'] = df_order['datetime_plus'].map(find_time_dict_order)
    df_order = df_order[df_order['category']!='发送报单']
'''


def merge_df(df_left, df_right):
    df = pd.merge(df_left, df_right, left_index=True, right_index=True, how='outer')
    df.index.name = 'datetime_md'
    df.reset_index(inplace=True)
    df = df.drop_duplicates(subset=['datetime_md'], keep='first')
    df.set_index('datetime_md', inplace=True)
    df = df.sort_index()
    # df.drop_duplicates(inplace=True)
    return (df)


def stats_df(df, sizes):
    """市场数据和交易数据merge进行统计"""

    try:
        # volume_list = [col for col in df.columns if 'Volume_'in col ]
        # trade_cost_list = [col for col in df.columns if 'trade_cost'in col]
        df['in_tick_vol'] = df['市场成交量'].diff().fillna(0)
        df['mid_price'] = df[['市场ask1价', '市场bid1价']].mean(axis=1)
        # 用ffill()是因为实数加一个np.nan还是np.nan
        df['cum_volume'] = df['Volume_'].cumsum().ffill()
        df['cum_trade_cost'] = df['trade_cost'].cumsum().ffill() * sizes
        df['cum_market_value'] = df['cum_volume'] * df['mid_price'] * sizes
        df['p&l'] = (df['cum_market_value'] - df['cum_trade_cost']).fillna(0)

    except Exception as e:
        print("This is an error message with try and except statement in stats_df function:\n", e)
        df['in_tick_vol'] = df['市场成交量'].diff().fillna(0)
        df['mid_price'] = df[['市场ask1价', '市场bid1价']].mean(axis=1)
    return (df)


def generate_save_file_path(directory_name, df_save_name, file_type):
    """相对路径保存输出结果"""
    if not os.path.exists(directory_name):
        os.makedirs(directory_name)
    save_path = os.path.join(directory_name, ''.join([df_save_name, file_type]))
    return (save_path)


def plot_md_trade(df_md, df_trade_open, df_trade_close, row_heights=None):  # d, f, exchange_id, add_cols_list=None
    """
    df_md:包含想要画图列的全部信息，除了行情，成交回报外，其他想要可视化的列作为参数输入，根据列数增加子图
    这个函数设计改了：
    这个函数只画出基础的市场成交信息
    返回 fig 对象
    再写一个函数，以这个函数返回的fig对象为参数，在基础fig对象的基础上进行新增子图或者在原来的行情数据子图上添加新的信息
    如果交易数据非空，那就画5个子图
    如果交易数据为空，只画一个行情数据的图
    """
    # row_num = 5 + len(add_cols_list) if  add_cols_list!=None else 5
    # specs = [[{"rowspan": 2}], [None], [{}],[{}],[{}]] if  add_cols_list==None else [[{"rowspan": 2}], [None], [{}],[{}],[{}]].extend([[{}]]*len(add_cols_list))

    try:
        row_num = 5
        specs = [[{"rowspan": 2}], [None], [{}], [{}], [{}]]
        fig = make_subplots(rows=row_num, cols=1, shared_xaxes=True, vertical_spacing=0.02, specs=specs,
                            row_heights=row_heights)
        # 第一个子图,占两个子图行
        fig.add_trace(go.Scatter(
            x=df_md.index,
            y=df_md['市场bid1价'],
            mode='lines',
            name='bid_price_1'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=df_md.index,
            y=df_md['市场ask1价'],
            mode='lines',
            name='ask_price_1'
        ), row=1, col=1)

        # 根据trade_time绘制买卖标记
        # 先标记开仓
        fig.add_trace(go.Scatter(
            x=df_trade_open[df_trade_open['direction'] == '买'].index,
            y=df_trade_open[df_trade_open['direction'] == '买']['mean_trade_price'],
            mode='markers+text',  # 加上 'text' 模式来显示标签
            marker=dict(
                symbol='triangle-up',
                size=15,  # 更大的买标记
                color='Green'
            ),
            text=df_trade_open[df_trade_open['direction'] == '买']['Volume_'],  # 显示 trade_volume 的值
            textposition='top center',  # 标签的位置
            name='Buy'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=df_trade_open[df_trade_open['direction'] == '卖'].index,
            y=df_trade_open[df_trade_open['direction'] == '卖']['mean_trade_price'],
            mode='markers+text',  # 加上 'text' 模式来显示标签
            marker=dict(
                symbol='triangle-down',
                size=15,  # 更大的卖标记
                color='Red'
            ),
            text=df_trade_open[df_trade_open['direction'] == '卖']['Volume_'],  # 显示 trade_volume 的值
            textposition='bottom center',  # 标签的位置
            name='Sell'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=df_trade_open[df_trade_open['direction'] == '平出'].index,
            y=df_trade_open[df_trade_open['direction'] == '平出']['mean_trade_price'],
            mode='markers+text',  # 加上 'text' 模式来显示标签
            marker=dict(
                symbol='triangle-down',
                size=15,  # 更大的卖标记
                color='Yellow'
            ),
            text=df_trade_open[df_trade_open['direction'] == '平出']['Volume_'],  # 显示 trade_volume 的值
            textposition='bottom center',  # 标签的位置
            name='Sell&Buy'
        ), row=1, col=1)

        # 标记平仓
        fig.add_trace(go.Scatter(
            x=df_trade_close[df_trade_close['direction'] == '买'].index,
            y=df_trade_close[df_trade_close['direction'] == '买']['mean_trade_price'],
            mode='markers+text',  # 加上 'text' 模式来显示标签
            marker=dict(
                symbol='triangle-up',
                size=15,  # 更大的买标记
                color='Green'
            ),
            text=df_trade_close[df_trade_close['direction'] == '买']['Volume_']  # 显示 trade_volume 的值
            , textposition='top center'  # 标签的位置
            , name='Buy'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=df_trade_close[df_trade_close['direction'] == '卖'].index,
            y=df_trade_close[df_trade_close['direction'] == '卖']['mean_trade_price'],
            mode='markers+text',  # 加上 'text' 模式来显示标签
            marker=dict(
                symbol='triangle-down',
                size=15,  # 更大的卖标记
                color='Red'
            ),
            text=df_trade_close[df_trade_close['direction'] == '卖']['Volume_']
            # 显示 trade_volume 的值
            , textposition='bottom center'  # 标签的位置
            , name='Sell'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=df_trade_close[df_trade_close['direction'] == '平出'].index,
            y=df_trade_close[df_trade_close['direction'] == '平出']['mean_trade_price'],
            mode='markers+text',  # 加上 'text' 模式来显示标签
            marker=dict(
                symbol='triangle-down',
                size=15,  # 更大的卖标记
                color='Yellow'
            ),
            text=df_trade_close[df_trade_close['direction'] == '平出']['Volume_']  # 显示 trade_volume 的值
            , textposition='bottom center'  # 标签的位置
            , name='Buy&Sell'
        ), row=1, col=1)

        # 第二个子图 累计持仓量
        # 第三个子图 累计持仓盈亏
        # 根据品种调整子图的位置
        instrumentid = df_md['instrumentid'].unique()[0]
        vol_num, pl_num = (3, 5) if get_underlying(instrumentid) not in ['j', 'jm'] else (5, 3)

        fig.add_trace(go.Bar(
            x=df_md.index,
            y=df_md['Volume_'],
            marker_color='rgb(15, 83, 109)',
            name='成交量'), row=vol_num, col=1)

        fig.add_trace(go.Scatter(
            x=df_md.index,
            y=df_md['cum_volume'],
            mode='lines',
            name='累计成交量'), row=vol_num, col=1)

        fig.add_trace(go.Bar(
            x=df_md.index,
            y=df_md['in_tick_vol'],
            marker_color='rgb(15, 83, 109)',
            name='In_Tick_Vol'), row=4, col=1)

        fig.update_yaxes(dtick=5, tickfont=dict(size=5), row=4, col=1)

        fig.add_trace(go.Scatter(
            x=df_md.index,
            y=df_md['p&l'],
            mode='lines',
            name='累计持仓盈亏'), row=pl_num, col=1)
        fig.update_yaxes(dtick=500, tickfont=dict(size=5), row=pl_num, col=1)

        # 设置x轴的格式

    except:
        print('没有交易数据')
        row_num = 2
        specs = [[{"rowspan": 2}], [None]]
        fig = make_subplots(rows=row_num, cols=1, shared_xaxes=True, vertical_spacing=0.02, specs=specs,
                            row_heights=row_heights)
        # 第一个子图,占两个子图行
        fig.add_trace(go.Scatter(
            x=df_md.index,
            y=df_md['市场bid1价'],
            mode='lines',
            name='bid_price_1'
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=df_md.index,
            y=df_md['市场ask1价'],
            mode='lines',
            name='ask_price_1'
        ), row=1, col=1)

    finally:
        fig.update_xaxes(
            tickformat='%H:%M:%S.%f',
            showgrid=True,
            gridcolor='LightPink',
            gridwidth=0.5
        )
        fig.update_layout(height=300 * row_num, width=2000, bargap=0.1)
        # 保存图片写在函数外，防止update_figure

        fig.show()
        return fig


if __name__ == "__main__":
    # 1、获取参数，指定开始日期，结束日期，交易所和期货品种 目的获取指定交易所开始日期和结束日期之间的期货数据
    exchange_id, future_list, date_list, strategy_num_list = get_config_future('plot_config.yaml')

    # 所有qwin数据放到 D:\workspace\FutureData\qwin_level5_tick\SHFE 这个文件路径下分各交易所存储
    base_dir = os.path.normpath(os.path.join(os.getcwd(), '../../../', 'FutureData', 'qwin_level5_tick',
                                             exchange_id))  # r"D:\workspace\FutureData\qwin_level5_tick\SHFE"
    mistake_list = []
    df_stats_timeoffset = pd.DataFrame()
    save_dir = ''.join([exchange_id, "_", "行情交易盈亏统计"])  # 保存html文件的文件夹
    for date in date_list:
        directory = os.path.join(base_dir,
                                 f'{exchange_id}_{date}')  # "D:/workspace/projects/mm/inqury/CZCE_20231019"   替换为你的文件夹路径
        print(directory)
        all_files = list_all_files(directory)
        df_temp = pd.DataFrame()
        df_trade_period = pd.DataFrame()
        # 各合约对应的策略名称
        future_strategy_num_dict = {k: ''.join(['(', v, ')']) for k, v in
                                    zip(future_list, strategy_num_list)} if strategy_num_list else dict.fromkeys(
            future_list, None)
        for f in future_list:
            print(f)
            # 1.1 获取市场数据和交易数据的文件列表，读取市场数据和交易数据
            strategy_num_ = future_strategy_num_dict.get(f, None)  # 如果期货合约没有对应交易策略编号，则默认策略号默认为None
            file_md_, file_trade_, file_order_ = get_file_list(all_files, f, strategy_num_)
            try:
                df_md = read_md_file(file_md_)
                print('original shape', df_md.shape)
                df_trade = read_trade_file(file_trade_)

                hours = get_trade_hours(f)

                # 2.处理市场数据
                # 2.1 根据获取的交易时间，对市场数据增加交易时间段的组别

                df_md, md_hour_gp = add_trade_time_group(df_md, hours)  # 第二个返回值是交易时段对应的组别，以字典形式存储
                trade_date_gp = get_trade_date_group(df_md)
                # 2.2 添加进行时间差计算所需要的列
                df_md = add_cols_to_md(df_md)

                # 2.3 分交易时间段计算logtime和交易所行情切片时间戳的时间差异，以字典形式存储
                # 这部分逻辑改掉了，因为发现时间差的时间序列呈线性，用的是本地时间和时间差进行回归，返回各交易时间段的线性模型以字典形式存储
                # 并且返回每个交易时间段的起始本地时间，以字典形式存储
                df_md, lr_dict, bg_time_dict = get_time_offset(df_md, md_hour_gp, f, date, exchange_id)

                # 画一下进行正确偏移后的时间差
                df_md['plot_seconds_plus'] = (df_md['datetime'] - df_md['predict_timedelta'] - df_md.index).apply(
                    convert_plot_seconds_fun)
                df_md['plot_seconds_plus'].hist()
                ax = plt.gca()
                ax.set_title(f'{f} 偏移后的时间差直方图')

                # 2.5 resample市场数据
                df_resampled = resample_ticks(df_md, hours, trade_date_gp, exchange_id)
                print('resampled shape {}'.format(df_resampled.shape))

                # 处理报单数据 df_order, 把报单放在后一个行情切片上
                """
                df_order = read_order_file(file_order_)
                df_order =  add_time_offset(df_order, hours, lr_dict, bg_time_dict)
                
                #find_time_dict_order, insert_time_dict_order = get_merge_index(df_resampled, df_order)
                print('order origin shape{}'.format(df_order.shape))
                """
                """怎么把order信息merge到行情上没想好，order,logtime对应的行情切片时间戳已经做完"""
                # df_order = df_order[df_order['category'].isin(['报单确认','撤单确认'])]

                if not df_trade.empty:
                    # 3.处理交易数据
                    # 3.1对交易数据本地时间戳进行偏移
                    print('origin trade shape :{}'.format(df_trade.shape))
                    df_trade = add_time_offset(df_trade, hours, lr_dict, bg_time_dict, exchange_id)
                    df_trade = modify_merge_index(df_trade, df_resampled, exchange_id)

                    # 3.2找交易数据对应的最近的一个行情切片时间戳，并对对应相同行情切片时间戳的交易数据groupby

                    df_trade_, df_trade_open, df_trade_close = group_trade(df_trade)
                    # df_trade_list = [df_trade_open, df_trade_close]

                    # 3.3将交易数据merge到市场数据，并进行统计
                    sizes = get_trade_sizes(f)
                    df_total = merge_df(df_resampled, df_trade_)

                    # df_total = pd.merge(df_resampled, df_trade_open, left_index=True, right_index=True, suffixes=('','_open'), how='outer')
                    # df_total = pd.merge(df_total, df_trade_open_continue,left_index=True, right_index=True, suffixes=('','_continue_open'), how='outer')
                    # df_total = pd.merge(df_total,df_trade_close, left_index=True, right_index=True, suffixes=('','_close'), how='outer')

                    df_total = stats_df(df_total, sizes)
                    temp_fig = plot_md_trade(df_total, df_trade_open, df_trade_close)  # , date, f, exchange_id
                    # 保存图像

                    print(date + '_' + f + strategy_num_ + ' 最终盈亏 {}'.format(df_total['p&l'][-1]))
                else:
                    df_total = stats_df(df_resampled, None)
                    temp_fig = plot_md_trade(df_total, None, None)
                # 保存图像
                temp_fig_title = ''.join([date, '_', f, '_', '行情交易盈亏统计'])
                save_path = generate_save_file_path(save_dir, temp_fig_title, '.html')
                temp_fig.update_layout(title_text=temp_fig_title)
                temp_fig.write_html(save_path)
                df_stats = df_resampled.groupby(['分组'])['plot_seconds'].describe()
                df_stats['Future_contract'] = f
                df_temp = df_temp.append(df_stats)
            except Exception as e:
                print(e)
                continue

        df_temp.insert(0, 'Date', date)
        stats_dir = ''.join([exchange_id, '_', '交易所时间偏移统计'])
        stats_save_name = ''.join([date, '_', '时间偏移统计'])
        stats_save_path = generate_save_file_path(stats_dir, stats_save_name, '.csv')
        df_temp.to_csv(stats_save_path)

        df_stats_timeoffset = df_stats_timeoffset.append(df_temp)
