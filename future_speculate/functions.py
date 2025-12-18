# -*- coding: utf-8 -*-
"""
Created on Tue Nov 21 13:57:04 2023

@author: admin
"""
import os
import re
import yaml
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager

from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from datetime import datetime, time, timedelta

warnings.filterwarnings('ignore')

# 针对macOS和Windows设置不同的字体
def is_font_available(font_name):
    available_fonts = set(f.name for f in font_manager.fontManager.ttflist)
    return font_name in available_fonts

def setting_font():
    plt.rcParams['axes.unicode_minus'] = False
    font_name = 'SimHei'
    if is_font_available(font_name):
        plt.rcParams['font.sans-serif'] = 'SimHei'
    else:
        plt.rcParams['font.family'] = ['Heiti TC']

setting_font()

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

    (time(9, 0), time(10, 15)),
    (time(10, 30), time(11, 30)),
    (time(13, 30), time(15, 0))
]

convert_plot_seconds_fun = lambda x: x.total_seconds()


def get_date_list(start: str, end: str):
    date_list = pd.date_range(start, end, freq='B')
    date_list = [datetime.strftime(date, '%Y%m%d') for date in date_list]
    return (date_list)


def get_config_future(yaml_file):
    with open(yaml_file, 'r') as f:
        context = yaml.safe_load(f)
    start_d = str(context['start_date'])
    end_d = str(context['end_date'])
    future_list = context['future_list'].split(' ')
    exchange_id = context['exchange_id']
    strategy_num_list = context['strategy_num'].split(' ') if context['strategy_num'] else []
    date_list = get_date_list(start_d, end_d)
    return (exchange_id, future_list, date_list, strategy_num_list)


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
    if get_underlying(symbol) in ['c', 'ru', 'm', 'j', 'jm', 'oi', 'sr']:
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


def get_trade_size(symbol):
    trade_size = 0
    if get_underlying(symbol) in ['c', 'OI', 'SR', 'ru']:
        trade_size = 10
    elif get_underlying(symbol) in ['PK']:
        trade_size = 5
    elif get_underlying(symbol) in ['jm']:
        trade_size = 60
    elif get_underlying(symbol) in ['j']:
        trade_size = 100
    else:
        print('underlying not found, pls check')
    return trade_size


def adjust_time(original_time, time_delta):
    """
    Adjusts a datetime.time object by a timedelta.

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


def before_open_time_adjust(start, time_delta=timedelta(minutes=-1)):
    start = adjust_time(start, time_delta) if start == time(21, 0) or start == time(9, 0) else start
    return (start)


def convert_exchange_time(exchange_time_str):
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
    date_str, time_parts = logtime_str.split(' ')
    hours, minutes, seconds_and_ms_us = time_parts.split(':')
    seconds, ms, us = seconds_and_ms_us.split('.')
    milliseconds = ms[:-2]
    microseconds = us[:-2]
    formatted_time_str = f"{hours}:{minutes}:{seconds}.{milliseconds}{microseconds}"
    return datetime.strptime(formatted_time_str, "%H:%M:%S.%f")


def convert_exchange_time_to_datetime(date_str, exchange_time_str):
    exchange_time_str = str(exchange_time_str).split('.')[0]
    hours, minutes, seconds, ms = exchange_time_str[:2], exchange_time_str[2:4], exchange_time_str[
                                                                                 4:6], exchange_time_str[6:]
    ms = ms.zfill(3)
    formatted_time_str = f"{date_str} {hours}:{minutes}:{seconds}.{ms}"
    try:
        return (datetime.strptime(formatted_time_str, "%Y-%m-%d %H:%M:%S.%f"))
    except:
        print(exchange_time_str, hours, minutes, seconds, ms)


def convert_logtime_to_datetime(logtime_str):
    date_str, time_parts = logtime_str.split(' ')
    hours, minutes, seconds_and_ms_us = time_parts.split(':')
    seconds, ms, us = seconds_and_ms_us.split('.')
    milliseconds = ms[:-2]
    microseconds = us[:-2]
    # Reformatting string to fit Python's datetime parsing
    formatted_time_str = f"{date_str} {hours}:{minutes}:{seconds}.{milliseconds}{microseconds}"
    return datetime.strptime(formatted_time_str, "%Y-%m-%d %H:%M:%S.%f")


def list_all_files(directory):
    file_list = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            file_list.append(os.path.join(root, file))
    return (file_list)


def get_md_and_trade_file(all_files, want_future, strategy_num):
    """根据qwinlog解析的文件夹下，找指定期货合约市场数据和交易数据的文件"""
    file_md_pattern = want_future + '_md.csv'
    file_md = [file for file in all_files if file.endswith(file_md_pattern)]
    if not file_md:
        file_md = [file for file in all_files if (want_future in file) and file.endswith('md.csv')]
    file_trade_end_pattern = 'OnRtnTrade.csv'
    file_trade = [file for file in all_files if (want_future in file) and (file.endswith(file_trade_end_pattern))]
    file_trade = [file for file in file_trade if strategy_num in file] if strategy_num else []
    return (file_md, file_trade)


def read_trade_file(trade_file_list):
    dflist = []
    if trade_file_list:
        for file in trade_file_list:
            df1 = pd.read_csv(file, error_bad_lines=False, warn_bad_lines=True)
            dflist.append(df1)
        df = pd.concat(dflist)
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
    dflist = []
    data_types = {'行情切片时间戳': str}
    if md_file_list:
        for file in md_file_list:
            df1 = pd.read_csv(file, error_bad_lines=False, warn_bad_lines=True, dtype=data_types)
            dflist.append(df1)
        df = pd.concat(dflist)
        df['行情切片时间戳'] = df['行情切片时间戳'].str.zfill(9)
        df = df.sort_values(by=['timestamp'])
        df['datetime'] = df['timestamp'].apply(convert_logtime_to_datetime)
        df['time_md'] = df['行情切片时间戳'].apply(convert_exchange_time)
        df.reset_index(drop=True, inplace=True)
        df.set_index('time_md', inplace=True)
    else:
        print('没有该期货合约的市场数据')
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


def add_trade_time_group(df_md, hours):
    """根据交易时间段增加一列分组，同时过滤非交易时段的数据"""
    dflist = []
    group_id = 0
    trade_hour_dict = dict()
    new_hours_list = []
    for start, end in hours:
        start = before_open_time_adjust(
            start)  # adjust_time(start, timedelta(minutes=-1)) if start == time(21,0) or start == time(9,0) else start
        # print(start, end)
        group_id += 1
        temp_df = df_md.between_time(start, end)
        temp_df['分组'] = group_id
        trade_hour_dict[group_id] = (start, end)
        dflist.append(temp_df)
        # new_hours_list.append([start, end])
    df_md_temp = pd.concat(dflist)
    return (df_md_temp, trade_hour_dict)


def get_trade_date_group(df_md):
    df_md['date'] = df_md['timestamp'].str[:10]
    df_md_gp = df_md.groupby(['分组']).agg({'date': get_mode})
    trade_date_dict = df_md_gp.to_dict()['date']
    return (trade_date_dict)


def get_mode(series):
    return (series.mode().iloc[0])


def time_offset_lr(df_temp_plot, strategy_name, gp_name):
    """
    Parameters
    ----------
    df_temp_plot : DataFrame
        选取的一个交易时段的行情数据，多条策略对应同一个行情切片，只选取一条策略收取的行情切片

    Returns
    -------
    df和回归的模型参数

    """
    lr = LinearRegression()
    dff = df_temp_plot.query(f"Strategy=='{strategy_name}'")
    dff = dff.sort_values(by=['timestamp'])
    bg_time = dff['datetime'].min()
    dff['total_seconds'] = (dff.datetime - bg_time).dt.total_seconds()
    X = dff[['total_seconds']]
    y = dff['plot_seconds']
    lr.fit(X, y)
    dff['predict_seconds'] = lr.predict(X)
    dff['predict_timedelta'] = pd.to_timedelta(dff['predict_seconds'], unit='seconds',
                                               errors='coerce')  # dff['predict_seconds'].apply(lambda x:timedelta(seconds=x))
    print(bg_time)
    '''
    fig, ax = plt.subplots(1,1, figsize=(20,18))
    ax.plot(dff.index,y,label='Actual')
    ax.plot(dff.index,dff['predict_seconds'], label='linear_regression')
    ax.set_title(f'第{gp_name}时间偏移线性回归')
    ax.legend()
    '''
    return (dff, lr, bg_time)


def get_time_offset(df_md, trade_hour_dict, f, date, exchange_id):
    """要先剔除异常值不然时间差算不准"""

    strategy_name = df_md['Strategy'].value_counts().idxmax()  # 取切片数最多的策略名，以防行情数据不全
    df_temp_list = []
    lr_dict = dict()
    bg_time_dict = dict()
    print(strategy_name)
    for gp in sorted(list(df_md['分组'].unique())):
        print(gp)
        df_temp_plot = df_md[df_md['分组'] == gp]
        df_temp_plot, lr, bg_time = time_offset_lr(df_temp_plot, strategy_name, gp)  # 这边会只保留一条策略收取的行情文件
        df_temp_list.append(df_temp_plot)
        lr_dict[gp] = lr
        bg_time_dict[gp] = bg_time
        fig, ax = plt.subplots(2, 1, figsize=(50, 40))
        (df_temp_plot[['plot_seconds']] * 1000).hist(ax=ax[0])

        ax[0].set_title(f + '第 {} 交易时段-时间偏移分布'.format(gp))
        ax[0].set_xlabel('ms')

        ax[1].plot(df_temp_plot.index, df_temp_plot['plot_seconds'])
        ax[1].plot(df_temp_plot.index, df_temp_plot['predict_seconds'])
        ax[1].set_xlabel('时间')
        ax[1].set_title(f + '第 {} 交易时段-时间偏移量ts图'.format(gp))

        fig_dir = ''.join([exchange_id, '_', '交易时段-时间偏移分布'])
        if not os.path.exists(fig_dir):
            os.makedirs(fig_dir)
        fig_parent_dir = os.path.join(os.getcwd(), fig_dir)
        fig_son_dir = os.path.join(fig_parent_dir, ''.join([date, '_', '时间偏移分布']))
        plot_name = ''.join([date, '_', f, '_', '第 {} 交易时段-时间偏移分布'.format(gp)])
        save_path = generate_save_file_path(fig_son_dir, plot_name, '.png')
        plt.savefig(save_path)
    df_md = pd.concat(df_temp_list, axis=0)
    df_md.sort_index(inplace=True)
    return (df_md, lr_dict, bg_time_dict)


def get_trade_merge_index_old(df_left, df_right):
    """ 左表是收集的行情表，右表是需要merge的表"""
    find_time_dict = dict()
    insert_time_dict = dict()
    if not df_right.empty:
        df_right.set_index('datetime_plus', inplace=True)
        if df_left.index.name != 'datetime_md' and hasattr(df_left, 'datetime_md'):
            df_left.set_index('datetime_md', inplace=True)
        for d in df_right.index:
            try:
                # 把交易的本地时间戳merge到稍后的一个行情切片时间戳
                idxmin_dt = df_left[(df_left.index >= d)].index.min()  # df_left[(df_left.index<=d)].index.max()
            except:
                print("行情收集有误")
            if (idxmin_dt - d) > pd.Timedelta('500ms'):
                insert_time_dict[d] = d  # 在行情表添加询价的时间戳，行情数据ffill
            else:
                find_time_dict[d] = idxmin_dt  # 找到每个交易timestamp 后一个最近的行情切片时间戳
    return (find_time_dict, insert_time_dict)


def group_trade(df_trade, order_type=None, filter_ordersrc='闪电下单'):
    """对应同一个行情切片时间戳的交易数据groupby"""
    if not df_trade.empty:
        # 不要闪电下单的交易信息
        df_trade = df_trade[df_trade['ordersrc'] != filter_ordersrc]
        df_trade.reset_index(inplace=True)
        # df_trade['datetime_md'] = df_trade['datetime_plus'].map(find_time_dict)
        df_trade['Direction'] = df_trade['Direction'].astype(int)
        trade_map = {1: -1, 0: 1}
        df_trade['trade_direction'] = df_trade['Direction'].map(trade_map)
        df_trade['Volume_'] = df_trade['Volume'] * df_trade['trade_direction']
        df_trade['trade_cost'] = df_trade['Volume_'] * df_trade['Price']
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
    df_trade_temp = df[df['state'] == state_type]
    df_trade_temp = df_trade_temp.groupby('datetime_md').agg({'Volume_': 'sum', 'trade_cost': 'sum', 'state': 'first'})
    df_trade_temp['mean_trade_price'] = df_trade_temp['trade_cost'] / df_trade_temp['Volume_']
    df_trade_temp['direction'] = np.where(df_trade_temp['Volume_'] > 0, '买', np.nan)
    df_trade_temp['direction'] = np.where(df_trade_temp['Volume_'] < 0, '卖', df_trade_temp['direction'])
    df_trade_temp['direction'] = np.where(df_trade_temp['Volume_'] == 0, '平出', df_trade_temp['direction'])
    return df_trade_temp


def get_trade_state(df, trade_column):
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


def add_trade_time_offset(df_trade, hours, lr_dict, bg_time_dict):
    df_trade.set_index('datetime', inplace=True)
    df_trade, trade_hour_gp = add_trade_time_group(df_trade, hours)
    df_trade['lr_model'] = df_trade['分组'].map(lr_dict)
    df_trade['bg_time'] = df_trade['分组'].map(bg_time_dict)
    df_trade['second_to_begin'] = (
            df_trade.index - df_trade['bg_time']).dt.total_seconds()  # apply(convert_plot_seconds_fun)
    df_trade['second_pred'] = df_trade.apply(
        lambda row: row['lr_model'].predict(np.array(row['second_to_begin']).reshape(1, 1)), axis=1)
    df_trade['time_delta'] = df_trade['second_pred'].apply(lambda x: timedelta(seconds=x[0]))
    df_trade['datetime_plus'] = df_trade.index - df_trade['time_delta']
    return (df_trade)


def add_trade_period(df_trade_):
    df_trade_['cum_vol'] = df_trade_['Volume_'].cumsum()
    df_trade_['cum_vol_bf'] = df_trade_['cum_vol'].shift().fillna(0)
    df_trade_['开始新组'] = (df_trade_['cum_vol_bf'] == 0) & (df_trade_['cum_vol'] != 0)
    df_trade_['组号'] = df_trade_['开始新组'].cumsum()
    df_trade_['组号'] = df_trade_['组号'].mask((df_trade_['cum_vol_bf'] == 0) & (df_trade_['cum_vol'] == 0), np.nan)
    df_trade_.drop(['开始新组', 'cum_vol_bf'], axis=1, inplace=True)
    return (df_trade_)


def add_cols_to_md(df_md, thresh_second=30):
    # 本地和行情切片时间差异超过30s 的剔除
    df_md['time_md'] = df_md['行情切片时间戳'].apply(convert_exchange_time)
    df_md['time_log'] = df_md['timestamp'].apply(convert_logtime)
    df_md['log_md_time'] = df_md['time_log'] - df_md['time_md']
    df_md['plot_seconds'] = (df_md['log_md_time']).dt.total_seconds()
    df_md = df_md[df_md['plot_seconds'].abs() <= thresh_second]
    df_md.sort_index(inplace=True)
    return (df_md)


def get_combine_datetime(date_str, time_obj):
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
    df : pd.DataFrame
        行情数据
    hours : list
        交易时间列表
    trade_date_gp : dict
        {交易时间段标记的组别 ：对应自然日期}
    exchange_id : str
    Returns
    -------
    resample 后的市场数据   这个逻辑需要再完善，确保形成完整的行情切片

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
    df.set_index('datetime_md', inplace=True)
    df_list = []
    for start, end in hours:
        try:
            start_ = before_open_time_adjust(start)
            # adjust_time(start, timedelta(minutes=-1)) if start == time(21,0) or start == time(9,0) else start
            df_temp = df.between_time(start_, end)
            df_temp = df_temp.sort_index()
            df_temp = df_temp.resample(freq).ffill()
            df_temp = df_temp.between_time(start, end)
            df_temp.dropna(subset=['Strategy'], inplace=True)
            date = df_temp['date'].unique()[0]
            bg = get_combine_datetime(date, start)
            ed = get_combine_datetime(date, end)
            datetime_index = pd.date_range(start=bg, end=ed, freq=freq, inclusive=inclusive_adjust(start))
            print(date, bg, ed)
            df_temp_ = pd.DataFrame(index=datetime_index, columns=df_temp.columns)
            df_temp_.loc[df_temp.index, :] = df_temp
            df_temp_.sort_index(inplace=True)
            df_temp_ = df_temp_.ffill()  # 有可能小节开头多一个时间戳,如果没有集中竞价数据，不活跃合约会缺数据，怎么进行数据填充

            df_list.append(df_temp_)
        except Exception as e:
            # 出现exception的原因可能是某个交易时间段没有行情数据
            print('there is something wrong:', '\n', e, '\n', df_temp)
            continue
    df_resampled = pd.concat(df_list)
    df_resampled = df_resampled.ffill()  # 行情没有变动的用前面的行情切片去向前填充
    df_resampled = df_resampled.drop(['time_md', 'time_log', 'log_md_time', 'predict_timedelta'], axis=1)
    df_resampled = df_resampled.dropna()
    return (df_resampled)


def add_time_offset(df_right, hours, lr_dict, bg_time_dict, exchange_id):
    """
        对需要merge到行情数据的dataframe（df_right）的一般操作:
            1、找到df_right的时间偏移量
            2、计算出偏移后的本地时间戳对应的行情切片时间戳
    """
    df_right.set_index('datetime', inplace=True)
    df_right, hour_gp = add_trade_time_group(df_right, hours)
    df_list = []
    for gp in lr_dict.keys():
        temp = df_right.query(f"分组=={gp}")
        if not temp.empty:
            temp['bg_time'] = bg_time_dict[gp]
            temp['second_to_begin'] = (temp.index - temp['bg_time']).dt.total_seconds()
            temp['second_pred'] = lr_dict[gp].predict(temp['second_to_begin'].values.reshape(-1, 1))
            temp['time_delta'] = pd.to_timedelta(temp['second_pred'], unit='seconds', errors='coerce')
            temp['datetime_plus'] = temp.index - temp['time_delta']
            temp = get_merge_index(temp, exchange_id)
            df_list.append(temp)
    df_right = pd.concat(df_list)
    df_right.sort_values(by='datetime_plus', inplace=True)
    return (df_right)


# def add_trade_time_offset2(df_trade, hours, df_md):
def get_merge_index(temp, exchange_id):
    """
    df_right为需要merge到行情上的表，因为之前已经根据行情数据对本地时间戳和行情切片时间戳之间的关系建模；
    找出了本地时间戳和行情切片时间戳之间的关系,对本地时间戳进行偏移，得到datetime_plus，datetime_plus和对应的行情切片时间戳近似；
    生成晚一点的行情切片时间戳
    """
    timedelta_dict = {'SHFE': 500000, 'DCE': 250000}
    time_delta = timedelta_dict.get(exchange_id, 500000)  # 不是上期所和大商所，默认每隔500ms
    temp['microsecond'] = temp['datetime_plus'].dt.microsecond
    temp['ref_microsecond'] = np.ceil(temp['microsecond'] / time_delta) * time_delta
    temp['ref_second'] = pd.to_timedelta(temp['ref_microsecond'] / 1000000, unit='second', errors='coerce')

    # temp['ref_microsecond_delta'] = pd.to_timedelta(temp['ref_microsecond']-temp['ref_reminder'], unit='us',errors='coerce')
    temp['datetime_md'] = temp['datetime_plus'].dt.strftime('%Y-%m-%d %H:%M:%S.%f').str[:-6].astype('datetime64[ns]')
    temp['datetime_md'] = temp['datetime_md'] + temp['ref_second']
    temp = temp.drop(['microsecond', 'ref_microsecond'], axis=1)
    temp_des = (temp['datetime_md'] - temp['datetime_plus']).dt.total_seconds().describe()
    # print('时间差统计',temp_des)

    return (temp)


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
    如果不一致，df_trade的前/后行情切片时间戳  和df_resampled 的前前行情切片时间戳和前行情切片时间戳 比较是否一致，如果一致，则df_trade 的datetime_md需要往前移动500ms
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

    df_right.set_index('datetime_md', inplace=True)
    df_sub_ = df_sub.loc[df_right.index, :]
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


def merge_df_trade(df_left, df_right, want_future, if_add_period):
    df = pd.merge(df_left, df_right, left_index=True, right_index=True, how='outer')
    df.index.name = 'datetime_md'
    df.reset_index(inplace=True)
    df = df.drop_duplicates(subset=['datetime_md'], keep='first')
    df.set_index('datetime_md', inplace=True)
    df = df.sort_index()
    # df.drop_duplicates(inplace=True)
    return (stats_df(df, want_future, if_add_period))


def merge_df(df_left, df_right):
    df = pd.merge(df_left, df_right, left_index=True, right_index=True, how='outer')
    df.index.name = 'datetime_md'
    df.reset_index(inplace=True)
    df = df.drop_duplicates(subset=['datetime_md'], keep='first')
    df.set_index('datetime_md', inplace=True)
    df = df.sort_index()
    # df.drop_duplicates(inplace=True)
    return (df)


def stats_df(df, want_future, if_add_period):
    """对合并后的df，计算交易盈亏"""
    try:
        sizes = get_trade_size(want_future)
        df['trade_sizes'] = sizes
        df['mid_price'] = df[['市场ask1价', '市场bid1价']].mean(axis=1)
        df['in_tick_vol'] = df['市场成交量'].diff().fillna(0)
        df['cum_volume'] = df['Volume_'].cumsum().ffill()
        df['cum_trade_cost'] = df['trade_cost'].cumsum().ffill() * df['trade_sizes']
        df['cum_market_value'] = df['cum_volume'] * df['mid_price'] * df['trade_sizes']
        df['p&l'] = (df['cum_market_value'] - df['cum_trade_cost']).fillna(0)
        df['direction'] = np.where(df['Volume_'] > 0, '买', np.nan)
        df['direction'] = np.where(df['Volume_'] < 0, '卖', df['direction'])
        df['direction'] = np.where(df['Volume_'] == 0, '平出', df['direction'])

    except:
        sizes = get_trade_size(want_future)
        df['trade_sizes'] = sizes
        df['mid_price'] = df[['市场ask1价', '市场bid1价']].mean(axis=1)
        df['in_tick_vol'] = df['市场成交量'].diff().fillna(0)
    if if_add_period:
        try:
            return (get_trade_period_num(df))
        except:
            return df
    else:
        return (df)


def get_trade_period_num(df_total):
    # --------根据累计持仓为0 进行分组
    ffill = df_total['组号'].ffill()
    bfill = df_total['组号'].bfill()
    df_total['period_num'] = np.where(ffill == bfill, ffill, df_total['组号'])
    return (df_total)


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


def update_figure(fig, row_col_data=None, new_rows_cols=None, shared_xaxes=True):
    """
    在现有Plotly图表上添加新的子图或在现有子图上添加新的图像。

    :param fig: 现有的Plotly图表对象,或者是已经有行情子图的基础子图对象
    :param row_col_data: 要添加的新图像数据和位置，格式为[(row, col, trace), ...]。
    :param new_rows_cols: 如果需要添加新的子图，提供新子图的行列数，格式为(rows, cols)。注意 rows要>=5,原先的fig 有5个子图
    :return: 更新后的Plotly图表对象。
    e.g:row_col_data=[(1, 2, go.Bar(x=[1, 2, 3], y=[7, 8, 9]))]
    
    """

    # 检查是否需要扩展图表以添加新的子图

    if new_rows_cols:
        old_rows = len(fig._grid_ref)
        old_cols = len(fig._grid_ref[0]) if fig._grid_ref else 1
        total_rows = max(old_rows, new_rows_cols[0])
        total_cols = max(old_cols, new_rows_cols[1])
        if total_rows > old_rows or total_cols > old_cols:
            # 根据共用x轴和特殊布局配置specs参数

            if shared_xaxes:
                specs = [[{"rowspan": 2}], [None]] + [[{}] for _ in range(total_rows - 2)]

            # 使用make_subplots重新构建图表以扩展布局
            new_fig = make_subplots(rows=total_rows, cols=total_cols, specs=specs, vertical_spacing=0.02,
                                    shared_xaxes=shared_xaxes)
            # 将现有的图像迁移到新图表中
            for trace in fig.data:
                new_fig.add_trace(trace)
            # 写死了子图刻度
            new_fig.update_yaxes(dtick=5, tickfont=dict(size=5), row=4, col=1)
            new_fig.update_yaxes(dtick=250, tickfont=dict(size=5), row=5, col=1)

            fig = new_fig
            # fig.layout = layout
    # 添加新的图像
    if row_col_data:
        for row, col, trace in row_col_data:
            fig.add_trace(trace, row=row, col=col)
    total_rows = len(fig._grid_ref)

    # 设置x轴的格式
    fig.update_xaxes(
        tickformat='%H:%M:%S.%f',
        showgrid=True,
        gridcolor='LightPink',
        gridwidth=0.5)
    fig.update_layout(height=300 * total_rows, width=2000)

    return fig


def preprocess_data(date, want_future, exchange_id, strategy_num, if_add_trade=True, if_add_period=True):
    # obtaining all paths to the csv files
    base_dir = os.path.normpath(os.path.join(os.getcwd(), '../../../', 'FutureData', 'qwin_level5_tick', exchange_id))
    directory = os.path.join(base_dir, f'{exchange_id}_{date}')
    files_list = list_all_files(directory)
    file_md_, file_trade_ = get_md_and_trade_file(files_list, want_future, strategy_num)
    df_md = read_md_file(file_md_)  # df_md 原始数据
    df_trade = read_trade_file(file_trade_)
    hours = get_trade_hours(want_future)
    # df_md.set_index('time_md', inplace=True)
    df_md_, md_hour_gp = add_trade_time_group(df_md, hours)
    trade_date_gp = get_trade_date_group(df_md_)
    df_md_ = add_cols_to_md(df_md_)
    df_md_, lr_dict, bg_time_dict = get_time_offset(df_md_, md_hour_gp, want_future, date, exchange_id)
    df_resampled = resample_ticks(df_md_, hours, trade_date_gp, exchange_id)
    if not if_add_trade:
        return (df_resampled, df_md)
    print('origin trade shape :{}'.format(df_trade.shape))
    # 如果没有交易数据，后面会报错，为保持输出一致进行处理，主要是主力合约的行情，没有交易数据
    try:
        df_trade = add_time_offset(df_trade, hours, lr_dict, bg_time_dict, exchange_id)
        df_trade = modify_merge_index(df_trade, df_resampled, exchange_id)
        df_trade_, df_trade_open, df_trade_close = group_trade(df_trade)  # 默认做市单groupby
        if if_add_period:
            df_trade_plus = add_trade_period(df_trade_)
            df_total = merge_df_trade(df_resampled, df_trade_plus, want_future, if_add_period)

            return (df_total, df_md, df_resampled, df_trade_plus, df_trade, df_trade_open,
                    df_trade_close)  # 新添返回df_trade_open df_trade_close 开平仓的一个表
        else:
            df_total = merge_df_trade(df_resampled, df_trade_, want_future, if_add_period)
            return (df_total, df_md, df_resampled, df_trade_, df_trade, df_trade_open, df_trade_close)
    except:
        print('可能是主力合约，没有交易数据，交易相关数据为空表')
        df_trade_ = pd.DataFrame()
        df_trade_open = pd.DataFrame()
        df_trade_close = pd.DataFrame()
        df_total = stats_df(df_resampled, want_future, False)
        return (df_total, df_md, df_resampled, df_trade_, df_trade, df_trade_open, df_trade_close)


def load_md_file(md_file_path):
    data_types = {'行情切片时间戳': str}
    # df = pd.read_csv(md_file_path, error_bad_lines=False, warn_bad_lines=True, dtype=data_types)
    df = pd.read_csv(md_file_path, on_bad_lines='warn', dtype=data_types)

    df['行情切片时间戳'] = df['行情切片时间戳'].str.zfill(9)
    df = df.sort_values(by=['timestamp'])
    df['datetime'] = df['timestamp'].apply(convert_logtime_to_datetime)
    df['time_md'] = df['行情切片时间戳'].apply(convert_exchange_time)
    df.reset_index(drop=True, inplace=True)
    df.set_index('time_md', inplace=True)
    return (df)

def offset_time(df_md):
    strategy_name = df_md['Strategy'].value_counts().idxmax()  # 取切片数最多的策略名，以防行情数据不全
    df_temp_list = []
    lr_dict = dict()
    bg_time_dict = dict()
    print(strategy_name)
    for gp in sorted(list(df_md['分组'].unique())):
        df_temp_plot = df_md[df_md['分组'] == gp]
        df_temp_plot, lr, bg_time = time_offset_lr(df_temp_plot, strategy_name, gp)  # 这边会只保留一条策略收取的行情文件
        df_temp_list.append(df_temp_plot)
        lr_dict[gp] = lr
        bg_time_dict[gp] = bg_time
    df_md = pd.concat(df_temp_list, axis=0)
    df_md.sort_index(inplace=True)
    return (df_md, lr_dict, bg_time_dict)

def tick_size(contract):
    underlying = get_underlying(contract)
    if underlying in ['ru']:
        return 5
    if underlying in ['j', 'jm', 'pk', 'oi']:
        return 0.5
    if underlying == 'ag':
        return 1


def preprocess_md(md_file_path, exchange_id, symbol, date):
    df_md = load_md_file(md_file_path)
    hours = get_trade_hours(symbol)
    df_md, md_hour_gp = add_trade_time_group(df_md, hours)
    trade_date_gp = get_trade_date_group(df_md)
    df_md = add_cols_to_md(df_md)
    df_md, lr_dict, bg_time_dict = offset_time(df_md)
    df_resampled = resample_ticks(df_md, hours, trade_date_gp, exchange_id)
    df_resampled.insert(4, 'trading_date', date)
    df_resampled = df_resampled.iloc[:, :-5]
    return df_resampled
