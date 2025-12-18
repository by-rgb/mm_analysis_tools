# -*- coding: utf-8 -*-
"""
Created on Tue Dec  5 09:49:42 2023

@author: admin
"""
import numpy as np
import pandas as pd
import itertools
# import numba
import time
import warnings
import plotly.graph_objects as go

from collections import ChainMap
from functions import preprocess_data, get_config_future, generate_save_file_path, plot_md_trade, \
    update_figure, setting_font


warnings.filterwarnings('ignore')
setting_font()


def rename_columns(df):
    """
    Parameters
    ----------
    df : pd.DataFrame
        包含5档行情数据的df，对列名重命名
        市场ask1价：ap_1 ,市场bid1价 :bp_1, 市场ask1量: av_1, 市场bid1量： bv_1

    Returns 
    -------
    df 

    """

    trans_price_dict = {f'市场{f}{i}价': f'{f[0]}p_{i}' for f in ['bid', 'ask'] for i in range(1, 6)}
    trans_vol_dict = {f'市场{f}{i}量': f'{f[0]}v_{i}' for f in ['bid', 'ask'] for i in range(1, 6)}

    trans_col_dict = {**trans_vol_dict, **trans_price_dict,
                      **{'市场成交金额': 'market_turnover', '市场成交量': 'market_vol'}}
    df.rename(columns=trans_col_dict, inplace=True)
    return df


fun1 = lambda p1, p2, p3, p4: p1 * (p2 - p3) / (p4 - p3)
fun2 = lambda p1, p2, p3: (p1 - p2) / (p3 - p2)


def add_cols(df):
    origin_cols = ['bv_1', 'bv_2', 'bv_3', 'bv_4', 'bv_5', 'av_1', 'av_2', 'av_3', 'av_4', 'av_5',
                   'bp_1', 'bp_2', 'bp_3', 'bp_4', 'bp_5', 'ap_1', 'ap_2', 'ap_3', 'ap_4', 'ap_5']
    shift_cols = ['pre_' + col for col in origin_cols]
    df[shift_cols] = df[origin_cols].shift()
    # df[['ap_1_dif','bp_1_dif']] = df[['ap_1','bp_1']].diff()
    # df.dropna(subset=shift_cols[0],inplace=True)   #会删除一行
    return df, shift_cols


# @numba.jit
def cal_f1(df):
    df, shift_cols = add_cols(df)
    df_sub = df[df['in_tick_ap'].notna()]
    save_key1 = ['ask' + str(i) + '_' + 'vol' for i in range(1, 6)]
    save_key2 = ['bid' + str(i) + '_' + 'vol' for i in range(1, 6)]
    save_key3 = ['bid' + str(i) + '_' + 'trade' + '_' + 'prob' for i in range(1, 6)]
    save_key4 = ['ask' + str(i) + '_' + 'trade' + '_' + 'prob' for i in range(1, 6)]
    save_key = list(itertools.chain(save_key1, save_key2, save_key3, save_key4))
    temp_dict = {}

    for index, row in df_sub.iterrows():
        save_dict = dict.fromkeys(save_key, np.nan)
        average_price = row['in_tick_ap']

        for i in range(1, 6):
            bid_key = f'pre_bp_{i}'  # f'前市场bid{i}价'
            ask_key = f'pre_ap_{i}'  # f'前市场ask{i}价'
            bid_price = row[bid_key]
            ask_price = row[ask_key]

            if average_price >= bid_price and average_price <= ask_price:
                ask_vol_key = f'ask{i}_vol'
                bid_vol_key = f'bid{i}_vol'
                bid_trade_prob_key = f'bid{i}_trade_prob'
                ask_trade_prob_key = f'ask{i}_trade_prob'

                ask_vol = fun1(row['in_tick_vol'], average_price, bid_price, ask_price)
                bid_vol = row['in_tick_vol'] - ask_vol
                bid_trade_prob = fun2(average_price, bid_price, ask_price)
                ask_trade_prob = 1 - bid_trade_prob

                save_dict[ask_vol_key] = ask_vol
                save_dict[bid_vol_key] = bid_vol
                save_dict[bid_trade_prob_key] = bid_trade_prob
                save_dict[ask_trade_prob_key] = ask_trade_prob

        temp_dict[index] = save_dict
    df.drop(shift_cols, axis=1, inplace=True)
    return temp_dict


def pre_tick_stats(df, pre_window_size):
    """
    统计前滑动窗口的成交价，成交量变动的信息。
    
    Parameters:
    df (pd.DataFrame): 包含市场行情数据的 DataFrame。
    pre_window_size (int): 滚动窗口大小。
    Returns:
    pd.DataFrame: 带有相关统计的 DataFrame    
    """
    # 中价变化，成交量变化
    df['mid_price_diff'] = df['mid_price'].diff().fillna(0)
    df[f'mid_price_chg_pre{pre_window_size}'] = df['mid_price_diff'].rolling(pre_window_size).sum()
    df[f'in_tick_vol_chg_pre{pre_window_size}'] = df['in_tick_vol'].rolling(pre_window_size).sum()
    return df


def get_pl_label(df, window_size, upper_limit, lower_limit, add_label_col, trade_flag=1):
    """
    根据给定的市场价格数据、滚动窗口大小、盈利上限和亏损下限，
    计算每个时间点的持仓盈亏进行标记。假设以对手价做多，成本价为ask1价，以对手价bid1价计算盈亏，这个假设一开始就有一跳的亏损

    Parameters:
    df (pd.DataFrame): 包含市场行情数据的 DataFrame。
    window_size (int): 滚动窗口大小。
    upper_limit (float): 盈利上限。
    lower_limit (float): 亏损下限。
    trade_flag (int): 1：假设做多， -1：假设做空
    Returns:
    pd.DataFrame: 带有盈亏标记的 DataFrame。
    """
    # 初始化标记列 
    df[add_label_col] = 0

    if trade_flag == 1:
        # 计算持仓盈亏并标记
        for shift in range(1, window_size):
            df_shifted = df['bp_1'].shift(-shift)
            profit_loss = df_shifted - df['ap_1']

            # 检查是否达到盈亏上限或下限
            df[add_label_col] = np.where((profit_loss >= upper_limit) & (df[add_label_col] == 0), 1, df[add_label_col])
            df[add_label_col] = np.where((profit_loss <= lower_limit) & (df[add_label_col] == 0), -1, df[add_label_col])

    else:
        for shift in range(1, window_size):
            df_shifted = df['ap_1'].shift(-shift)
            profit_loss = df['bp_1'] - df_shifted

            df[add_label_col] = np.where((profit_loss >= upper_limit) & (df[add_label_col] == 0), 1, df[add_label_col])
            df[add_label_col] = np.where((profit_loss <= lower_limit) & (df[add_label_col] == 0), -1, df[add_label_col])

    return df


def get_param_combinations(param_dict, param_name_list):
    all_combinations = itertools.product(
        param_dict['pre_window_size'],
        param_dict['post_window_size'],
        param_dict['upper_limit'],
        param_dict['lower_limit']
    )

    param_combinations = [dict(zip(param_name_list, combination)) for combination in all_combinations]
    return param_combinations


def pre_tick_trade_direction(df):
    """
    Parameters
    ----------
    df : pd.DataFrame
        包含所有行情的df
    成交均价in_tick_ap处于前一个行情切片的spread中的位置，1为in_tick_ap == pre_ap_1, -1为in_tick_ap == pre_bp_1，超出则截断为-1,1
    Returns
    -------
    df：新增一列计算的因子值
    """
    if not (hasattr(df, 'pre_ap_1') and hasattr(df, 'pre_bp_1')):
        df[['pre_ap_1', 'pre_bp_1']] = df[['ap_1', 'bp_1']].shift().fillna(0)

    df_pre_tick_trade_direction = np.select([df['in_tick_ap'] >= df['pre_ap_1'], \
                                             df['in_tick_ap'] <= df['pre_bp_1']], [1, -1], default=0)
    return df_pre_tick_trade_direction


def get_weighted_price(df, flag, truncat_level, weights_list=[1.15, 1.1, 1, 1, 1]):
    """
    Parameters
    ----------
    df : pd.DataFrame
    flag : str
          用 n 档挂单量数据对 n 档卖价/买价数据加权，计算加权价格 
    weights_list : 挂单量的权重列表
    Returns
    -------
    df  新增一列加权价格
    """
    weights_array = np.array(weights_list)
    df['truncat_level'] = truncat_level
    if flag == 'ask':
        price_cols_list = [f'ap_{i}' for i in range(1, 6)]
        vol_cols_list = [f'av_{i}' for i in range(1, 6)]

    else:
        price_cols_list = [f'bp_{i}' for i in range(1, 6)]
        vol_cols_list = [f'bv_{i}' for i in range(1, 6)]

    df_vol = df[vol_cols_list]
    df_vol.iloc[:, :] = df_vol.values * weights_array
    col_mask = np.arange(5) < df['truncat_level'].values[:, None]
    df_vol.iloc[:, :] = df_vol.iloc[:, :].where(col_mask, 0)
    df_price = df[price_cols_list]
    df_vol_weighted = df_vol.div(df_vol.sum(axis=1), axis=0)
    df_weighted_price = (df_price.values * df_vol_weighted.values).sum(axis=1)
    return (df_weighted_price)


def get_humped_weighted_price_old(series, flag):
    """
    Parameters
    ----------
    series : TYPE  
       每个切片，df每一行找出买/卖盘挂单量的峰所在n档，对小于等于n档内的挂单价根据挂单量进行加权，计算加权价格。
    Returns
    -------
    humped_weighted_price
    """
    if flag == 'ask':
        num = series['ask_hump_num'] + 1
        price_cols_list = [f'ap_{i}' for i in range(1, num)]
        vol_cols_list = [f'av_{i}' for i in range(1, num)]
    else:
        num = series['bid_hump_num'] + 1
        price_cols_list = [f'bp_{i}' for i in range(1, num)]
        vol_cols_list = [f'bv_{i}' for i in range(1, num)]
    weighted = series.loc[vol_cols_list]
    weighted = weighted / weighted.sum()
    humped_weighted_price = np.average(series.loc[price_cols_list], weights=weighted)
    return humped_weighted_price


def get_humped_weighted_price(df, flag, weights_list=[1.15, 1.1, 1, 1, 1]):
    """
    Parameters
    ----------
    df : TYPE
        DESCRIPTION.
    flag : str
        

    Returns
    -------
    df_humped_weighted_price : TYPE
        一列根据峰加权的价格

    """
    if flag == 'ask':
        price_cols_list = [f'ap_{i}' for i in range(1, 6)]
        vol_cols_list = [f'av_{i}' for i in range(1, 6)]

    else:
        price_cols_list = [f'bp_{i}' for i in range(1, 6)]
        vol_cols_list = [f'bv_{i}' for i in range(1, 6)]
    weights_array = np.array(weights_list)
    df_vol = df[vol_cols_list]
    df_price = df[price_cols_list]
    col_mask = np.arange(5) < df[flag + '_hump_num'].values[:, None]  # None 或 np.newaxis 用于增加一个新的轴。
    df_vol.iloc[:, :] = df_vol.iloc[:, :].where(col_mask, 0)
    df_vol.iloc[:, :] = df_vol.values * weights_array
    # df_price.iloc[:,:] = df_price[:,:].where(col_mask,0)
    df_vol_weighted = df_vol.div(df_vol.sum(axis=1), axis=0)
    df_humped_weighted_price = (df_vol_weighted.values * df_price.values).sum(axis=1)

    return df_humped_weighted_price


def get_hump_num(series, flag, thresh=0.7, truncat_level=2):
    """
    Parameters
    ----------
    series : TYPE
        df 的每一行
    flag : TYPE
        bid or ask

    Returns
    -------
    df： 新增一列记录flag 的峰所在档位
    """
    if flag == 'ask':
        cols_list = [f'av_{i}' for i in range(1, 6)]
    else:
        cols_list = [f'bv_{i}' for i in range(1, 6)]
    series_sub = series.loc[cols_list]
    series_sub_pct = (series_sub / series_sub.sum()).sort_values(ascending=False)
    return (choose_hump(series_sub_pct, thresh, truncat_level))


def choose_hump(series_pct, thresh, truncat_level):
    """返回峰所在的档位"""
    series_pct.index = series_pct.index.str[-1].astype(int)
    series_pct_cum = series_pct.cumsum() > thresh
    for i in range(1, truncat_level + 1):
        temp_series = series_pct_cum[:i]
        if temp_series.any():
            hump_num = temp_series.index.max()
        else:
            hump_num = 5
    return hump_num


def get_bid_ask_vol_ratio(df, truncat_level, weights_list=[1, 1, 1, 1, 1]):
    """
    Parameters
    ----------
    df : TYPE
        每个切片，计算 空头与多头，各自的五档数量之和的对比，每档等权重,因子值在0-1之间，因子值越接近1 说明买方做多意愿强烈
        同时对每个切片，根据truncat_level,即用5档还是3档数据，截取权重列表到几档，对相应的几档挂单量加权
    Returns
    -------
    df
    
    """
    df['truncat_level'] = truncat_level
    weights_array = np.array(weights_list)
    ask_vol_cols_list = [f'av_{i}' for i in range(1, 6)]
    bid_vol_cols_list = [f'bv_{i}' for i in range(1, 6)]
    df_ask_vol = df[ask_vol_cols_list]
    df_bid_vol = df[bid_vol_cols_list]

    df_ask_vol.iloc[:, :] = df_ask_vol.values * weights_array
    df_bid_vol.iloc[:, :] = df_bid_vol.values * weights_array

    col_mask = np.arange(5) < df['truncat_level'].values[:, None]
    df_bid_vol.iloc[:, :] = df_bid_vol.iloc[:, :].where(col_mask, 0)
    df_ask_vol.iloc[:, :] = df_ask_vol.iloc[:, :].where(col_mask, 0)

    df_bid_ask_vol_ratio = df_bid_vol.sum(axis=1) / (df_ask_vol.sum(axis=1) + df_bid_vol.sum(axis=1))

    return df_bid_ask_vol_ratio


def get_vol_change_pct(df, window_size=50):
    """
    Parameters
    ----------
    df : TYPE
        DESCRIPTION.
    window_size : int, optional
        DESCRIPTION. The default is 50.
        与成交前的m个切片的成交量的avg值做对比（不包括当前这tick的市场成交量），指定阈值，超过阈值标记为1，否则标记为0
    Returns
    -------
    一列因子值
    """
    df['shift_in_tick_vol'] = df['in_tick_vol'].shift()
    df['in_tick_vol_ma'] = df['shift_in_tick_vol'].rolling(window_size).mean()
    df_vol_change_pct = (df['in_tick_vol'] > df['in_tick_vol_ma']) * 1
    return df_vol_change_pct


def get_weighted_mid_price(df):
    """
    Parameters
    ----------
    df : TYPE
        用买一卖一量计算加权价格
    Returns
    -------
    一列因子值
    """
    I = df['bv_1'].div(df[['bv_1', 'av_1']].sum(axis=1), axis=0)
    df_weighted_mid_price = df['ap_1'] * I + df['bp_1'] * (1 - I)
    return df_weighted_mid_price


# def get_micro_price()


def add_factor(df_total, tick_size=5):
    """
    Parameters
    ----------
    df_total : TYPE
          在df 上逐步新增因子列
    Returns
    -------
    df

    """
    # 加计算的因子信息
    """
    f1_dict = cal_f1(df_total)
    
    
    df_f1 = pd.DataFrame(f1_dict).T
    df_total = pd.merge(df_total, df_f1, left_index=True, right_index=True, how='outer')
    print('df_total.shape after merge {}'.format(df_total.shape))
    """
    df_total['pre_tick_trade_direction'] = pre_tick_trade_direction(df_total)
    df_total['level3_weighted_ask_price'] = get_weighted_price(df_total, 'ask', 3)
    df_total['level3_weighted_bid_price'] = get_weighted_price(df_total, 'bid', 3)
    df_total['level3_weighted_mid_price'] = df_total[['level3_weighted_bid_price', 'level3_weighted_ask_price']].mean(
        axis=1)

    df_total['level5_weighted_ask_price'] = get_weighted_price(df_total, 'ask', 5)
    df_total['level5_weighted_bid_price'] = get_weighted_price(df_total, 'bid', 5)
    df_total['level5_weighted_mid_price'] = df_total[['level5_weighted_bid_price', 'level5_weighted_ask_price']].mean(
        axis=1)

    df_total['weighted_mid_price'] = get_weighted_mid_price(df_total)

    df_total['level3_bid_ask_vol_ratio'] = get_bid_ask_vol_ratio(df_total, 3)
    df_total['level5_bid_ask_vol_ratio'] = get_bid_ask_vol_ratio(df_total, 5)

    t1 = time.time()
    df_total['ask_hump_num'] = df_total.apply(lambda x: get_hump_num(x, 'ask'), axis=1)
    df_total['bid_hump_num'] = df_total.apply(lambda x: get_hump_num(x, 'bid'), axis=1)

    df_total['humped_weighted_ask_price'] = get_humped_weighted_price(df_total,
                                                                      'ask')  # df_total.apply(lambda x :get_humped_weighted_price(x, 'ask'), axis=1)
    df_total['humped_weighted_bid_price'] = get_humped_weighted_price(df_total,
                                                                      'bid')  # df_total.apply(lambda x :get_humped_weighted_price(x, 'bid'), axis=1)
    t2 = time.time()
    print('运行时间 {} 秒'.format(t2 - t1))
    df_total['humped_mid_price'] = df_total[['humped_weighted_ask_price', 'humped_weighted_bid_price']].mean(axis=1)
    df_total['mid_price'] = df_total[['ap_1', 'bp_1']].mean(axis=1)
    # df_total['mid_diff_tick'] = round((df_total['mid_price'] - df_total['humped_mid_price'])/tick_size)

    df_total['microsecond'] = df_total.index.microsecond
    price_chg_size = (df_total['ap_1'] - df_total['bp_1']).min() / df_total['trade_sizes'][0]
    trade_sizes = df_total['trade_sizes'][0]
    print('price min change size %f' % (price_chg_size))
    df_total['ap_1_mark'] = np.where(df_total['microsecond'] == 0, df_total['ap_1'] + 2 * price_chg_size * trade_sizes,
                                     df_total['ap_1'] + 1 * price_chg_size * trade_sizes)
    df_total['in_tick_vol'] = df_total['in_tick_vol'].replace(0, np.nan)
    df_total['ap_1_mark'] = np.sign(df_total['in_tick_vol']) * df_total['ap_1_mark']
    return df_total


def get_stats_dict(df_tgt, label_name):
    """
    Parameters
    ----------
    df_tgt : pd.Series
        这个函数的目的是 根据各种条件捞出label,看看label的分布，默认用value_counts()方法，对没有出现的label值补全 输出dict

    Returns
    -------
    dict
    """
    df_tgt_label_count = round(df_tgt[label_name].value_counts() / len(df_tgt) * 100, 2)

    reminder_label = list(set([1, -1, 0]) - set(df_tgt_label_count.index))
    label_count_dict = df_tgt_label_count.to_dict()
    label_count_dict.update(dict.fromkeys(reminder_label, np.nan))
    label_count_dict = {''.join([label_name, '_', str(k)]): v for k, v in label_count_dict.items()}
    return label_count_dict


def get_merge_dict_to_df(*args):
    """
    Parameters
    ----------
    *args : dict
        把参数dict 和 统计生成的dict merge到一起 生成一个df的一行

    Returns
    -------
    df_merge_dict : TYPE
        DESCRIPTION.

    """
    dict_list = []
    for _ in args:
        if isinstance(_, dict):
            dict_list.append(_)
    merge_dict = ChainMap(*dict_list)
    df_merge_dict = pd.DataFrame([dict(merge_dict)])
    return df_merge_dict


def add_subplot_trace(df, col_name, name, **kwargs):
    """
    Parameters
    ----------
    df : pd.DataFrame
        DESCRIPTION.
    col_name : str
        画图的数据字段名
    name : str
        图列名称
    **kwargs : 获取参数，获取画图常用到的参数，mode:str, line：dict, trace_type: 
        DESCRIPTION.
        如果没有指定，默认线图，实线，线宽1.5
    Returns
    -------
    None.

    """
    if col_name in df.columns:
        mode = kwargs.get('mode', 'lines')
        trace_type = kwargs.get('trace_type', go.Scatter)
        if mode == 'lines':
            line = kwargs.get('line', {})
            line.update(dict(width=1.5))
            marker = None
        elif mode == 'markers':
            marker = kwargs.get('marker', {})
            marker.update(dict(symbol='circle-dot', size=8, opacity=0.7))
            line = None
        add_plot_trace = trace_type(x=df.index
                                    , y=df[col_name]
                                    , mode=mode
                                    , name=name
                                    , line=line
                                    , marker=marker)
        return add_plot_trace
    else:
        print('the column {} does not exist!'.format(col_name))


# if __name__ =='__main__':
exchange_id, future_list, date_list, strategy_num_list = get_config_future('plot_config.yaml')
param_name_list = ['pre_window_size', 'post_window_size', 'upper_limit', 'lower_limit']
param_dict = dict.fromkeys(param_name_list)
param_dict['pre_window_size'] = [2]  # range(2,10,2)
param_dict['post_window_size'] = range(5, 15, 5)
param_dict['upper_limit'] = range(5, 25, 5)
param_dict['lower_limit'] = range(-25, -5, 5)
param_dict['mp_window_size'] = range(10, 15)
param_dict['thresh_tick'] = np.arange(0.1, 0.4, 0.1)

param_combinations_list = get_param_combinations(param_dict, param_name_list)

df_re = pd.DataFrame()

for date in date_list:
    directory = ''.join([exchange_id, '_', date, '_', 'label_distribution'])
    future_strategy_num_dict = {k: ''.join(['(', v, ')']) for k, v in
                                zip(future_list, strategy_num_list)} if strategy_num_list else dict.fromkeys(
        future_list, None)
    for want_future in future_list:
        strategy_num = future_strategy_num_dict.get(want_future, None)
        df_total, df_md, df_resampled, df_trade_, df_trade, df_trade_open, df_trade_close = preprocess_data(date,
                                                                                                            want_future,
                                                                                                            exchange_id,
                                                                                                            strategy_num,
                                                                                                            if_add_trade=True,
                                                                                                            if_add_period=False)

        # 在重命名列名之前进行画图，画图函数里面还是用的原来的列名
        temp_fig = plot_md_trade(df_total, df_trade_open, df_trade_close)

        df_temp_save = pd.DataFrame()
        print('df_total.shape {}'.format(df_total.shape))
        # 根据成交量的方向 得到反手打单的方向
        df_total = rename_columns(df_total)
        try:
            df_total['reverse_sign'] = np.sign(df_total['Volume_']) * (-1)
        except:
            pass
        df_total['in_tick_vol_pre'] = df_total['in_tick_vol'].shift()
        df_total['in_tick_vol_post'] = df_total['in_tick_vol'].shift(-1)
        df_total['in_tick_turnover'] = df_total['market_turnover'].diff().fillna(0)
        # 计算市场成交均价注意除以sizes
        df_total['in_tick_ap'] = np.where(df_total['in_tick_vol'] != 0, df_total['in_tick_turnover'] / (
                    df_total['in_tick_vol'] * df_total['trade_sizes']), np.nan)
        df_total['in_tick_vol_diff'] = df_total['in_tick_vol'].diff().fillna(0)

        # 在df_total上新增因子列
        df_total = add_factor(df_total)

        # 把humped_weighted_price 添加到行情数据上去，e.g:row_col_data=[(1, 2, go.Bar(x=[1, 2, 3], y=[7, 8, 9]))]

        add_plot_trace1 = add_subplot_trace(df_total, 'humped_weighted_ask_price', 'humped_weighted_ask_price',
                                            line=dict(dash='dashdot'))
        add_plot_trace2 = add_subplot_trace(df_total, 'humped_weighted_bid_price', 'humped_weighted_bid_price',
                                            line=dict(dash='dashdot'))
        add_plot_trace3 = add_subplot_trace(df_total, 'in_tick_ap', 'in_tick_average_price', mode='markers')
        # 设置市场成交均价的trace, 并将成交手数标在行情图上
        add_plot_trace3_ = go.Scatter(x=df_total.index
                                      , y=df_total['ap_1_mark']
                                      , mode='markers+text'
                                      , marker=dict(symbol='circle-dot', size=5, opacity=0.6)
                                      , textposition='top center'
                                      , text=df_total['in_tick_vol']
                                      , textfont=dict(size=8)
                                      , name='maket_in_tick_vol')

        add_plot_trace4 = add_subplot_trace(df_total, 'level3_weighted_ask_price', 'level3_weighted_ask_price')
        add_plot_trace5 = add_subplot_trace(df_total, 'level3_weighted_bid_price', 'level3_weighted_bid_price')
        add_plot_trace6 = add_subplot_trace(df_total, 'level5_weighted_ask_price', 'level5_weighted_ask_price')
        add_plot_trace7 = add_subplot_trace(df_total, 'level5_weighted_bid_price', 'level5_weighted_bid_price')

        '''
        add_plot_trace8 = go.Scatter(x=df_total.index
                                     ,y=df_total['ap_1']
                                     ,mode='lines+text'
                                     ,line=dict(width=1.5)
                                     ,textposition='middle right'
                                     ,text=df_total['av_1']
                                     ,textfont=dict(size=8)
                                     ,name='ask_vol_1')
        
        add_plot_trace9 = go.Scatter(x=df_total.index
                                     ,y=df_total['bp_1']
                                     ,mode='lines+text'
                                     ,line=dict(width=1.5)
                                     ,textposition='middle left'
                                     ,text=df_total['bv_1']
                                     ,textfont=dict(size=8)
                                     ,name='bid_vol_1')
        '''
        add_plot_trace8 = add_subplot_trace(df_total, 'av_1', 'ask_vol_1')
        add_plot_trace9 = add_subplot_trace(df_total, 'bv_1', 'bid_vol_1')
        add_plot_data = [(1, 1, add_plot_trace1), (1, 1, add_plot_trace2), (1, 1, add_plot_trace3),
                         (1, 1, add_plot_trace3_),
                         (1, 1, add_plot_trace4), (1, 1, add_plot_trace5), (1, 1, add_plot_trace6),
                         (1, 1, add_plot_trace7),
                         (6, 1, add_plot_trace8), (7, 1, add_plot_trace9)]

        fig = update_figure(temp_fig, row_col_data=add_plot_data, new_rows_cols=(7, 1))

        fig_title = ''.join([date, '_', want_future, '_', 'market_data_tick_plot'])
        fig.update_layout(title_text=fig_title)
        save_path = generate_save_file_path(directory, fig_title, '.html')
        fig.write_html(save_path)
        # """
        """
        #用humped_mid_price 进行超价报单的统计
        df_total['between_bid_ask'] = (df_total['humped_mid_price'] >= df_total['bp_1'] )&(df_total['humped_mid_price']<= df_total['ap_1'])
        df_total['dist_ap_1'] = df_total['ap_1'] - df_total['humped_mid_price']
        df_total['dist_bp_1'] = df_total['humped_mid_price'] - df_total['bp_1']
        
        df_total['aggressive_ap_1'] = np.nan
        df_total['aggressive_bp_1'] = np.nan
        
        #df_total.to_csv(os.path.join(os.getcwd(),directory,f'{want_future}_merged.csv'))
        
        #打label， 根据label 反向统计因子和label 之间的关系
        
        for p_dict in param_combinations_list:
            stats_list = []
            pre_window_size = p_dict.get('pre_window_size',5)  #没有这个参数名称，默认滑动窗口为5
            post_window_size = p_dict.get('post_window_size',5)
            upper_limit = p_dict.get('upper_limit',15)
            lower_limit = p_dict.get('lower_limit',-15)
            
            
            mp_window_size = p_dict.get('mp_window_size',10)
            thresh_tick = p_dict.get('thresh_tick',0.3)
            tick_size = 5
            df_total['pre_humped_mid_price'] = df_total['humped_mid_price'].shift()
            
            #计算滑动窗口是否平稳
            df_total['pre_humped_mid_price_max_min'] = df_total['pre_humped_mid_price'].rolling(mp_window_size).apply(lambda x: x.max()-x.min())
            df_total['humped_mid_price_max_min'] = df_total['humped_mid_price'].rolling(mp_window_size).apply(lambda x:x.max() -x.min()) 
           
            
            #卖一缩进的条件: humped_mid_price 在买一卖一中间，前m个切片内波动不大，中价距离买一或者卖一的较大者且大于1 tick 的一边进行缩进
            con_ap_1 = (df_total['between_bid_ask']) & (df_total['humped_mid_price_max_min']<=thresh_tick * tick_size) \
                       & (df_total['dist_ap_1']>=df_total['dist_bp_1']) &((df_total['dist_ap_1']-tick_size)>=0)
            
            con_bp_1 = (df_total['between_bid_ask']) & (df_total['humped_mid_price_max_min']<=thresh_tick * tick_size) \
                       & (df_total['dist_ap_1']<df_total['dist_bp_1']) &((df_total['dist_bp_1']-tick_size)>=0)
                       
            df_total.loc[con_ap_1,'aggressive_ap_1'] = df_total['ap_1'] - tick_size
            df_total.loc[con_bp_1,'aggressive_bp_1'] = df_total['bp_1'] + tick_size
            
            #对每个tick的行情数据进行打label
            df_total = get_pl_label(df_total, post_window_size, upper_limit, lower_limit, 'long_label')
            df_total = get_pl_label(df_total, post_window_size, upper_limit, lower_limit, 'short_label', trade_flag=-1)
            
            
            df_temp_ap = df_total[df_total['aggressive_ap_1'].notna()]
            ap_long_label_dict = get_stats_dict(df_temp_ap, 'long_label')
            
            df_temp_bp = df_total[df_total['aggressive_bp_1'].notna()]
            bp_short_label_dict = get_stats_dict(df_temp_bp, 'short_label')
            #merge_dict = ChainMap(p_dict, ap_long_label_dict, bp_short_label_dict)
            df_merge_dict = get_merge_dict_to_df(p_dict, ap_long_label_dict, bp_short_label_dict)
            df_temp_save = df_temp_save.append(df_merge_dict)
            
            df_temp_save.to_csv(os.path.join(os.getcwd(),directory, 'humped_mp_reverse.csv'))
            #print(df_merge_dict)
            
        #"""

        """
            #获得根据做市单成交的label
            df_total['reverse_label'] = np.nan
            df_total['reverse_label'] = np.where(df_total['reverse_sign']==1, df_total['long_label'], df_total['reverse_label'])
            df_total['reverse_label'] = np.where(df_total['reverse_sign']==-1, df_total['short_label'], df_total['reverse_label'])
            
            
            print('all tick label count%\n------------')
            df_all_label = round(df_total['long_label'].value_counts()/len(df_total)*100,2)
            print(df_all_label)
            reminder_label = list(set([1,-1,0]) - set(df_all_label.index))
            all_label_count_dict = df_all_label.to_dict()
            all_label_count_dict.update(dict.fromkeys(reminder_label,np.nan))
            all_label_count_dict = {'all_tick_long_label_'+str(k):v   for k,v in all_label_count_dict.items()}
            
            
            #做市单的label分布
            df_tgt = df_total[df_total['Volume_'].notna()]
            df_mo_label = round(df_tgt['long_label'].value_counts()/len(df_tgt)*100,2)
            print('market order label count%\n-------------')
            print(df_mo_label)
            
            mo_corr = df_tgt[['reverse_label','reverse_sign']].corr().iloc[0,1]
            mo_corr_dict ={'mo_corr':mo_corr}
            print('reverse_sign vs reverse label corr{}'.format(mo_corr))
            
            mo_reminder_label = list(set([1,-1,0]) - set(df_mo_label.index))
            mo_label_count_dict = df_mo_label.to_dict()
            mo_label_count_dict.update(dict.fromkeys(mo_reminder_label,np.nan))
            mo_label_count_dict = {'mo_long_label_'+str(k):v   for k,v in mo_label_count_dict.items()}
            
            
            df_tgt_gp = df_tgt.groupby(['Volume_','long_label'])[['long_label']].value_counts()
            df_tgt_gp.name = 'long_label_count'
            df_tgt_gp = df_tgt_gp.reset_index()
        
            fig, ax = plt.subplots(figsize=(20,18))
            title = ''.join([date, '_', want_future, '_','market_order','_','long_label','_',str(post_window_size),'_','止盈',str(upper_limit),'_','止损',str(lower_limit)])
            sns.barplot(data=df_tgt_gp, x='Volume_', y='long_label_count', hue='long_label',ax=ax)
            ax.set_title(title)
            save_path = generate_save_file_path(directory,title,'.png')
            plt.savefig(save_path,dpi=200)
            
            
            #反手单 label 统计
            df_tgt_gp1 = df_tgt.groupby(['Volume_','reverse_label'])[['reverse_label']].value_counts()
            df_tgt_gp1.name = 'reverse_label_count'
            df_tgt_gp1 = df_tgt_gp1.reset_index()
            
            
            
            fig, ax = plt.subplots(figsize=(20,18))
            title = ''.join([date, '_', want_future, '_','market_order','_','reverse_label','_',str(post_window_size),'_','止盈',str(upper_limit),'_','止损',str(lower_limit)])
            sns.barplot(data=df_tgt_gp1, x='Volume_', y='reverse_label_count', hue='reverse_label', ax=ax)
            ax.set_title(title)
            save_path = generate_save_file_path(directory,title,'.png')
            plt.savefig(save_path,dpi=200)
            
            #反手单成交量 统计
            df_tgt_gp2 = df_tgt.groupby(['Volume_','reverse_label'])['in_tick_vol']
            directory_sub = ''.join([date, '_', want_future, '_','reverse_label','_','in_tick_vol'])
            full_path = os.path.join(directory,directory_sub)
            
            for idx in df_tgt_gp2.groups:
                df_temp = df_tgt_gp2.get_group(idx)
                fig = plt.figure()
                #df_temp.hist(bins=20)
                sns.histplot(df_temp,kde=True)
                title = f'{want_future}做市单成交量{idx[0]}_label{idx[1]}_紧随tick市场成交量'
                plt.title(title)
                save_path = generate_save_file_path(full_path, title, '.png')
                plt.savefig(save_path)
             
            df_tgt_gp2_1 = df_tgt.groupby('reverse_label')['in_tick_vol'].describe()[['count','mean','50%','75%']]   
            mo_reminder_label = list(set([1,-1,0]) - set(df_tgt_gp2_1.index))
            df_temp = pd.DataFrame(index=mo_reminder_label,columns=df_tgt_gp2_1.columns)
            df_tgt_gp2_1 = df_tgt_gp2_1.append(df_temp)
            mo_label_vol_dict = df_tgt_gp2_1.to_dict()
            mo_label_vol_dict = {f'mo_reverse_label_{k_}_vol_{k}':v_   for k,v in mo_label_vol_dict.items() for k_,v_ in v.items()}
            
            df_tgt_gp2_2 = df_tgt.groupby('reverse_label')['in_tick_vol_diff'].describe()[['count','mean','50%','75%']] 
            df_temp2 = pd.DataFrame(index=mo_reminder_label,columns=df_tgt_gp2_2.columns)
            df_tgt_gp2_2 = df_tgt_gp2_2.append(df_temp2)
            mo_label_vol_diff_dict = df_tgt_gp2_2.to_dict()
            mo_label_vol_diff_dict = {f'mo_reverse_label_{k_}_vol_diff_{k}':v_   for k,v in mo_label_vol_diff_dict.items() for k_,v_ in v.items()}
    
            #查看做市单成交前后in_tick_vol 是否有明显变化
            df_tgt_gp3 = df_tgt.groupby(['Volume_','reverse_label'])[['in_tick_vol_pre','in_tick_vol_post']]
            
            for idx in df_tgt_gp3.groups:
                df_temp = df_tgt_gp3.get_group(idx)
                fig = plt.figure()
                sns.histplot(df_temp['in_tick_vol_pre'],kde=True)
                title1 = f'{want_future}做市单成交量{idx[0]}_label{idx[1]}_前市场成交量'
                plt.title(title1)
                save_path = generate_save_file_path(full_path, title1, '.png')
                plt.savefig(save_path)
                
                
                fig = plt.figure()
                sns.histplot(df_temp['in_tick_vol_post'],kde=True)
                title2 = f'{want_future}做市单成交量{idx[0]}_label{idx[1]}_前市场成交量'
                plt.title(title2)
                save_path = generate_save_file_path(full_path, title2, '.png')
                plt.savefig(save_path)
            
            #做市单成交时的市场成交均价超档的比例
            df_tgt_gp4 = df_tgt.groupby(['if_ap_out_ab'])['reverse_label'].value_counts()
            df_tgt_gp4.name = 'reverse_label_count'
            #----------------这边改
            #df
           
            
            merge_dict = ChainMap(p_dict, all_label_count_dict, mo_label_count_dict, mo_label_vol_dict, mo_label_vol_diff_dict, mo_corr_dict)
            df_merge_dict = pd.DataFrame([dict(merge_dict)])
            df_re = df_re.append(df_merge_dict)
        
        df_re.insert(0, 'Future_contract', want_future)
    df_re.insert(0, 'Date', date)
    df_re.reset_index(drop=True,inplace=True)
    df_re.to_csv(os.path.join(os.getcwd(),directory,'label_stats.csv'))
           
     """
