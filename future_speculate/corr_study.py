# -*- coding: utf-8 -*-
"""
Created on Thu Nov 23 22:31:01 2023
1、整理数据（不需要使用交易数据）
2、添加两列，求前后移动窗口内的涨跌额
3、计算相关性


@author: admin
"""
import numpy as np
import pandas as pd
from datetime import timedelta
from functions  import preprocess_data, get_config_future,\
    generate_save_file_path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

def get_window_shift_data(df,  window):
    """window:正数表示数据下移；负数表示后面的数据往前移"""        
    if hasattr(df, '最新价'):
        series = df['最新价'].shift(window)
        return(series)
    else:
        print('dataframe 缺少最新价列')
        
 
def add_new_col(df, new_col_name, window):
    df[new_col_name] = get_window_shift_data(df, window)
    return(df)
    
def calc_window_close_to_open(df, window_list):
    window_arry = np.array(window_list)
    window_array_positive = window_arry[window_arry>0]
    window_array_negative = window_arry[window_arry<0]
    new_cols_dict_pos = {f'shift_{w}_last_price': w for w in window_array_positive}
    new_cols_dict_neg = {f'shift_{w}_last_price': w for w in window_array_negative}
    new_cols_dict=dict()
    new_cols_dict.update(new_cols_dict_pos)
    new_cols_dict.update(new_cols_dict_neg)
    for col, w in new_cols_dict.items():
        df = add_new_col(df, col, w)
        
    if new_cols_dict_pos[f'shift_{window_array_positive[0]}_last_price'] > new_cols_dict_pos[f'shift_{window_array_positive[1]}_last_price']:
        df['pre_close_to_open'] = df[f'shift_{window_array_positive[1]}_last_price'] - df[f'shift_{window_array_positive[0]}_last_price']
    else:
        df['pre_close_to_open'] = df[f'shift_{window_array_positive[0]}_last_price'] - df[f'shift_{window_array_positive[1]}_last_price']
        
      
    if new_cols_dict_neg[f'shift_{window_array_negative[0]}_last_price'] > new_cols_dict_neg[f'shift_{window_array_negative[1]}_last_price']:
        df['af_close_to_open'] = df[f'shift_{window_array_negative[1]}_last_price'] - df[f'shift_{window_array_negative[0]}_last_price']
    else:
        df['af_close_to_open'] = df[f'shift_{window_array_negative[0]}_last_price'] - df[f'shift_{window_array_negative[1]}_last_price']
    return(df)

def calc_corr(df, window_corr):
    df = df.dropna(subset=['pre_close_to_open', 'af_close_to_open'], axis=0)
    df[f'close_to_open_{window_corr}_corr'] = df['pre_close_to_open'].rolling(window_corr).corr(df['af_close_to_open'])
    
    return(df)

def plot_rolling_corr(df, cols_name_list, date, want_future, exchange_id):
    """画2个子图，一个是前滑动窗口涨跌额和后滑动窗口涨跌额，
    一个是相关系数的时序图"""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.02)
    
    #滑动窗口涨跌额
    fig.add_trace(go.Scatter(
        x = df.index,
        y = df[cols_name_list[0]],
        mode='lines',
        name= cols_name_list[0]
                             ), row=1, col=1)
    
    fig.add_trace(go.Scatter(
        x = df.index,
        y = df[cols_name_list[1]],
        mode='lines',
        name= cols_name_list[1]
                            ), row=1, col=1) 
    
    fig.add_trace(go.Scatter(
        x = df.index,
        y = df[cols_name_list[2]],
        mode='lines',
        name= cols_name_list[2]
                             ), row=2, col=1)
    
    
    fig.update_xaxes(
        tickformat='%H:%M:%S.%f',
        showgrid=True,
        gridcolor='LightPink',
        gridwidth=0.5
    )
    
    base_dir = ''.join( [exchange_id, "_", "滑动窗口相关性统计"])
    plot_name =''.join( [date, '_',want_future, '_','滑动窗口相关性统计']) 
    save_path = generate_save_file_path(base_dir, plot_name, '.html')
    fig.update_layout(height=1800, width=2000, title_text=plot_name)
    fig.write_html(save_path)
    fig.show()
    
        
    
    




if __name__=='__main__':
    exchange_id, future_list, date_list = get_config_future('plot_config.yaml')
    date_future_dict = {date:future_list for date in date_list}
    window_list = [-10,-1,1,10]
    window_corr = 20
    for date, date_values in date_future_dict.items():
        for want_future in date_values[:1]:
            df_resampled, df_md = preprocess_data(date, want_future, exchange_id, if_add_trade=False)
            df = calc_window_close_to_open(df_resampled, window_list)
            df = calc_corr(df, window_corr)
            #增加一条相关性均值曲线
            cols_name_list = ['pre_close_to_open', 'af_close_to_open', f'close_to_open_{window_corr}_corr']
            plot_rolling_corr(df, cols_name_list, date, want_future, exchange_id)
        
    