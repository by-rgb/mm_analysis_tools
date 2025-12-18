# -*- coding: utf-8 -*-
"""
Created on Tue Nov 28 15:35:29 2023
用铁男处理过的表再加工画图
@author: admin
"""
import numpy as np
import pandas as pd
import os
from datetime import datetime
import  matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
import warnings
warnings.filterwarnings('ignore')
import yaml
import re
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.offline as pyo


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

def get_config(yaml_file):
    with open(yaml_file, 'r') as f:
        context = yaml.safe_load(f)
    exchange_id = context['exchange_id']
    date = context['date']
    respond_list = context['respond_list'].split(' ')
    if_png = context['if_png']
    plot_opt_code = context['plot_opt_code_list'].split(' ')  if context['plot_opt_code_list'] else None
    inquiry_id = context['inquiry_id'].split(' ') if context['inquiry_id_list'] else None
    return exchange_id, date, respond_list, if_png, plot_opt_code, inquiry_id

def get_underlying(string):
    # extract_english_part_before_digits 默认该字符串中开头的是英文部分，然后是数字部分
    pattern = r'([A-Za-z]+)\d+'
    match = re.search(pattern, string)
    if match:
        return match.group(1)
    else:
        return None


def get_trade_sizes(symbol):
    trade_sizes = 0
    if get_underlying(symbol) in ['c','OI','ru', 'SR']:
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



def convert_logtime_to_datetime(logtime_str):
    date_str, time_parts = logtime_str.split(' ')
    hours, minutes, seconds_and_ms_us = time_parts.split(':')
    seconds, ms, us = seconds_and_ms_us.split('.')
    milliseconds = ms[:-2]
    microseconds = us[:-2]
    # Reformatting string to fit Python's datetime parsing
    formatted_time_str = f"{date_str} {hours}:{minutes}:{seconds}.{milliseconds}{microseconds}"
    return datetime.strptime(formatted_time_str, "%Y-%m-%d %H:%M:%S.%f")


def generate_save_file_path(directory_name, df_save_name, file_type):
    """相对路径保存输出结果"""
    if not os.path.exists(directory_name):
        os.makedirs(directory_name)
    save_path = os.path.join(directory_name, ''.join([df_save_name,file_type]))
    return(save_path)

def preprocess_file_data(df, respond_list):
    df['询价编号'] = df['询价编号'].apply(lambda x: x.split('#')[1])
    df['Future_contract'] = df['期权合约'].str[:5]
    df = df.loc[df['Future_contract'].isin(respond_list)]
    df = df.loc[df['询价编号'].str.isdigit()] # 筛选出有询价的合约
    df['datetime'] = df['消息时间'].apply(convert_logtime_to_datetime)
    df.set_index('datetime', inplace=True)
    cols = ['距离询价时间', '回应买价', '回应买手数','回应卖价', '回应卖手数','市场成交量', '市场成交金额','累计回应时长', '成交价', '成交手数']
    df[cols] = df[cols].apply(lambda x: pd.to_numeric(x, errors='coerce'))
    return(df)
    
 
def prepare_plot_data(df_temp):
    # 将数据按照时间的先后顺序重新排序之后，对每一行数据进行标注，
    # 以mark的值来代表每一行数据应该对应哪一个行情切片时间戳。所在行mark的值相同的，对应同一个切片。
    df_temp.sort_index(inplace=True)
    df_temp['行情时间戳'] = np.where(df_temp['消息类型'] !='收到询价', df_temp['行情时间戳'].replace('-',np.nan), df_temp['行情时间戳'])
    #df_temp['行情时间戳'] = df_temp['行情时间戳'].ffill().bfill()  #我们报价前应该收到行情切片的，这里缺行情切片
    df_temp['mark'] = np.where(df_temp['行情时间戳'].notna(), range(len(df_temp['行情时间戳'].notna())), np.nan)
    df_temp['mark'] = df_temp['mark'].ffill()
    return(df_temp)

def get_plot_md_data(df_temp):
    df_md_ = df_temp.loc[df_temp['消息类型']=='行情']
    return df_md_

def get_plot_quote_data(df_temp):
    """有可能交易日期末尾没有来得及报价
    """
    try:
        df_quote_ = df_temp.loc[df_temp['消息类型'].str.startswith('回应')]
        cancel_t = df_temp[df_temp['消息类型']=='回应撤单'].index.max() #最后一笔回应撤单时间
        # 一个询价编号可能对应多个回应报单，因为回应期内撤单之后重挂的单子都算回应报单
        quote_t = df_temp[df_temp['消息类型']=='回应报单'].index.max()
        # 撤单时间不能比报单时间早或者等于报单时间。
        cancel_t = cancel_t if cancel_t > quote_t else np.nan
        # 如果没有撤单，就到回应期结束，则回应撤单的时间为np.nan，而如果回应期还没结束，但是撤单了（最后一次撤单）说明我们已经完成了报单
        # 义务，可以撤单
        end_t = df_quote_.index.max() if pd.isna(cancel_t) else cancel_t #如果最后一笔还在报单已经到回应期结束了
        if end_t != cancel_t:
            print(f'回应结束时间 {end_t}')
        df_quote_ = df_quote_[df_quote_['回应买价'].notna()]
        df_quote_ = df_quote_.append(df_temp.loc[end_t,:])
        # TODO：why reset_index(drop=True)
        df_quote_.reset_index(drop=True, inplace=True)
    except Exception as e:
        print(f"The exception when preparing quote data:\n{e}")
        df_quote_ = df_temp.loc[df_temp['消息类型'].str.startswith('回应')]
    return df_quote_

def get_plot_trade_data(df_temp):
    df_trade_ = df_temp.loc[df_temp['消息类型']=='成交']
    return df_trade_

def merge_df(df_left, df_right, suffixes, on_col):
    df_ = pd.merge(df_left, df_right, on=on_col, how='outer', suffixes=suffixes)
    return(df_)

def add_md_cols(df_md_, sizes):
    # df_md_是以询价编号来分组的df
    df_md_['market_in_tick_vol'] = df_md_['市场成交量'].diff().fillna(0)
    df_md_['market_in_tick_turnover'] = df_md_['市场成交金额'].diff().fillna(0)
    df_md_['market_ap'] = np.where(df_md_['market_in_tick_vol']!=0, round(df_md_['market_in_tick_turnover']/(df_md_['market_in_tick_vol']*sizes),1), np.nan)         
    df_md_['回应中价'] = df_md_[['回应买价','回应卖价']].mean(axis=1)
    return df_md_

def merge_quote_to_md(df_md_, df_quote_, on_col):
    # suffixes: 分别给两个要merge的df的列名加上后缀，这个arg应该是一个tuple，第一个值对应第一个df的suffix
    df_md_plus = merge_df(df_md_, df_quote_,('','_报价'), on_col)#pd.merge(df_md_, df_quote_, on='行情时间戳',how='outer',suffixes=('','_报价'))
    df_md_plus[['回应买价_报价', '回应买手数_报价','回应卖价_报价','回应卖手数_报价']] = df_md_plus[['回应买价_报价', '回应买手数_报价','回应卖价_报价','回应卖手数_报价']].ffill()
    try:
        df_md_plus['datetime'] = df_md_plus['消息时间'].apply(convert_logtime_to_datetime)
    except:
        df_md_plus = df_md_plus[df_md_plus['消息时间_报价'].notna()]
        df_md_plus['datetime'] = df_md_plus['消息时间_报价'].apply(convert_logtime_to_datetime)   
    df_md_plus.set_index('datetime', inplace=True)
    q_start = df_md_plus[df_md_plus['消息时间_报价'].notna()].index.min()
    q_end = df_md_plus[df_md_plus['消息时间_报价'].notna()].index.max()
    return df_md_plus, q_start, q_end

def merge_trade_to_md(df_md_, df_trade_, on_col):
    df_md_plus = merge_df(df_md_, df_trade_,('','_交易'),on_col) #pd.merge(df_md_, df_trade_ , on='行情时间戳', how='outer', suffixes=('','_交易'))
    df_md_plus['datetime'] = df_md_plus['消息时间'].apply(convert_logtime_to_datetime)
    df_md_plus.set_index('datetime', inplace=True)
    
    return(df_md_plus)


def plot_inquiry_plotly(df_temp,date):
    df_temp = prepare_plot_data(df_temp)
    df_md_ = get_plot_md_data(df_temp)#df_temp.loc[df_temp['消息类型']=='行情']
    df_quote_ = get_plot_quote_data(df_temp)
    df_trade_ = get_plot_trade_data(df_temp)
    inquiry_time = (df_temp['消息时间'][0]).replace(':', '_')
    code = df_temp['期权合约'].unique()[0]
    
        
    sizes = get_trade_sizes(code)
    df_md_ = add_md_cols(df_md_, sizes)
   
    df_md_plus, q_start, q_end = merge_quote_to_md(df_md_, df_quote_, 'mark')
    
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True) 
    # 第一个子图：买一价和卖一价的折线图
    fig.add_trace(go.Scatter(x=df_md_plus.index, y=df_md_plus['回应买价'], mode='lines', name='买一价'), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_md_plus.index, y=df_md_plus['回应卖价'], mode='lines', name='卖一价'), row=1, col=1)
    
    fig.add_trace(go.Scatter(x=df_md_plus.index, y=df_md_plus['回应买价'],
                             mode='markers+text', name='买一量',
                             marker=dict(symbol='circle',size=10,color='pink'),
                             text=df_md_plus['回应买手数'],
                             textposition='middle left' # 标签的位置
                             ), row=1, col=1)
    fig.add_trace(go.Scatter(x=df_md_plus.index, y=df_md_plus['回应卖价'],
                             mode='markers+text', name='卖一量',
                             marker=dict(symbol='circle',size=10,color='blue'),
                             text=df_md_plus['回应卖手数'],
                             textposition='middle left' # 标签的位置
                             
                             ), row=1, col=1)
    try:
        df_quote_plus = df_md_plus.loc[q_start:q_end]
        #df_quote_plus[['回应买手数_报价','回应卖手数_报价']] = df_quote_plus[['回应买手数_报价','回应卖手数_报价']].astype(int)
        
        #报价
        fig.add_trace(go.Scatter(x=df_quote_plus.index, y=df_quote_plus['回应买价_报价']
                                 , mode='markers+text'
                                 , name='quote_bid_price'
                                 , marker=dict(symbol='star',size=8)
                                 , text = df_quote_plus['回应买价_报价']
                                 , textposition='bottom center'
                                 ), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_quote_plus.index, y=df_quote_plus['回应卖价_报价']
                                 , mode='markers+text'
                                 , name='quote_ask_price'
                                 , marker=dict(symbol='star',size=8)
                                 , text = df_quote_plus['回应卖价_报价']
                                 , textposition='top center'
                                 ), row=1, col=1)
    except:
        pass

    #df_md_plus = merge_trade_to_md(df_md_, df_trade_)
    #我们自己的成交
    try:
        
        #df_trade_ = df_trade_.loc[df_trade_['成交价_交易'].notna()]
        df_trade_['direction'] = df_trade_['成交方向'].astype(str).map({'卖': -1, '买': 1})
        df_trade_['trade_vol'] = df_trade_['direction'] * df_trade_['成交手数']
        df_trade_['trade_vol'] = df_trade_['trade_vol'].astype(int)
        fig.add_trace(go.Scatter(x=df_trade_[df_trade_['direction']==1].index
                                 , y=df_trade_[df_trade_['direction']==1]['成交价']
                                 , mode='markers+text'
                                 , marker=dict(symbol='triangle-up', size=18, color='green')
                                 , text=df_trade_[df_trade_['direction']==1]['trade_vol']
                                 , textposition='middle right'
                                 , textfont=dict(size=20,color='green')
                                 , name='self_buy'), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_trade_[df_trade_['direction']==-1].index
                                 , y=df_trade_[df_trade_['direction']==-1]['成交价']
                                 , mode='markers+text'
                                 , marker=dict(symbol='triangle-down', size=18, color='red')
                                 , text=df_trade_[df_trade_['direction']==-1]['trade_vol']
                                 , textposition='middle right'
                                 , textfont=dict(size=20,color='red')
                                 , name='self_sell'), row=1, col=1)
        fig.add_trace(go.Bar(x=df_trade_.index
                             , y=df_trade_['成交手数']
                             , name='self_buy_vol'
                             ), row=2, col=1)
    except:
        pass
    
    #市场成交
    try:
        df_m_trade = df_md_.loc[df_md_['market_ap'].notna()]
        df_m_trade['market_in_tick_vol'] = df_m_trade['market_in_tick_vol'].astype(int)
        fig.add_trace(go.Scatter(x=df_m_trade.index
                                 , y=df_m_trade['market_ap']
                                 , mode='markers+text'
                                 , marker=dict(symbol='square', size=15, color='gray')
                                 , text=df_m_trade['market_in_tick_vol']
                                 , textposition='middle right'
                                 , textfont=dict(color='gray',size=15)
                                 , name='market_trade'), row=1, col=1)
        fig.add_trace(go.Bar(x=df_m_trade.index
                             , y=df_m_trade['market_in_tick_vol']
                             , name='market_in_tick_vol'
                             ), row=2, col=1)
    except:
        pass

    fig.update_xaxes(
        tickformat='%H:%M:%S.%f',
        showgrid=True,
        gridcolor='LightPink',
        gridwidth=0.5
    )
    # 更新布局
   
    directory = ''.join([date, '_', '询价后30s行情图'])
    save_plot_name = ''.join([code,'_', inquiry_time,'_', '询价后30s行情图'])
    save_plot_path = generate_save_file_path(directory, save_plot_name, '.html')
    fig.update_layout(height=1800, width=2000, title_text=save_plot_name)
    fig.write_html(save_plot_path)
    fig.show()
        
    
    


def plot_one_inquiry(df_temp,date):
    df_temp = prepare_plot_data(df_temp)
    df_md_ = get_plot_md_data(df_temp)#df_temp.loc[df_temp['消息类型']=='行情']
    #有行情才画图
    
    #""""""
    code = df_temp['期权合约'].unique()[0]
    sizes = get_trade_sizes(code)
    df_md_ = add_md_cols(df_md_, sizes)
    
    df_quote_ = get_plot_quote_data(df_temp)
    df_trade_ = get_plot_trade_data(df_temp)
    inquiry_time = (df_temp['消息时间'][0]).replace(':', '_')
    
    df_md_plus, q_start, q_end = merge_quote_to_md(df_md_, df_quote_, 'mark')
    #break
    #定义画图函数
    fig, ax = plt.subplots(2,1, figsize=(50,40), sharex=True)
    #市场行情
    ax[0].plot(df_md_plus.index, df_md_plus['回应买价'], label='市场bid1价',marker = 'o', linewidth = 4, markersize=10, color='pink')
    ax[0].plot(df_md_plus.index, df_md_plus['回应卖价'], label='市场ask1价',marker = 'o', linewidth = 4, markersize=10, color='blue')
    ax[0].plot(df_md_plus.index, df_md_plus['回应中价'], label='市场中价',marker = 'o', linewidth = 4, markersize=10, color='lightgray')
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S:%f'))
    #ax[0].xaxis.set_major_locator(mdates.MillisecondLocator(interval=500))
    #添加一档行情标注、报价标注、成交标注
    # 一档
    fontsize=20
    try:
        df_quote_plus = df_md_plus.loc[q_start:q_end]
        df_quote_plus[['回应买手数_报价','回应卖手数_报价']] = df_quote_plus[['回应买手数_报价','回应卖手数_报价']].astype(int)
        
        #报价
        for idx, row in df_quote_plus.iterrows():
            xytext_bid = (-15,-15)
            xytext_ask = (15, 15)
            y_lim = ax[0].get_ylim()
            if  row['回应卖价_报价']> y_lim[1] * 0.9:  # 接近上边界
                xytext_ask = (15, 10)
                va = 'top'
            elif row['回应买价_报价'] < y_lim[0] * 1.1:  # 接近下边界
                xytext_bid = (-15, -5)
                va = 'bottom'
            ax[0].annotate(f'{row["回应买手数_报价"]}@{row["回应买价_报价"]}', (idx, row['回应买价_报价']),
                     textcoords="offset points", xytext=xytext_bid, ha='center', color='pink', fontsize=fontsize, clip_on=False)
            
            ax[0].annotate(f'{row["回应卖手数_报价"]}@{row["回应卖价_报价"]}', (idx, row['回应卖价_报价']),
                     textcoords="offset points", xytext=xytext_ask, ha='center', color='blue', fontsize=fontsize, clip_on=False)
    except:
        pass
    
    #成交
    df_md_plus = merge_trade_to_md(df_md_, df_trade_, 'mark')
    #我们自己的成交
    try:
        df_trade_plus = df_md_plus.loc[df_md_plus['成交价_交易'].notna()]
        df_trade_plus['direction'] = df_trade_plus['成交方向_交易'].astype(str).map({'卖':-1,'买':1})
        df_trade_plus['trade_vol'] = df_trade_plus['direction'] * df_trade_plus['成交手数_交易']
        df_trade_plus['trade_vol'] = df_trade_plus['trade_vol'].astype(int)
        arrow_style = "fancy,head_length=0.6,head_width=0.2"
        for idx, row in df_trade_plus.iterrows():
            if row['成交方向_交易']=='买':
                marker = '^'
                color = 'green'
                xytext = (-10,-30)
            elif row['成交方向_交易']=='卖':
                marker = 'v'
                color = 'red'
                xytext = (10, 30)
            ax[0].annotate(f'{row["trade_vol"]}@{row["成交价_交易"]}', (idx, row['成交价_交易']),
                     textcoords="offset points", xytext=xytext, ha='center', color=color, 
                     fontsize=fontsize, arrowprops=dict(arrowstyle=arrow_style, color='black', clip_on=False)
                     )
                         
            ax[0].plot(idx,row['成交价_交易'], marker=marker, markersize=15, color=color)
    except:
        pass
    
    #市场成交
    try:
        df_m_trade = df_md_plus.loc[df_md_plus['market_ap'].notna()]
        df_m_trade['market_in_tick_vol'] = df_m_trade['market_in_tick_vol'].astype(int)
        for idx, row in df_m_trade.iterrows():
            xytext = (0, 40)
            ax[0].annotate(f'{row["market_in_tick_vol"]}@{row["market_ap"]}', (idx, row['market_ap']),
                     textcoords="offset points", xytext=xytext, ha='center',
                     fontsize=fontsize, arrowprops=dict(arrowstyle=arrow_style, color='black')
                     )    
    except:
        pass
    
    
    ax1 = ax[0].twinx()
    # 在第二轴上绘制两组柱状图
    #dates = mdates.date2num(df_md_plus.index)  # 转换为Matplotlib理解的数值格式
    ax1.bar(df_md_plus.index, df_md_plus['market_in_tick_vol'], width=0.000001, alpha=0.4, color='gray', label='Market Volume')
    ax1.bar(df_md_plus.index, df_md_plus['成交手数_交易'], width=0.000001, alpha=0.6, color='lightgray', label='Our Volume')
    
    ax1.set_ylabel('成交量', color='k', fontsize=fontsize)
    ax1.legend(loc='upper right')
    ax[0].set_ylabel('价格', color='k', fontsize=fontsize)
    ax[0].legend(loc='upper left')
    
    
    ax[1].plot(df_md_plus.index, df_md_plus['回应卖手数'], label='市场ask1量',marker = 'o', linewidth = 4, markersize=10)
    ax[1].plot(df_md_plus.index, df_md_plus['回应买手数'], label='市场bid1量',marker = 'o', linewidth = 4, markersize=10)
    ax[1].set_ylabel('报单量', fontsize=fontsize)
    ax[1].legend()
       
    
    # 自动调整X轴标签
    #fig.autofmt_xdate()
    plt.tight_layout()
    
    directory = ''.join([date, '_', '询价后30s行情图'])
    save_plot_name = ''.join([code,'_', inquiry_time,'_', '询价后30s行情图'])
    save_plot_path = generate_save_file_path(directory, save_plot_name, '.png')
    plt.savefig(save_plot_path, dpi=200)
    # plt.show()
    
def respond_plot(df,date, plot_opt_code_list, inquiry_id_list, if_png):
    if plot_opt_code_list:
        for opt_code in plot_opt_code_list:
            df_plot = df.query(f"期权合约=='{opt_code}'")
            
            for inquiry_id in df_plot['询价编号'].unique():
                df_temp = df.query(f"询价编号=='{inquiry_id}'")
                plot_fun = plot_inquiry_plotly if not if_png else plot_one_inquiry
                plot_fun(df_temp,date)
    elif inquiry_id_list:
        for inquiry_id in inquiry_id_list:
            df_temp = df.query(f"询价编号=='{inquiry_id}'")
            plot_fun = plot_inquiry_plotly if not if_png else plot_one_inquiry
            plot_fun(df_temp,date)
            
    else:
        # 每一个询价编号对应几种消息类型：
        # 正常回应：收到询价 - 回应报单 - 回应撤单 - 回应期结束
        # 做一幅图仅需要一次询价的信息，即一个询价编号对应的所有的行即可
        for inquiry_id in df['询价编号'].unique():
            df_temp = df.query(f"询价编号=='{inquiry_id}'")
            plot_fun = plot_inquiry_plotly if not if_png else plot_one_inquiry
            plot_fun(df_temp,date)

if __name__=='__main__':
    
    exchange_id, date, respond_list, if_png, plot_opt_code_list, inquiry_id_list = get_config('respond.yaml')
    
    base_dir = os.path.normpath(os.path.join(os.getcwd(), '../../../', 'FutureData', 'qwin_level5_tick', exchange_id))
    directory = os.path.join(base_dir,f'{date}_respond',f'{date}_respond.csv')
    
    df = pd.read_csv(directory)
    df.to_csv(directory, index=False, encoding='utf-8-sig')
    df = preprocess_file_data(df, respond_list)
    respond_plot(df, date, plot_opt_code_list, inquiry_id_list, if_png)
    

    
            
                    
 