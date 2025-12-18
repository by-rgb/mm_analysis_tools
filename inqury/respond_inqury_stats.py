 # -*- coding: utf-8 -*-
"""
Created on Fri Oct 20 21:58:48 2023

@author: admin
"""
import numpy as np
import pandas as pd
import  matplotlib.pyplot as plt
import os
import re
import yaml 
import requests
from io import BytesIO
from datetime import datetime,timedelta
from future_speculate.functions import setting_font

setting_font()

import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


def get_underlying(string):
    # extract_english_part_before_digits 默认该字符串中开头的是英文部分，然后是数字部分
    pattern = r'([A-Za-z]+)\d+'
    match = re.search(pattern, string)
    if match:
        return match.group(1)
    else:
        return None


def get_trade_sizes(symbol):
    if get_underlying(symbol) in ['c','OI','ru']:
        trade_sizes = 10
    elif get_underlying(symbol) in ['PK']:
        trade_sizes = 5
    elif get_underlying(symbol) in ['jm']:
        trade_sizes = 60
    elif get_underlying(symbol) in ['j']:
        trade_sizes = 100 
    else:
        print('underlying not found, pls check')
    return(trade_sizes)



def list_all_files(directory):
    file_list = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            file_list.append(os.path.join(root, file))
    return file_list



def convert_logtime_to_datetime(logtime_str):
    date_str, time_parts = logtime_str.split(' ')
    hours, minutes, seconds_and_ms_us = time_parts.split(':')
    seconds, ms, us = seconds_and_ms_us.split('.')
    milliseconds = ms[:-2]
    microseconds = us[:-2]
    
    # Reformatting string to fit Python's datetime parsing
    formatted_time_str = f"{date_str} {hours}:{minutes}:{seconds}.{milliseconds}{microseconds}"
    return datetime.strptime(formatted_time_str, "%Y-%m-%d %H:%M:%S.%f")

def add_inqury_info(df_left, df_right, time_inqury_dict):
    if time_inqury_dict:
        for d1, d2 in time_inqury_dict.items():
            df_left.loc[d1,['timestamp_inqury','Code', 'ForQuoteSysID']] = df_right.loc[d2,['timestamp','Code','ForQuoteSysID']].values
            df_left.loc[d1,'if_inqury'] = 1
            df_left.loc[d1,['timestamp_inqury']] = df_left.loc[d1,['timestamp_inqury']].apply(convert_logtime_to_datetime)
    return(df_left)

def add_quote_info(df_left, df_right, time_quote_dict):
    if time_quote_dict:
        for d1, d2 in time_quote_dict.items():
            df_left.loc[d1,['timestamp_quote','AskPrice_quote','BidPrice_quote']] = df_right.loc[d2,['timestamp','AskPrice','BidPrice']].values
            
            df_left.loc[d1,['timestamp_quote']] = df_left.loc[d1,['timestamp_quote']].apply(convert_logtime_to_datetime)
    return(df_left)

def add_trade_info(df_left, df_right, time_trade_dict):
    if time_trade_dict:
        for d1, d2 in time_trade_dict.items():
            df_left.loc[d1,['timestamp_trade','OrderSysID', 'Price', 'TradeID', 'Vol','instrumentid', '买卖', '备兑', '开平']] = df_right.loc[d2,\
                                                                                                                                      ['timestamp','OrderSysID', 'Price', 'TradeID', 'Vol','instrumentid', '买卖', '备兑', '开平']].values
            
            df_left.loc[d1,['timestamp_trade']] = df_left.loc[d1,['timestamp_trade']].apply(convert_logtime_to_datetime)
            df_left.loc[d1,'if_trade'] = 1 
    return(df_left)

def add_future_info(df_future):
    df_future['calendar_date'] = df_future.index.date
    df_future['calendar_date'] = df_future['calendar_date'].apply(lambda x: datetime.strftime(x, '%Y%m%d'))
    df_future['MidPrice'] = df_future[['标的ask价','标的bid价']].mean(axis=1)
    return(df_future)
    
    
def get_merge_index(df_left, df_right):
    """ 左表是收集的行情表，右表是需要插入的表"""
    find_time_dict = dict()
    insert_time_dict = dict()
    for d in df_right.index:
        try:
            idxmin_dt = df_left[(df_left.index>d)].index[0]
        except:
            print("行情收集有误")
        
        if (idxmin_dt - d) > pd.Timedelta('500ms'):
            insert_time_dict[d] = d             #在行情表添加询价的时间戳，行情数据ffill
        else:
            find_time_dict[idxmin_dt] = d
    return(find_time_dict, insert_time_dict)

def ex_spread(x, x_percent, constant):
    return(np.maximum(x * x_percent, constant))


def get_etf_spread(ask_price, opt_code):
    """
    计算花生油和菜油的交易所宽度。
    参数:
    - ask_price: 询价
    - opt_code: 产品代码，'OI' 开头代表花生油，'PK' 开头代表菜油
    返回值:
    - 交易所宽度或 np.nan
    """
    ask_price = float(ask_price)
    thresholds = []
    # 设置价格阈值和对应的参数
    if opt_code.startswith('OI'):
        thresholds = [(0, 150, 0.14, 15),
                      (150, 300, 0.12, 21),
                      (300, 600, 0.1, 36),
                      (600, 1200, 0.1, 36),
                      (1200, float('inf'), 0.06, 96)]
    elif opt_code.startswith('PK'):
        thresholds = [(0, 100, 0.14, 10),
                      (100, 200, 0.12, 14),
                      (200, 400, 0.1, 24),
                      (400, 800, 0.08, 40),
                      (800, float('inf'), 0.06, 64)]
    elif opt_code.startswith("SR"):
        thresholds = [(0, 50, 0.14, 6),
                      (50, 150, 0.12, 7),
                      (150, 350, 0.1, 18),
                      (350, 500, 0.08, 35),
                      (500, float('inf'), 0.06, 40)]
    else:
        return np.nan

    # 遍历阈值，找到合适的参数并计算
    for lower_limit, upper_limit, percentage, fixed_value in thresholds:
        if lower_limit <= ask_price < upper_limit:
            return ex_spread(ask_price, percentage, fixed_value)
    



def read_inqury(inqury_list):
    dflist = []
    for inqury_file in inqury_list:
        if inqury_file.endswith('allinqury.csv'):
            df1 = pd.read_csv(inqury_file)
            df1['Code'] = df1['Code'].apply(lambda x:x.split(":")[1])
            df1['datetime'] = df1['timestamp'].apply(convert_logtime_to_datetime)
            dflist.append(df1)
    df = pd.concat(dflist)
    df.set_index('datetime',inplace=True)
    #df.loc[df2['datetime'].values, 'ourinqury'] = 1
    df = df.sort_index()
    return(df)
        
def read_same_style_file(quote_list):
    """俩文件格式一样"""
    dflist = []
    for file in quote_list:
        df1 = pd.read_csv(file, error_bad_lines=False, warn_bad_lines=True)
        dflist.append(df1)
    df = pd.concat(dflist)
    df['datetime'] = df['timestamp'].apply(convert_logtime_to_datetime)
    df.set_index('datetime',inplace=True)
    df = df.sort_index()
    return(df)    




def read_file(directory, date):
    pattern = r'[A-Z]{2}\d{3}'

    all_files = list_all_files(directory)
    file_md = [file for file in all_files if '收取行情' in file]
    file_inqury = [file for file in all_files if file.endswith('allinqury.csv')]  #市场询价 包括自己询价
    file_quote = [file for file in all_files if file.endswith('insert_order.csv')]  #分花生和菜油
    file_trade = [file for file in all_files if file.endswith('RtnTrade.csv')] # 分花生和菜油
    
    file_future = [file for file in all_files if re.search(pattern, file)]
    return(file_inqury, file_quote, file_trade, file_md, file_future)

def get_md_file_dict(file_md_):
    code_md_list = []
    file_md_dict = dict()
    for file in file_md_:
        try:
            df_md = pd.read_csv(file)
            optcode = df_md['instrumentid'].iloc[0]
            code_md_list.append(optcode)
            file_md_dict[optcode] = file
        except:
            print(file)
    return(file_md_dict, code_md_list)




def merge_info_to_md(md_path, df_inqury, df_quote, df_trade, code):

    df_md = pd.read_csv(md_path)
    df_md.drop_duplicates(subset=['timestamp'], inplace=True)
    
    
    df_md['datetime'] = df_md['timestamp'].apply(convert_logtime_to_datetime)
    df_md.set_index('datetime', inplace=True)
    md_columns = df_md.columns
    
    # 添加询价记录
    df_inqury_ = df_inqury[df_inqury['Code']==code]    #对应行情标的 的询价记录
    
    find_time_inqury, insert_time_inqury = get_merge_index(df_md, df_inqury_) 
    df_md[['timestamp_inqury','if_inqury','Code', 'ForQuoteSysID']] = np.nan
       
    df_md = add_inqury_info(df_md, df_inqury_, find_time_inqury)
    df_md = add_inqury_info(df_md, df_inqury_, insert_time_inqury)
       
    #添加报价记录
    df_quote_ = df_quote[df_quote['instrumentid']==code]
    
    find_time_quote, insert_time_quote = get_merge_index(df_md, df_quote_)
    df_md[['timestamp_quote','AskPrice_quote','BidPrice_quote']] = np.nan
  
    df_md = add_quote_info(df_md, df_quote_, find_time_quote)
    df_md = add_quote_info(df_md, df_quote_, insert_time_quote)
        
    
    #添加交易记录
    df_trade_ = df_trade[df_trade['instrumentid']==code]
    
    find_time_trade, insert_time_trade = get_merge_index(df_md, df_trade_)
    df_md[['timestamp_trade','if_trade','OrderSysID', 'Price', 'TradeID', 'Vol','instrumentid', '买卖', '备兑', '开平']] = np.nan
    df_md = add_trade_info(df_md, df_trade_, find_time_trade)
    df_md = add_trade_info(df_md, df_trade_, insert_time_trade)
    
    df_md = df_md.sort_index()
    df_md[md_columns] = df_md[md_columns].fillna(method='ffill')

    return(df_md)

def get_range_md(df_md, start_d, delta_s = 30):
    end_d = start_d + timedelta(seconds= delta_s) 
    df_temp = df_md.loc[start_d:end_d]
    return(df_temp)

def stats_one_inqury(df_md, df_inqury, code ):
    df_inqury_ = df_inqury.loc[df_inqury['Code']==code]
    colnames = ['timestamp_inqury','market_time_spread(s.ms)','market_stable_t_spread','out_e_time_spread(s.ms)','quote_time_spread(s.ms)',\
                'max_market_spread','min_market_spread','market_spread_list','midprice_list','max_quote_spread','min_quote_spread','e_spread',\
                    'trade_time_spread(s.ms)', 'market_vol_before_trade','our_trade_vol','our_average_price','market_vol_after_trade', 'vol_within_30s',\
                        'average_price_within_30s','num_mspread_mm','num_espread_mm','ask_num_list','bid_num_list']
    df_opt = pd.DataFrame()
    for d in df_inqury_.index:

        df_temp = get_range_md(df_md, d)   
        df_temp[['Code','if_inqury','timestamp_inqury']] = df_temp[['Code','if_inqury','timestamp_inqury']].fillna(method='ffill')
        df_temp = df_temp.loc[df_temp.index>df_temp['timestamp_inqury']]   #插入询价时间戳
        df_temp['市场宽度'] = df_temp['市场ask1价']-df_temp['市场bid1价']
        
        try:
            df_temp['交易所宽度'] = df_temp.apply(lambda row: get_etf_spread(row['市场bid1价'], row['Code']), axis=1)
        except:
            df_temp['交易所宽度'] = np.nan
            
        df_temp['报价宽度']  = df_temp['AskPrice_quote'] - df_temp['BidPrice_quote']
        df_temp[['市场ask1量','市场bid1量']] = df_temp[['市场ask1量','市场bid1量']].fillna(0)
        df_temp['报价交易商数量'] = (np.minimum(df_temp['市场ask1量'], df_temp['市场bid1量'])/3)
        df_temp['市场_询价时间'] = (df_temp.index - df_temp['timestamp_inqury']).apply(lambda x:x.total_seconds())
        df_temp['市场中价'] = df_temp[['市场ask1价','市场bid1价']].mean(axis=1)
        df_temp['市场宽度变动'] = df_temp['市场宽度'].diff().abs()
        df_temp['市场中价变动'] = df_temp['市场中价'].diff().abs()
        
        
        df_temp1 = df_temp[(df_temp['市场ask1价']!=0)&(df_temp['市场bid1价']!=0)]   #市场至少有盘口
        
        c_con = np.where(df_temp1['市场宽度']<=df_temp1['交易所宽度'])[0]
        #print(c_con)
        
        time1 = df_temp1.iloc[c_con,:]['市场_询价时间'].min()  #过了几秒市场开始报价
       
        #价差变动超过一个tick 或者 中价变动超过一个tick 的时间
        time_add1 = df_temp1[(df_temp1['市场宽度']< df_temp1['交易所宽度'])&((df_temp1['市场宽度变动']>0.5)|(df_temp1['市场中价变动']>0.5))]['市场_询价时间'].min()
        num_mm1 = df_temp1[df_temp1['市场宽度']<df_temp1['交易所宽度']]['报价交易商数量'].min() # 市场宽度的做市商数       
        num_mm2 = df_temp1[df_temp1['市场宽度']==df_temp1['交易所宽度']]['报价交易商数量'].min() #交易所宽度的做市商数
        time2 = df_temp1[df_temp1['市场宽度']>df_temp1['交易所宽度']]['市场_询价时间'].min()
        
        
        #有合理报价后的市场宽度和市场中价
        etf_spread = df_temp1.iloc[c_con,:]['交易所宽度'].unique()
        market_spread_list = df_temp1.iloc[c_con,:]['市场宽度'].to_list()
        midprice_list = df_temp1.iloc[c_con,:]['市场中价'].to_list()
        ask_num_list = df_temp1.iloc[c_con,:]['市场ask1量'].to_list()
        bid_num_list = df_temp1.iloc[c_con,:]['市场bid1量'].to_list()
        mspread_max = df_temp1.iloc[c_con,:]['市场宽度'].max()
        mspread_min = df_temp1.iloc[c_con,:]['市场宽度'].min()
        #处理报价
        time3, quote_spread_max,quote_spread_min = stats_quote(df_temp1)
       
        
        #处理交易部分
        
        time4, vol_before_trade, vol_our_trade, our_average_price, vol_after_trade, vol_within_30s, average_price_within_30s= stats_trade(df_temp)    
        stats_list = [d,  time1, time_add1, time2, time3, mspread_max, mspread_min, market_spread_list, midprice_list, quote_spread_max, quote_spread_min, etf_spread,\
                      time4, vol_before_trade, vol_our_trade,our_average_price, vol_after_trade, vol_within_30s, average_price_within_30s,  num_mm1, num_mm2, ask_num_list, bid_num_list]
        temp_stats = pd.DataFrame(columns=colnames)
        temp_stats.loc[0,:] = stats_list
        df_opt = df_opt.append(temp_stats)
    df_opt.insert(0,'Code',code)
    return(df_opt)

def stats_quote(df_temp1):
    
    try:
        #如果有回应
        dff_temp = df_temp1.dropna(subset='timestamp_quote')
        dff_temp['timestamp_quote'] = pd.to_datetime(dff_temp['timestamp_quote'],format = "%Y-%m-%d %H:%M:%S.%f")
        time3 = (dff_temp['timestamp_quote']-dff_temp['timestamp_inqury']).min().total_seconds()  #过几秒开始挂单
    except:
        time3 = np.nan #没有回应
    quote_spread_max = dff_temp['报价宽度'].max()
    quote_spread_min = dff_temp['报价宽度'].min()
    return(time3, quote_spread_max, quote_spread_min)







def stats_trade(df_temp):
    df_temp['shift市场成交量']  = df_temp['市场成交量'].shift(1)
    df_temp['after市场成交量'] =  df_temp['市场成交量'].shift(-1)
    df_temp_trade = df_temp[df_temp['if_trade'].notna()]
    
    df_temp_trade['our_trade_vol'] = df_temp_trade['买卖'].astype(int).map({0:1,1:-1}) *df_temp_trade['Vol'].astype(int)
    df_temp_trade['our_trade_cost'] = df_temp_trade['Price'] * df_temp_trade['our_trade_vol']
    our_average_price = df_temp_trade['our_trade_cost'].sum()/ df_temp_trade['our_trade_vol'].sum() if df_temp_trade['our_trade_vol'].sum()!=0 else np.nan
    if not df_temp_trade.empty:  
        #成交之前的成交量，30s内的成交量，初次成交的时间间隔
        df_temp_trade['timestamp_trade'] = pd.to_datetime(df_temp_trade['timestamp_trade'])             
        time4 = (df_temp_trade['timestamp_trade'] - df_temp_trade['timestamp_inqury']).min().total_seconds()     
    else:
        time4 = np.nan  #没有成交    
    vol_before_trade = df_temp_trade['shift市场成交量'].unique()
    vol_our_trade = df_temp_trade['our_trade_vol'].to_list()
    vol_after_trade = df_temp_trade['after市场成交量'].to_list()
    try:
        #添加市场成交均价，和市场成交量
        vol_within_30s = (df_temp['市场成交量'][-1] - df_temp['市场成交量'][0])
        turnover_within_30s = (df_temp['市场成交金额'][-1] - df_temp['市场成交金额'][0])
    except:
        vol_within_30s = np.nan 
        turnover_within_30s = np.nan
    average_price_within_30s = round(turnover_within_30s/vol_within_30s,2)
    return(time4, vol_before_trade, vol_our_trade, our_average_price, vol_after_trade, vol_within_30s, average_price_within_30s)

def process_plot_df(df_temp_,code):
    """
    df_temp_是30秒行情切片，要添加字段，市场成交均价和成交量；
    我们自己成交的成交量和成交价，
    每个切片上都有报价数据填充,若报价没有变动即没有行情切片推送，默认前面的报价数据ffill,
      但是可能和事实不一样，我们有可能报单撤了之后没有再报这就不清楚了
    """
    sizes = get_trade_sizes(code)
    df_temp_[['AskPrice_quote','BidPrice_quote']] = df_temp_[['AskPrice_quote','BidPrice_quote']].ffill()
    df_temp_['Code'] = df_temp_['Code'].fillna(method='ffill')
    df_temp_['trade_sizes'] = sizes
    df_temp_['市场中价'] = df_temp_[['市场ask1价','市场bid1价']].mean(axis=1)
    #添加市场成交信息
    df_temp_['market_in_tick_vol'] = (df_temp_['市场成交量'] - df_temp_['市场成交量'].shift()).fillna(0)
    df_temp_['market_in_tick_turnover'] = (df_temp_['市场成交金额'] - df_temp_['市场成交金额'].shift()).fillna(0)
    df_temp_['market_average_price'] = np.where(df_temp_['market_in_tick_vol']!=0, round(df_temp_['market_in_tick_turnover']/(df_temp_['market_in_tick_vol']* df_temp_['trade_sizes']),1), np.nan)
    
    return(df_temp_)
    


def plot_after_inqury(df_temp_, date, code):
    """df_temp_ 就是针对每次询价提取的30s行情切片, 还要添加spread 图片"""
    df_temp_ = process_plot_df(df_temp_,code)
    inqury_time = str(df_temp_['timestamp_inqury'][0]).replace(':','_')
    df_temp_ = df_temp_[(df_temp_['市场ask1价']!=0)&(df_temp_['市场bid1价']!=0)]
    
    fig, ax = plt.subplots(3, 1, figsize=(50,40), sharex=True)
    
    ax[0].plot(df_temp_.index, df_temp_['市场ask1价'], label='市场ask1价',marker = 'o', linewidth = 4, markersize=10, color='blue')
    ax[0].plot(df_temp_.index, df_temp_['市场bid1价'], label='市场bid1价', marker='o', linewidth = 4, markersize=10, color='lightblue')
    ax[0].plot(df_temp_.index, df_temp_['市场中价'], label='市场中价', marker='o', linewidth = 4, markersize=10, color='lightgray')
    df_quote_ = df_temp_[df_temp_['AskPrice_quote'].notna()]
    try:    
        ax[0].plot(df_quote_.index, df_quote_['AskPrice_quote'], '*', label = '报卖价', markersize=20, color='blue')
        ax[0].plot(df_quote_.index, df_quote_['BidPrice_quote'], '*', label = '报买价', markersize=20, color='lightblue')
    except:
        pass
    df_trade_ = df_temp_[df_temp_['timestamp_trade'].notna()]
    try:
        df_trade_['买卖'] = df_trade_['买卖'].astype(int)
        df_trade_['direction'] = df_trade_['买卖'].map({0:1,1:-1}) # 0买，1卖 重新映射
        df_trade_['vol'] = df_trade_['Vol'] * df_trade_['direction']
        fontsize=20
        
        for idx, row in df_trade_.iterrows():
            trade_price = row['Price']
            trade_volume = int(row['vol'])
            trade_type = row['买卖']  # 假设你有一个列来区分买卖成交
            market_ap = row['market_average_price']
            market_vol = int(row['market_in_tick_vol'])
            # 根据成交类型设置箭头方向和颜色
            arrow_style = "fancy,head_length=0.4,head_width=0.2"
            if trade_type == 0:  # 假设 0 表示买
                xytext = (-50, -40)
                market_xytext = (40,-20) # 水平向右移动文本位置
                color ='green'
                marker = '^'
            else:  # 卖
                xytext = (-50, 40)
                market_xytext = (40,20) # 水平向右移动文本位置
                color = 'red'
                marker = 'v'
    
            # 添加标注
            ax[0].annotate(f'Ours:{trade_volume}@{trade_price}',
                           (idx, trade_price),
                           textcoords="offset points",
                           xytext=xytext,
                           ha='center',
                           fontsize = fontsize,
                           arrowprops=dict(arrowstyle=arrow_style, color=color))
            
            
            ax[0].annotate(f'Market:{market_vol}@{market_ap}',
                   (idx, market_ap),
                   textcoords="offset points",
                   xytext=market_xytext,
                   ha='center',
                   fontsize = fontsize,
                   arrowprops=dict(arrowstyle=arrow_style, color=color))   
            ax[0].plot(idx, trade_price, marker=marker, color=color, markersize=10)
    except:
        pass
    #ax[0].set_xlabel('时间')
    ax[0].set_ylabel('价格')
    code = df_temp_['Code'].unique()[0]
    
    ax[0].set_title(code+' '+inqury_time + ' 询价30s内行情')
    ax[0].legend()
    
    ax[1].plot(df_temp_.index, df_temp_['市场ask1量'], label='市场ask1量',marker = 'o', linewidth = 4, markersize=10)
    ax[1].plot(df_temp_.index, df_temp_['市场bid1量'], label='市场bid1量',marker = 'o', linewidth = 4, markersize=10)
    ax[1].set_ylabel('报单量')
    ax[1].legend()
    
    
    bar_width = 0.000001
    ax[2].bar(df_temp_.index, df_temp_['市场成交量'], width = bar_width ,label='成交量')  
    ax[2].set_xlabel('时间')
    ax[2].set_ylabel('市场成交量')
    ax[2].legend()
    plt.tight_layout()  # 调整布局，确保标签不被裁剪
    
    dictionary = date +'_' + '询价后30秒行情图'
    if not os.path.exists(dictionary):
        os.makedirs(dictionary) 
    
    
    # 保存图为PNG格式
    file_name = os.path.join(dictionary, code + ' ' +inqury_time  + '30s行情' + '.png')
    plt.savefig(file_name)
    plt.show()

def plot_quote_trade_time_spread(df_total):
    df_plot = df_total[df_total['trade_after_quote_time_spread'].notna()]
    df_plot_gp = df_plot.groupby(['Date','Future_contract'])[['K','trade_after_quote_time_spread','CP']]
    for idx_  in df_plot_gp.groups:
        temp_df = df_plot_gp.get_group(idx_)
        plt.figure(figsize = (20,12))
        sns.boxenplot(data = temp_df, x='K', y='trade_after_quote_time_spread', hue ='CP')
        xlabels = sorted(temp_df['K'].unique())
        ind = range(len(xlabels))
        plt.title(idx_[0]+ '_'+ idx_[1]+'_'+'报价后间隔 xx 秒成交')
        plt.xticks(ind[::2], xlabels[::2], rotation=70)
        plt.ylabel("报价间隔成交秒数")
        plt.xlabel('执行价')
        plt.tight_layout()
        if not os.path.exists('询价统计'):
            os.makedirs('询价统计')
        plot_name = os.path.join('询价统计', idx_[0]+ '_'+ idx_[1]+'_'+"报价后成交间隔时间_箱型图" + '.png') 
        plt.savefig(plot_name)
        plt.show()
        
def plot_our_trade_vol_percent(df_total, plot_our_trade = True):
    df_plot = df_total[df_total['our_trade_vol/range_trade_vol%'].notna()]
    df_plot = df_plot[df_plot['quote_time_spread(s.ms)'].notna()]   #回应后成交的
    df_plot_gp = df_plot.groupby(['Date','Future_contract'])[['K','CP','our_trade_vol/range_trade_vol%']]
    for idx_ in df_plot_gp.groups:
        temp_df = df_plot_gp.get_group(idx_)
        plt.figure(figsize=(20,12))
        sns.boxenplot(data=temp_df, x='K', y='our_trade_vol/range_trade_vol%', hue='CP')
        plt.title("回应成交占前后间隔成交的%")
        plt.xlabel("执行价")
        plt.ylabel('百分比%')
        plt.tight_layout()
        if not os.path.exists('询价统计'):
            os.makedirs('询价统计')
        plot_name = os.path.join('询价统计', "回应成交占前后间隔成交百分比_箱型图" + '.png') 
        plt.savefig(plot_name)
        plt.show()
    if plot_our_trade:
        df_plot_  = df_plot[df_plot['our_trade_vol/range_trade_vol%']==100.]
        df_plot_gp_ = df_plot_.groupby(['Date', 'Future_contract'])[['K','CP','our_trade_vol/range_trade_vol%']]
        for idx_ in df_plot_gp_.groups:
            temp_df = df_plot_gp_.get_group(idx_)
            plt.figure(figsize=(20, 12))
            sns.boxenplot(data=temp_df, x='K', y='our_trade_vol/range_trade_vol%', hue='CP')
            plt.title("回应只有我们成交")
            plt.xlabel("执行价")
            plt.ylabel('百分比%')
            plt.tight_layout()
            if not os.path.exists('询价统计'):
                os.makedirs('询价统计')
            plot_name = os.path.join('询价统计', "回应只有我们成交_箱型图" + '.png') 
            plt.savefig(plot_name)
            plt.show()
            
            
    
def plot_mspread_espread_percent(df_total):    
    df_plot_gp = df_total.groupby(['Date','Future_contract'])[['K', 'CP', 'mspread/espread']]
    for idx_ in df_plot_gp.groups:
        dff = df_plot_gp.get_group(idx_)
        sns.boxenplot(data=dff, x='K', y='mspread/espread', hue='CP')
        xlabels = sorted(dff['K'].unique())
        ind = range(len(xlabels))
        plt.ylabel('市场宽度/交易所宽度%')
        plt.title(idx_[0] + "_" + idx_[1]+'mspread/espread%')
        plt.xticks(ind[::2], xlabels[::2], rotation=70)
        if not os.path.exists('询价统计'):
            os.makedirs('询价统计')
        plot3_name = os.path.join('询价统计',idx_[0] + "_" + idx_[1]+'mspread_espread百分比'+'.png')
        plt.tight_layout()
        plt.savefig(plot3_name)
        plt.show()

def plot_respond_time(df_stats, date):
    for f in df_stats['Future_contract'].unique():
        print(f)
        df_plot = df_stats.loc[df_stats['Future_contract']==f, 'market_time_spread(s.ms)']
        df_plot.hist(bins=20)
        if not os.path.exists('询价统计'):
            os.makedirs('询价统计')
        plot_name = date +' ' + f + '市场回应时间_boxplot'  
        ax = plt.gca()
        ax.set_title(plot_name)
        save_path = os.path.join('询价统计',plot_name+'.png')
        plt.savefig(save_path)
        
       


def add_stats_fields(df_total):
    df_total['Future_contract'] = df_total['Code'].str[:5] 
    df_total[['CP','K']] = df_total['Code'].str.extract(r'([CP])(\d{4,5})')
    df_total['CP'] = df_total['Code'].str[5:6]
    df_total['K'] = df_total['Code'].str[6:].astype(int)

    df_total['abs_our_trade_vol'] = df_total['our_trade_vol'].apply(lambda x:np.sum(np.abs(x)))
    df_total['range_trade_vol'] = df_total.apply(lambda row: (np.array(row['market_vol_after_trade']) -np.array(row['market_vol_before_trade'])).sum(),axis=1 )
    df_total['range_trade_vol'] = df_total['range_trade_vol'].fillna(0)
    
    df_total['our_trade_vol/range_trade_vol%'] = np.nan
    c_trade = np.where(df_total['range_trade_vol']!=0)  #有成交
    
    try:
        df_total.loc[c_trade[0],'our_trade_vol/range_trade_vol%'] = (df_total.loc[c_trade[0],'abs_our_trade_vol']/ df_total.loc[c_trade,'range_trade_vol']) *100
    except:
        pass
        
    df_total['e_spread_min'] = df_total['e_spread'].apply(lambda x: np.min(x) if len(x)>0 else np.nan)
    df_total['mspread/espread'] = (df_total['min_market_spread']/df_total['e_spread_min'])*100
    df_total['trade_after_quote_time_spread'] = df_total['trade_time_spread(s.ms)'] -df_total['quote_time_spread(s.ms)']
    
    if len(df_total['Date'].unique())>1:
        for d in df_total['Date'].unique():
            df_total = add_option_delta(df_total, d)
    else:
        date = df_total['Date'].unique()[0]
        df_total = add_option_delta(df_total, date)
    
    df_total['Delta宽度']  = np.abs(df_total['DELTA']) * df_total['e_spread_min']
    return(df_total)

def get_eoption_data(date, category='PK'):
    year = int(date[:4])
    date = int(date)
    try:
        url = r"http://www.czce.com.cn/cn/DFSStaticFiles/Option/{}/{}/OptionDataDaily{}.xls".format(year,date, category)
        response = requests.get(url)
        response.raise_for_status()
        data = BytesIO(response.content)
        df = pd.read_excel(data, header=1)
        df.dropna(inplace=True)
        df_ = df[['合约代码','DELTA']]
        df_.set_index('合约代码', inplace=True)
        map_dict = df_.to_dict()['DELTA']
        #print(df.head)
    except:
        print('交易所数据还未更新')
        map_dict = dict()
    return(map_dict)
    
def add_option_delta(df_total, date):
    df_total['品种'] = df_total['Code'].str[:2]
    category_list = df_total['品种'].unique()
    map_dict = dict()
    for c in category_list:
        print(c)
        temp_dict = get_eoption_data(date, category=c)
        map_dict.update(temp_dict)
    c_con = np.where(df_total['Date'] == date)
    df_total['DELTA'] = np.nan
    try:
        df_total.loc[c_con[0], 'DELTA'] = df_total.loc[c_con[0],'Code'].map(map_dict)
    except:
        print('条件索引出错')
        
    return(df_total)
        
#对字段添加分位数分析
def add_field_quantile(df_total, col_head, target_col, quantile_list):
    if target_col in df_total.columns:        
        add_col = [col_head+'_'+str(p*100)+'%'+"分位数"  for p in quantile_list]
        for col, p  in zip(add_col, quantile_list): 
            df_total[col] = df_total[target_col].apply(lambda x: np.quantile(x, p, method='nearest') if np.any(x)  else x)
    else:
        print(f'统计表不存在字段 {target_col} ' )
    return(df_total)

def add_main_future(df_total, main_future_dict):
    future_list = list(df_total['Future_contract'].unique())
    map_dict = dict()
    for key, value in main_future_dict.items():
        for f in future_list:
            if  f.startswith(key):
                map_dict[f] = value
    df_total['主力合约']  = df_total['Future_contract'].map(map_dict)
    return(df_total)

def add_future_spread(df_total, df_future, main_future_dict):
    "取30s期货行情，并计算30s内的价格变动"
    df_total = add_main_future(df_total, main_future_dict)
    future_list = list(df_total['Future_contract'].unique())
    main_future_list = list(df_total['主力合约'].dropna().unique())
    total_f_list = future_list + main_future_list
    add_col = {f: f+'_'+'30s涨跌额' for f in total_f_list}
    df_total['calendar_date'] = df_total['timestamp_inqury'].apply(lambda x: datetime.strftime(x.date(), '%Y%m%d'))
    df_total[list(add_col.values())] = np.nan

    for index, row in df_total.iterrows():
        try:
            row_name = add_col[row['Future_contract']]
            row_main_name = add_col[row['主力合约']]
            row[row_name] = get_future_spread(df_future, row['Future_contract'], row['calendar_date'], row['timestamp_inqury'])
            row[row_main_name] = get_future_spread(df_future, row['主力合约'], row['calendar_date'], row['timestamp_inqury'])
            df_total.loc[index] = row
        except:
            df_total.loc[index] = row
    return(df_total)   
    
    
      
def get_future_spread(df_future, future, date, d):
    
    df_temp = df_future.loc[(df_future['instrumentid']==future)&(df_future['calendar_date']==date)]
    df_temp_ = get_range_md(df_temp, d)
    if not df_temp_.empty:
        future_spread = df_temp_['MidPrice'][-1] - df_temp_['MidPrice'][0]
    else:
        future_spread = np.nan
    #print(future_spread)
    return(future_spread)

def get_date_list(start:str,end:str):
    date_list = pd.date_range(start, end, freq='B').date
    date_list = [datetime.strftime(date,'%Y%m%d') for date in date_list]
    return(date_list) 

    
def get_config_option(yaml_file):
    with open(yaml_file,'r') as f:
        context = yaml.safe_load(f)  
        
    start_d = context['start_date']
    end_d = context['end_date']
    exchange_id = context['exchange_id']
    date_list = get_date_list(start_d, end_d)
    main_future_list = context['main_future_contract'].split(' ')
    main_future_dict = {re.sub("[^a-zA-Z]", "", f):f for f in main_future_list }
    return(date_list, exchange_id, main_future_dict)
   

    
   
    
        
if __name__ == "__main__":
    date_list, exchange_id, main_future_dict = get_config_option('opt_stats.yaml')
    base_dir =  os.path.normpath(os.path.join(os.getcwd(), '../../../','FutureData','qwin_level5_tick',exchange_id))
    ms_quantile_list = [0.1, 0.15, 0.25, 0.5,0.75,0.85,0.9,1]
    mp_quantile_list = [0.75, 0.9]
    mistake_list = []
    df_total = pd.DataFrame()
    for date in date_list:
        print(date)
        directory = os.path.join(base_dir,f'{exchange_id}_{date}')  #"D:/workspace/projects/mm/inqury/CZCE_20231019"   替换为你的文件夹路径
        print(directory)
         
        file_inqury_, file_quote_, file_trade_, file_md_, file_future_ = read_file(directory, date)
        df_inqury = read_inqury(file_inqury_)
        df_quote = read_same_style_file(file_quote_)  # 以datetime作为索引
        df_trade = read_same_style_file(file_trade_)  # 以datetime作为索引
        df_future = read_same_style_file(file_future_)
        df_future = add_future_info(df_future)
        inqury_opt_list = list(df_inqury['Code'].unique())
        #收取行情的期权
        file_md_dict, code_md_list = get_md_file_dict(file_md_)
        code_md = set(code_md_list).intersection(set(inqury_opt_list))   #有询价的并且有行情的
        df_stats = pd.DataFrame()
        #对每个date 下的行情处理
        
        for code in list(code_md):
            
            md_path = file_md_dict[code]
            #写两个函数 merge 行情 和对行情进行统计 再单独写个函数画图
            df_md = merge_info_to_md(md_path, df_inqury, df_quote, df_trade, code)
            
            df_opt = stats_one_inqury(df_md, df_inqury, code)
            df_stats = df_stats.append(df_opt) 
            """
            df_inqury_ = df_inqury.loc[df_inqury['Code']==code]
            
            for d in df_inqury_.index:
                df_temp = get_range_md(df_md, d)
                #对画图的dataframe,保证每个tick上都有我们的报价，我们自己的成交价和市场成交均价和市场成交量进行标注
                try:
                    plot_after_inqury(df_temp, date, code)
                    #print(d)
                except:
                    mistake_list.append(df_temp)
                    print('行情小节中断',code, d)
           """ 
            
        df_stats.insert(0,'Date', date)
        df_stats = df_stats.reset_index(drop=True)
        df_stats = add_stats_fields(df_stats)
        df_stats = add_field_quantile(df_stats, 'market_spread', 'market_spread_list', ms_quantile_list)
        df_stats = add_field_quantile(df_stats, 'mid_price', 'midprice_list', mp_quantile_list)
        df_stats = add_future_spread(df_stats, df_future, main_future_dict)
        if not os.path.exists('回应统计'):
            os.makedirs("回应统计")
        csv_name = os.path.join('回应统计','回应统计'+'_'+ date +'.csv')
        df_stats.to_csv(csv_name)
        plot_mspread_espread_percent(df_stats)
        plot_our_trade_vol_percent(df_stats)
        plot_quote_trade_time_spread(df_stats)
        plot_respond_time(df_stats, date)
        df_temp = df_stats.groupby(['Future_contract','Code'])[['market_time_spread(s.ms)']].describe(include='all')
        
            
        df_total = df_total.append(df_stats)
        
        
    
    #save_dir = os.path.join('回应挂单统计.csv')
    #df_total.to_csv('回应挂单统计20231023-20231024.csv')  
