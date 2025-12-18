# -*- coding: utf-8 -*-
"""
Created on Mon Oct 16 13:54:57 2023

@author: admin
"""

import numpy as np
import pandas as pd
import re
import os
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio
import yaml

from future_speculate.functions import get_date_list
from matplotlib import font_manager
from inqury.respond_inqury_stats import convert_logtime_to_datetime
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


def load_option_data(path, atm_dict, date):
    
    df = pd.read_csv(path)
    df['Code'] = df['Code'].str.split(":").str[1]
    df = df[df['Code'].str.len() >= 5]
    df[['Future_contract','CP','K']] = df['Code'].str.extract(r'([a-zA-Z]+\d+)([CP])(\d{4,5})')
    df['K'] = df['K'].astype(int)
    df['commodity'] = df['Future_contract'].str.extract(r'([a-zA-Z]+)')
    df['atm_k'] = df['Future_contract'].map(atm_dict)
    df['ITM'] = 0
    df = df.reset_index(drop=True)
    df_temp = df[df['atm_k'].notna()]
    c_call = (df_temp['CP']=='C') & (df_temp['K']<df_temp['atm_k'])
    c_put = (df_temp['CP']=='P') & (df_temp['K']>df_temp['atm_k'])
    
    df_temp.loc[c_call | c_put, 'ITM'] = 1 
    df_gp = df_temp.groupby('commodity').agg({'ITM':'sum', 'atm_k':'count'})
    df_gp.rename(columns={'ITM':'itm_num','atm_k':'inquiry_num'},inplace=True)
    
    df_gp['itm_num%'] = round(df_gp['itm_num']/df_gp['inquiry_num'] *100,2)
    df_gp.insert(0, 'date', date)
    return df_gp
   


#读文件
    
def list_all_files(directory):
    file_list = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            file_list.append(os.path.join(root, file))
    return file_list


#画图
def inquiry_plot(path, category, future_list, date):
    
    #date = '20231013'
    df = pd.read_csv(path)
    df['Code'] = df['Code'].str.split(":").str[1]
    df = df[df['Code'].str.len() >= 5]
    df[['Future_contract','CP','K']] = df['Code'].str.extract(r'([a-zA-Z]+\d+)([CP])(\d{4,5})')
    df['K'] = df['K'].astype(int)
    df['commodity'] = df['Future_contract'].str.extract(r'([a-zA-Z]+)')
    
    df_category = df.query(f"commodity=='{category}'")
    if not df_category.empty:
        df_category_ = df_category[df_category['Future_contract'].isin(future_list)] if future_list else df_category
        df_category_.reset_index(drop=True, inplace=True)
        df_category_gp = df_category_.groupby(['Future_contract','K','CP'])['K'].count()
        df_category_gp.name = 'Kcount'
        df_category_gp = df_category_gp.reset_index()
    
        futurelist_ = list(df_category_gp['Future_contract'].unique()) # 实际询价的品种级别下期货合约列表
    
        for future in futurelist_:
            plot_double_bar_with_matplotlib(df_category_gp, future, date)
        
def plot_double_bar_plotly(df_category_gp, future, date):
    df_trace = df_category_gp.loc[df_category_gp['Future_contract']==future]
    base_dir = '询价次数画图'
    trace1 = go.Bar(
        x=df_trace.loc[df_trace['CP']=='C']['K'].values,
        y=df_trace.loc[df_trace['CP']=='C']['Kcount'].values,
        name='Call'
    )
    trace2 = go.Bar(
        x=df_trace.loc[df_trace['CP']=='P']['K'].values,
        y=df_trace.loc[df_trace['CP']=='P']['Kcount'].values,
        name='Put'
    )


    layout = go.Layout(
        title= future+'_'+date,
        xaxis=dict(title='执行价'),
        yaxis=dict(title='询价次数'),
        barmode='group'  # 设置为'group'以显示并列的柱状图
        )

    # 将图表数据和布局组合在一起
    fig = go.Figure(data=[trace1, trace2], layout=layout)
    file_path = os.path.join(base_dir, future + ' ' + date + '询价次数' + '.png')
    pio.write_image(fig, file_path)
        #pyo.plot(fig, filename=future+' '+date+'询价次数'+'.html')    


def plot_double_bar_with_matplotlib(df_category_gp, future, date):
    df_trace = df_category_gp[df_category_gp['Future_contract'] == future]

    
    # 获取数据
    x = df_trace['K'].unique()
    y1 = []
    y2 = []
    
    # 确保每个执行价都有对应的看涨和看跌询价次数
    for k in x:
        y1_val = df_trace[(df_trace['CP'] == 'C') & (df_trace['K'] == k)]['Kcount'].values
        y2_val = df_trace[(df_trace['CP'] == 'P') & (df_trace['K'] == k)]['Kcount'].values
        
        y1.append(y1_val[0] if y1_val.size > 0 else 0)
        y2.append(y2_val[0] if y2_val.size > 0 else 0)
    
    # 设置宽度
    width = 0.35
    ind = np.arange(len(x))
    
    # 绘制柱状图
    fig, ax = plt.subplots(figsize=(15, 8))
    rects1 = ax.bar(ind - width/2, y1, width, label='Call')
    rects2 = ax.bar(ind + width/2, y2, width, label='Put')
    
    # 添加标签、标题和图例
    
    ax.set_xlabel('执行价')
    ax.set_ylabel('询价次数')
    ax.set_title(future + '_' + date)
    ax.set_xticks(ind[::2])
    ax.set_xticklabels(x[::2], rotation=70, ha='right', fontsize=10)  # 旋转45度
    ax.legend()
    
    # 保存图为PNG格式
    directory = date +"_" +'询价次数vs执行价画图'
    if not os.path.exists(directory):
        os.makedirs(directory)
    file_name = os.path.join(directory, ''.join([future , ' ' ,date ,'询价次数' ,'.png']))
    plt.tight_layout()  # 调整布局，确保标签不被裁剪
    plt.savefig(file_name)
    plt.show()


def get_config(yaml_file):
    with open(yaml_file,'r') as f:
        context = yaml.safe_load(f)
    start = context['start']
    end = context['end']
    exchange_id = context['exchange_id']
    contract_list = context['contract_list'].split(' ')
    contract_k_list = np.array(context['contract_k_list'].split(' ')).astype(int)
    
    return(start, end, exchange_id, contract_list, contract_k_list)
         
def get_inquiry_dict(contract_list):
    pattern = r'([a-zA-Z]+)\d+'
    df = pd.DataFrame(contract_list,columns=['contract'])
    df.drop_duplicates(subset='contract',inplace=True)
    df['commodity'] = df['contract'].astype(str).str.extract(pattern)
    inquiry_dict = {}
    for c in df['commodity'].unique():
        df_temp = df.query(f"commodity=='{c}'")
        if not df_temp.empty:
            inquiry_dict[c] = df_temp['contract'].to_list()
    return inquiry_dict


def read_inq_file(base_dir, contract_list, date):
    # 处理单日的数据
    directory = os.path.join(base_dir, f'CZCE_{date}')
    all_files = list_all_files(directory)
    file_inquiry = [file for file in all_files if file.endswith('allinqury.csv')]  # 市场询价 包括自己询价
    df_inq = pd.read_csv(file_inquiry[0])
    df_inq['timestamp'] = df_inq['timestamp'].apply(convert_logtime_to_datetime)
    return df_inq

if __name__ =='__main__':
    #指定某一个日期下的询价统计
    start, end, exchange_id, contract_list, contract_k_list = get_config('option_itm_analysis.yaml')
    base_dir =  os.path.normpath(os.path.join(os.getcwd(), '../../../','FutureData','qwin_level5_tick',exchange_id))
    date_list = get_date_list(start, end)
    df_gp_list = []
    for date in date_list:
        path_head = os.path.join(base_dir,''.join([exchange_id,'_',date]))
        path_list = list_all_files(path_head)

    #date_list = [date]
        inquiry_file = [file for file in path_list if file.endswith(''.join([date,'_','allinqury','.csv']))]
        if not inquiry_file:
            inquiry_file = [file for file in path_list if file.endswith(''.join([date,'_','inqury','.csv']))]



        inquiry_dict = get_inquiry_dict(contract_list)
        #生成 期货合约级别对应的平值期权的执行价
        atm_dict = {v:k for k,v in zip(contract_k_list, contract_list)}
        # for commodity, contract_list in inquiry_dict.items():
        #     inquiry_plot(inquiry_file[0], commodity, contract_list, date)

        df_gp = load_option_data(inquiry_file[0], atm_dict, date)
        df_gp_list.append(df_gp)
    df_gp_all = pd.concat(df_gp_list)
    print(df_gp_all)
    out = os.path.join(os.getcwd(), 'inquiry_count')
    if not os.path.isdir(out):
        os.makedirs(out)
    df_gp_all.to_csv(os.path.join(out, f'{start}_{end}_inquiry_count.csv'))
