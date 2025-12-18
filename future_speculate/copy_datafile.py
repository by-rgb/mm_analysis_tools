# -*- coding: utf-8 -*-
"""
Created on Fri Dec 22 14:08:52 2023

@author: admin
"""
import numpy as np
import pandas as pd
import  matplotlib.pyplot as plt
import os
import re 
import itertools
import yaml
from datetime import datetime,time,timedelta
import shutil
def get_file_list(all_files, want_future, strategy_num):
    """
    根据qwinlog解析的文件夹下，找指定期货合约市场数据和交易数据的文件,行情数据优先找 ru2403_md.csv,期货合约_md.csv文件
    如果某个期货合约没有这种整理合并好的文件，随便取一个策略收取的行情文件 
    """
    #file_md_pattern = want_future+'_md.csv'
    file_md = [file for file in all_files if (want_future in file) and (strategy_num in file) and (file.endswith('md.csv'))]
    if not file_md:
        file_md = [file for file in all_files if (want_future in file) and file.endswith('md.csv')]
        #file_md = file_md
    file_trade_end_pattern = 'OnRtnTrade.csv'
    file_trade = [file for file in all_files if (want_future in file) and (file.endswith(file_trade_end_pattern))]
    file_trade = [file for file in file_trade if strategy_num in file] if strategy_num else []
    file_order_end_pattern = 'order.csv'
    file_order = [file for file in all_files if (('闪电下单' not in file) and (file.endswith(file_order_end_pattern))) and (want_future in file)]
    file_order = [file for file in file_order if strategy_num in file] if strategy_num else []
    return(file_md, file_trade, file_order)


def list_all_files(directory, exchange_id):
    file_list = []
    try:
        for root, dirs, files in os.walk(directory):
            for file in files:
                file_list.append(os.path.join(root, file))
    except:
        directory = directory.replace(exchange_id, exchange_id.lower())
        for root, dirs, files in os.walk(directory):
            for file in files:
                file_list.append(os.path.join(root, file))
    return(file_list)

def get_date_list(start:str,end:str):
    date_list = pd.date_range(start, end, freq='B').date
    date_list = [datetime.strftime(date,'%Y%m%d') for date in date_list]
    return(date_list)

def get_config_future(yaml_file):
    with open(yaml_file, 'r') as f:
        context = yaml.safe_load(f)    
    start_d = context['start_date']
    end_d = context['end_date']
    future_list = context['future_list'].split(' ')
    exchange_id = context['exchange_id']
    strategy_num_list = context['strategy_num'].split(' ')  if context['strategy_num'] else []
    date_list = get_date_list(start_d, end_d)
    return(exchange_id, future_list, date_list, strategy_num_list)




if __name__ =='__main__':
    exchange_id , future_list, date_list, strategy_num_list = get_config_future('plot_config.yaml')
    
    #所有qwin数据放到 D:\workspace\FutureData\qwin_level5_tick\SHFE 这个文件路径下分各交易所存储
    base_dir =  os.path.normpath(os.path.join(os.getcwd(), '../../../../../','tools','composetrade','parsed'))#os.path.normpath(os.path.join(os.getcwd(), '../../../','FutureData','qwin_level5_tick',exchange_id))  
    to_base_dir = os.path.normpath(os.path.join(os.getcwd(), '../../../','FutureData',exchange_id))  
    if not os.path.exists(to_base_dir):
        os.makedirs(to_base_dir)
    for date in date_list:
        try:
            directory = os.path.join(base_dir,f'{exchange_id}_{date}')  #"D:/workspace/projects/mm/inqury/CZCE_20231019"   替换为你的文件夹路径
            print(directory)
            
            all_files = list_all_files(directory, exchange_id)
            
            future_strategy_num_dict = {k:''.join(['(',v,')']) for k,v in zip(future_list, strategy_num_list)} if strategy_num_list else dict.fromkeys(future_list,None)
            for f in future_list:
                #print(f)
                #1.1 获取市场数据和交易数据的文件列表，读取市场数据和交易数据
                strategy_num_ = future_strategy_num_dict.get(f, None)     #如果期货合约没有对应交易策略编号，则默认策略号默认为None
                file_md_, file_trade_, file_order_ = get_file_list(all_files, f, strategy_num_)
                to_save_dir = os.path.join(to_base_dir,''.join([exchange_id,'_',date]))
                if not os.path.exists(to_save_dir):
                    os.makedirs(to_save_dir)
                shutil.copy(file_md_[0], to_save_dir)
                shutil.copy(file_trade_[0], to_save_dir)
        except:
            print(date)
            pass