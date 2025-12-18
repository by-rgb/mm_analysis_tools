# -*- coding: utf-8 -*-
"""
Created on Tue Oct 17 17:53:59 2023

@author: admin
"""
import numpy as np
import pandas as pd
import re
import warnings
import datetime
import yaml
import os

warnings.filterwarnings('ignore')
import requests
from io import BytesIO


def get_czce_iv(to_path,future_list, year, date, time, category):
    """根据有没有传入time 参数判断读取 是否交易所盘中计算数据，还是交易日结束计算的数据"""
    
    pattern = r'[CP]\d{4,5}'
    parse_k = lambda x: re.search(pattern, str(x)).group()
    if time:
        url = f"http://www.czce.com.cn/cn/DFSStaticFiles/Option/{year}/{date}/OptionDataSettlement{category}.xlsx"
        response = requests.get(url)
        response.raise_for_status()
        data = BytesIO(response.content)
        df = pd.read_excel(data, skiprows=2)[:-2]
        df['cps'] = df['期权序列'].apply(parse_k)
        df['K'] = df['cps'].str[1:].astype(int)
        df['CP'] = df['cps'].str[:1]
        df['Future_contract'] = df['期权序列'].str[:5]
        df['隐含波动率'] = df['隐含波动率'] * 100
        df = df[(df['计算时间']==time) &(df['CP']=='C')]
        time = time.replace(':',"")
        for f in future_list:
            temp = df[df['Future_contract']==f].sort_values(by='K')[['K','隐含波动率']]
            temp = temp.set_index('K')
            temp = temp.T
            temp = temp.set_index(temp.iloc[:,0]).iloc[:,1:]
            oi_iv_path = os.path.join(to_path, '菜油', f'{f}{date}_{time}.csv')
            pk_iv_path = os.path.join(to_path, '花生', f'{f}{date}_{time}.csv')
            if f.startswith('OI'):
                temp.to_csv(oi_iv_path)
            elif f.startswith('PK'):
                temp.to_csv(pk_iv_path)
        

def get_daily_vol(to_path, future_list, year, date, category):
    url = r"http://www.czce.com.cn/cn/DFSStaticFiles/Option/{}/{}/OptionDataDaily{}.xls".format(year, date, category)
    response = requests.get(url)
    response.raise_for_status()
    data = BytesIO(response.content)
    df = pd.read_excel(data, header=1)
    pattern = r'[CP]\d{4,5}'
    parse_k = lambda x: re.search(pattern, x).group()
    df = df.dropna()
    df['Future_contract'] = df['合约代码'].str[:5]
    df['cps'] = df['合约代码'].apply(parse_k)
    df['CP'] = df['cps'].str[:1]
    df['K'] = df['cps'].str[1:].astype(int)
     
     
    for f in future_list:
        temp = df.loc[(df['Future_contract']==f) & (df['CP']=='C')][['K','隐含波动率']]
        temp.sort_values(by='K',inplace=True)
        temp.set_index('K',inplace=True)
        temp = temp.T
        temp = temp.reset_index(drop=True)
        if temp.empty:
            print(f"No data found for Future_contract={f} and CP='C'")
            continue

        if len(temp.columns) < 2:
            print("Not enough columns in the DataFrame")
            continue

        try:
            temp.index = temp.iloc[:, 0]
            temp = temp.iloc[:, 1:]
            oi_iv_path = os.path.join(to_path, '菜油', f'{f}{date}_1500.csv')
            pk_iv_path = os.path.join(to_path, '花生', f'{f}{date}_1500.csv')
            if f.startswith('OI'):
                temp.to_csv(oi_iv_path)
            elif f.startswith('PK'):
                temp.to_csv(pk_iv_path)
        except IndexError:
            print("An error occurred while processing the data.")
            continue


if __name__=="__main__":
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)

    date = str(config['date'])
    pklist = config['pklist'].split(' ')
    oilist = config['oilist'].split(' ')
    time = config['time']
    to_path = 'iv_csv/'
    if not date:
        date = datetime.datetime.today().strftime('%Y%m%d')
    year = date[:4]

    if time >= '15:00':
        get_daily_vol(to_path, pklist, year, date, 'PK')
        get_daily_vol(to_path, oilist, year, date, 'OI')
   
    else:
        get_czce_iv(to_path, pklist, year, date, time,'PK')
        get_czce_iv(to_path, oilist, year, date, time,'OI')
