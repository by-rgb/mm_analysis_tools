import os
import sys
import yaml
import pandas as pd
from liquidity_analysis import liquidity_summary
from datetime import datetime, timedelta

ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 把这个路径添加到系统路径中，这样就可以直接import future_speculate.functions.py
if ROOT_PATH not in sys.path:
    sys.path.append(ROOT_PATH)
from future_speculate.functions import preprocess_md
from liquidity_analysis import plot_trend_single

"""
get_files_from_range 函数默认读取TickData目录下的数据

目录结构：
workspace/
    project/
        mm/
            tick_analysis/ # 当前wd（os.path.dirname(__file__)）
    FutureData/
        qwin_level5_tick/
            SHFE/
                20231213/
                20231214/
                ...
            DCE/
            CZCE/
"""


def get_md_paths(data_dir, exchange, start, end, contract):
    start_date = datetime.strptime(start, "%Y%m%d")
    end_date = datetime.strptime(end, "%Y%m%d")
    current_date = start_date
    date_str_list = [start]
    while current_date < end_date:
        current_date += timedelta(days=1)
        date_str_list.append(current_date.strftime("%Y%m%d"))
    md_file_paths = []
    for dir_date in date_str_list:
        md_file = os.path.abspath(os.path.join(data_dir, f'{exchange}_{dir_date}', f'{dir_date}_{contract}_md.csv'))
        if os.path.exists(md_file):
            md_file_paths.append((dir_date, md_file))
        else:
            print(f"没有{dir_date}的数据")
            continue
    return md_file_paths


def main():
    results = []
    cwd = os.path.dirname(__file__)
    with open(os.path.abspath(os.path.join(cwd, 'liquidity.yaml')), 'r') as file:
        cfg = yaml.safe_load(file)
    start = str(cfg['start'])
    end = str(cfg['end'])
    exchange = cfg['exchange']
    contract = cfg['contract']
    data_dir = os.path.abspath(os.path.join(cwd, '..', '..', '..', 'FutureData', 'qwin_level5_tick', f'{exchange}'))
    file_list = get_md_paths(data_dir, exchange, start, end, contract)
    desc_list = []

    for date, file in file_list:
        print(date, file)
        df = preprocess_md(file, exchange, contract, date)
        df_, merged_dict, desc = liquidity_summary(df, date, contract)
        desc_list.append(desc)
        results.append(merged_dict)
        # plot_trend_single(df_, 'tick_avgp', date)
    df_outcome = pd.DataFrame(results)
    desc_outcome = pd.concat(desc_list)
    if not os.path.exists('liquidity_summary'):
        os.mkdir('liquidity_summary')
    try:
        df_outcome = df_outcome.sort_values(by='date')
    except:
        pass
    df_outcome.to_csv(f"liquidity_summary/{contract}_trade_list.csv",
                      encoding='utf-8-sig',
                      index=False)
    desc_outcome.to_csv(f"liquidity_summary/{contract}_spread_desc.csv",
                        encoding='utf-8-sig',
                        index=False)
    return None


if __name__ == '__main__':
    main()
