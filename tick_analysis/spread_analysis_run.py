import os
import re
import sys
import yaml
from pathlib import Path

ROOT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# 把这个路径添加到系统路径中，这样就可以直接import future_speculate.functions.py
if ROOT_PATH not in sys.path:
    sys.path.append(ROOT_PATH)
from spread_analysis import calc_spread, plot_spread_single, plot_trend
from future_speculate.functions import preprocess_md

"""
get_files_from_range 函数默认读取TickData目录下的数据

目录结构：
workspace/
    project/
        mm/
            tick_analysis/ # 当前wd（os.getcwd()）
    FutureData/
        RawData/ # 原始数据
        TickData/ # 按合约整理后的tick数据，用以后续做数据分析
"""

def get_params():
    cwd = os.path.dirname(__file__)
    with open(os.path.abspath(os.path.join(cwd, 'spread.yaml')), 'r') as file:
        cfg = yaml.safe_load(file)
    target, major, date, exchange = cfg['target'], cfg['major'], str(cfg['date']), cfg['exchange']
    data_dir = os.path.abspath(os.path.join(cwd, '..', '..', '..', 'FutureData', 'qwin_level5_tick', f'{exchange}', f'{exchange}_{date}'))
    tar_file_path = os.path.join(data_dir, f'{date}_{target}_md.csv')
    maj_file_name = [f for f in os.listdir(data_dir) if ((major in f) and ("md" in f))][0]
    maj_file_path = os.path.join(data_dir, maj_file_name)
    return cwd, target, major, date, exchange, tar_file_path, maj_file_path


def main():
    cwd, target, major, date, exchange, tar_file_path, maj_file_path = get_params()
    df_tar = preprocess_md(tar_file_path, exchange, target, date)
    df_maj = preprocess_md(maj_file_path, exchange, major, date)
    df, columns_to_plot = calc_spread(df_tar, df_maj, target, major)
    if not os.path.exists(os.path.join(cwd, 'spread_summary')):
        os.mkdir(os.path.join(cwd, 'spread_summary'))
    df.to_csv(f"spread_summary/{target}_{major}_{date}_spread.csv", index=False)
    for column in columns_to_plot:
        plot_spread_single(df, column, date)
    plot_trend(df, columns_to_plot[:-1], date)
    plot_trend(df, ["in_tick_vol_" + target, "in_tick_vol_" + major], date)

    return None



if __name__ == '__main__':
    main()
