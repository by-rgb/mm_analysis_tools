# analysing latency
# Date: 2023-11-15
import os
import re
import yaml
import pandas as pd
import matplotlib.pyplot as plt

from datetime import datetime, time

# 交易时间段
Night_0230_trading_hours = [
    (time(21, 0), time(23, 59, 59, 500000)),
    (time(0, 0), time(2, 30)),
    (time(9, 0), time(10, 15)),
    (time(10, 30), time(11, 30)),
    (time(13, 30), time(15, 0))
]

Night_2300_trading_hours = [
    (time(21, 0), time(22, 59, 59, 500000)),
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

# 去掉非交易时间段的数据
def get_trade_hours(underlying):
    if underlying in ['c', 'ru', 'm', 'j', 'jm', 'oi']:
        trade_hours = Night_2300_trading_hours
    elif underlying in ['ag', 'au']:
        trade_hours = Night_0230_trading_hours
    elif underlying in ['PK']:
        trade_hours = Day_trading_hours
    elif underlying in ['cu']:
        trade_hours = Night_0100_trading_hours
    else:
        return "contract is not found"
    return trade_hours


def excluding_non_trading_session(df, hours):
    df = df[df['datetime'].dt.weekday < 5]
    df.set_index('datetime', inplace=True)
    df_list = []
    for start, end in hours:
        df_temp = df.between_time(start, end)
        df_list.append(df_temp)
    df_ = pd.concat(df_list)
    return df_


def adding_datetime(df):
    # 不改变原有的本地时间戳timestamp，添加datetime列，用于后续的时间差计算
    df['datetime'] = df['timestamp'].apply(convert_to_datetime)
    return df


def convert_to_datetime(s):
    if isinstance(s, str):
        try:
            parts = s.split('.')
            date_time_part = parts[0]
            ms_part = parts[1].split('ms')
            us_part = parts[2].split('us')

            dt = datetime.strptime(date_time_part, '%Y-%m-%d %H:%M:%S')

            ms = int(ms_part[0]) if ms_part[0] else 0
            us = int(us_part[0]) if us_part[0] else 0

            dt = dt.replace(microsecond=ms * 1000 + us)

            return dt
        except Exception as e:
            print(f"Error processing string: {s}. Error: {e}")
            return pd.NaT
    else:
        return pd.NaT


def get_contract_key(contract):
    pattern = r'^([A-Za-z]{1,2})'
    match = re.match(pattern, contract)
    if match:
        return match.group(1)
    else:
        return None


def taking_input(yaml_file):
    # 读取yaml文件
    with open(yaml_file, 'r') as f:
        c = yaml.safe_load(f)
    # date和exchange_id用来确定文件路径
    date = c['date']
    exchange_id = c['exchange_id']
    contract_1 = c['contract_1']
    contract_2 = c['contract_2'] if c['contract_2'] else c['contract_1']
    strat_1 = str(c['strat_1']) if c['strat_1'] else None
    strat_2 = str(c['strat_2']) if c['strat_2'] else None
    underlying_1 = get_contract_key(contract_1)
    underlying_2 = get_contract_key(contract_2)
    threshold = c['threshold']
    return date, exchange_id, contract_1, contract_2, strat_1, strat_2, underlying_1, underlying_2, threshold


# 生成跨系统通用的文件路径
def generating_file_path(base_dir, exchange_id, date, contract) -> str:
    path = os.path.join(base_dir, exchange_id, f"{exchange_id}_{date}")
    # 解析之后的合约级别的行情数据对应的文件名格式为：20231117_ag2402_md.csv
    file_name = f"{date}_{contract}_md.csv"
    file_path = os.path.join(path, file_name)
    return file_path


# 按策略进行groupby
# 生成多个dataframe（考虑存储在dict中）
# 重新命名各个sub_group的列名，以便后续merge是不重复
# 对不同合约的策略进行merge
# 对同合约的不同策略进行merge
# 对merge后的dataframe进行时间差计算
# 统计时间差的分布情况，在txt文件中总结统计结果。

def prep_data(file_path, contract, underlying) -> dict:
    df = pd.read_csv(file_path)
    # 仅保留以下列名
    cols = ['Strategy', 'timestamp', 'instrumentid', '行情切片时间戳']
    df = df[cols]
    df = adding_datetime(df)

    hours = get_trade_hours(underlying)
    # hours = [
    #     (time(21, 0), time(22, 59, 59, 500000)),
    #     (time(9, 0), time(10, 15)),
    #     (time(10, 30), time(11, 30))
    # ]
    df = excluding_non_trading_session(df, hours)
    # 整理策略名，仅抽取数字部分，以用于后续groupby按策略进行分组后方便获取到这条策略
    pattern = r'\((\d+)\)'
    df['Strategy'] = df['Strategy'].str.extract(pattern)
    dictionary = {}
    for strat, group in df.groupby('Strategy'):
        # 重新命名各个列名，以便后续merge时不会出现重复
        group.columns = [f"{col}_{contract}_{strat}" for col in group.columns]
        dictionary[strat] = group
    return dictionary


def merge_df(contract_1, contract_2, dict_1, dict_2=None, strat_1=None, strat_2=None):
    # 仅指定contract_1，未指定contract_2，且未指定策略编号，则任意选择两个策略进行比较
    if contract_1 == contract_2:
        print(strat_1, not strat_1, strat_2, not strat_2)
        if not strat_1 and not strat_2:
            strats = list(dict_1.keys())
            strat_1, strat_2 = strats[0], strats[1]
        df1 = dict_1[strat_1]
        df2 = dict_1[strat_2]
        df1[f'行情切片时间戳_{contract_1}_{strat_1}'] = df1[f'行情切片时间戳_{contract_1}_{strat_1}'].astype(str)
        df2[f'行情切片时间戳_{contract_2}_{strat_2}'] = df2[f'行情切片时间戳_{contract_2}_{strat_2}'].astype(str)
        df = pd.merge(df1, df2, left_on=f'行情切片时间戳_{contract_1}_{strat_1}',
                      right_on=f'行情切片时间戳_{contract_2}_{strat_2}', how='inner')
        return df, strat_1, strat_2
    # 指定contract_1和contract_2，指定策略编号，对指定的两个策略进行比较
    elif contract_1 != contract_2:
        if not strat_1 and not strat_2:
            strats_1 = list(dict_1.keys())
            strats_2 = list(dict_2.keys())
            strat_1, strat_2 = strats_1[0], strats_2[0]
        df1 = dict_1[strat_1]
        df2 = dict_2[strat_2]
        df1[f'行情切片时间戳_{contract_1}_{strat_1}'] = df1[f'行情切片时间戳_{contract_1}_{strat_1}'].astype(str)
        df2[f'行情切片时间戳_{contract_2}_{strat_2}'] = df2[f'行情切片时间戳_{contract_2}_{strat_2}'].astype(str)
        df = pd.merge(df1, df2, left_on=f'行情切片时间戳_{contract_1}_{strat_1}',
                      right_on=f'行情切片时间戳_{contract_2}_{strat_2}', how='inner')
        return df, strat_1, strat_2


# 计算时间差
def time_diff_calc(df, contract_1, contract_2, strat_1, strat_2):
    """计算时间差。计算得到strategy_2相对于strategy_1的时间差。
    如果时间差为正数，则说明strategy_2收到行情切片的时间比strategy_1晚。
    """
    df['timestamp_1'] = df[f'timestamp_{contract_1}_{strat_1}'].apply(convert_to_datetime)
    df['timestamp_2'] = df[f'timestamp_{contract_2}_{strat_2}'].apply(convert_to_datetime)
    delta = df['timestamp_2'] - df['timestamp_1']
    delta_seconds = delta.dt.total_seconds()
    df['delta_us'] = (delta_seconds * 1000000).round(0)
    return df


def generating_output_csv(df, date, contract_1, contract_2, strat_1, strat_2, threshold):
    """
    df: time_diff_calc生成的dataframe
    生成输出：超过给定时间差阈值的行情切片
    格式为csv
    """
    filtered_rows = df[df['delta_us'].abs() > threshold]
    csv_output_dir = 'output_csv'
    if not os.path.exists(csv_output_dir):
        os.mkdir(csv_output_dir)
    if contract_1 != contract_2:
        output_csv_name = f"{date}_{contract_1}_{contract_2}_{strat_1}_{strat_2}_md_latency_large.csv"
    else:
        output_csv_name = f"{date}_{contract_1}_{strat_1}_{strat_2}_md_latency_large.csv"
    output_csv_path = os.path.join(csv_output_dir, output_csv_name)
    # filtered_rows.drop_duplicates(subset=[f'行情切片时间戳_{contract_1}_{strat_1}', f'行情切片时间戳_{contract_2}_{strat_2}'], inplace=True)
    filtered_rows.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
    return filtered_rows


# 生成延迟总结, 包括超过给定时间差阈值的行情切片对应的本地时间戳的对比以及描述性的统计信息
def writing_summary(df, date, filtered_rows, contract_1, contract_2, strat_1, strat_2, threshold):
    description = df['delta_us'].abs().describe(percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]).round(2)
    description = description.to_dict()
    ratio = round((filtered_rows.shape[0] / df.shape[0]) * 100, 3)
    max_delta = df['delta_us'].abs().max()
    pos_diff = df[df['delta_us'] > 0].shape[0]
    neg_diff = df[df['delta_us'] < 0].shape[0]
    pos_ratio = round((pos_diff / df.shape[0]) * 100, 3)
    neg_ratio = round((neg_diff / df.shape[0]) * 100, 3)
    max_delta = max_delta if pd.notna(max_delta) else "N/A"
    month = date[4:6]
    day = date[6:]
    if contract_1 != contract_2:
        line = (f"\n在{month}月{day}日的{contract_1}的{strat_1}号策略和{contract_2}的{strat_2}号策略行情切片数据中"
                f"共有{df.shape[0]}条时间戳相同的数据，"
                f"其中{pos_diff}个数据点的延迟为正数，占比{pos_ratio}%, "
                f"{neg_diff}个数据点的延迟为负数，占比{neg_ratio}%, "
                f"有{filtered_rows.shape[0]}个数据点的延迟大于{threshold}us，"
                f"占比{ratio}%, 最大值为{max_delta}us"
                f"\n")
    else:
        line = (f"\n在{month}月{day}日的{contract_1}的{strat_1}号策略和{strat_2}号策略行情切片数据中"
                f"共有{df.shape[0]}条时间戳相同的数据，"
                f"其中{pos_diff}个数据点的延迟为正数，占比{pos_ratio}%, "
                f"{neg_diff}个数据点的延迟为负数，占比{neg_ratio}%, "
                f"有{filtered_rows.shape[0]}个数据点的延迟大于{threshold}us，"
                f"占比{ratio}%, 最大值为{max_delta}us"
                f"\n")
    with open("latency_samples.txt", 'a') as f:
        f.write(line)
        # f.write("以下是这两个策略收到同一个行情切片的本地时间差，及该时间差出现的次数:\n")
        for key, val in description.items():
            f.write(f'\t{key}: {val}\n')
    return


def plot_latency(df, contract_1, contract_2, strat_1, strat_2, date):
    """
    df: time_diff_calc生成的dataframe
    画出时间差的直方图
    """
    # plot delta_us
    fig1, ax = plt.subplots()
    delta_to_plot = df[df['delta_us'].abs() <= 100]['delta_us']
    ax.hist(delta_to_plot, bins=300)
    ax.set_xlabel('Latency (us)')
    ax.set_ylabel('Frequency')
    if contract_1 != contract_2:
        ax.set_title(f"Latency in us between {contract_1} and {contract_2} on {date}")
        output_fig_name = f"{date}_{contract_1}_{contract_2}_{strat_1}_{strat_2}_md_latency.png"
    else:
        ax.set_title(f"Latency in us between {contract_1}'s {strat_1} and {strat_2} on {date}")
        output_fig_name = f"{date}_{contract_1}_{strat_1}_{strat_2}_md_latency.png"
    output_dir = 'output_fig'
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    output_fig_path = os.path.join(output_dir, output_fig_name)
    plt.savefig(output_fig_path, dpi=300)
    plt.show()
    return


def main():
    # 读取yaml文件
    script_path = os.path.abspath(__file__)
    cwd = os.path.dirname(script_path)
    os.chdir(cwd)
    base_dir = os.path.abspath(os.path.join(cwd, '..', '..', '..', 'FutureData', 'qwin_level5_tick'))
    (date, exchange_id, contract_1, contract_2,
     strat_1, strat_2, underlying_1, underlying_2, threshold) = taking_input('config.yaml')
    date = str(date)
    threshold = int(threshold)
    file_path_1 = generating_file_path(base_dir, exchange_id, date, contract_1)
    file_path_2 = generating_file_path(base_dir, exchange_id, date, contract_2)
    # 读取数据
    d1 = prep_data(file_path_1, contract_1, underlying_1)
    d2 = prep_data(file_path_2, contract_2, underlying_2)
    # 合并数据
    df, strat_1, strat_2 = merge_df(contract_1, contract_2, d1, d2, strat_1, strat_2)
    print(strat_1, strat_2)
    # 计算时间差
    df = time_diff_calc(df, contract_1, contract_2, strat_1, strat_2)
    # 生成csv
    filtered_rows = generating_output_csv(df, date, contract_1, contract_2, strat_1, strat_2, threshold)
    # 生成总结
    writing_summary(df, date, filtered_rows, contract_1, contract_2, strat_1, strat_2, threshold)
    # 画图
    plot_latency(df, contract_1, contract_2, strat_1, strat_2, date)
    return


if __name__ == "__main__":
    main()
