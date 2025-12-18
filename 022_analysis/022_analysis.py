import os
import yaml
import pandas as pd
from datetime import datetime
import re


# 定义 parse_trade_list 函数
def parse_trade_list(file_path, date):
    # 读取 CSV 文件
    try:
        df_ = pd.read_csv(file_path, encoding='gbk')
    except:
        df_ = pd.read_csv(file_path, encoding='utf-8')
    df_.to_csv(file_path, encoding='utf-8-sig', index=False)
    df = df_[df_['委托来源'] == 'Delta One做市单']
    df_h = df_[df_['委托来源'] == 'Delta One做市对冲单']
    df_r = df_[df_['委托来源'] == 'Delta One做市反手单']

    # 根据“策略名”列进行 groupby 操作
    grouped = df.groupby('策略名')

    # 遍历每个 group 并处理
    data = []
    for name, group in grouped:
        if name == '--':
            continue
        else:
            long_total_cost = (group.loc[group['买卖类别'] == '买', '成交价格'] * group.loc[
                group['买卖类别'] == '买', '成交数量']).sum()
            short_total_cost = (group.loc[group['买卖类别'] == '卖', '成交价格'] * group.loc[
                group['买卖类别'] == '卖', '成交数量']).sum()

            pnl = short_total_cost - long_total_cost

            long_vol_total = group[group['买卖类别'] == '买']['成交数量'].sum()
            short_vol_total = group[group['买卖类别'] == '卖']['成交数量'].sum()

            long_price_avg = round(long_total_cost / (long_vol_total if long_vol_total != 0 else 1), 2)
            short_price_avg = round(short_total_cost / (short_vol_total if short_vol_total != 0 else 1), 2)

            long_short_vol_diff = max(long_vol_total, short_vol_total) - min(long_vol_total, short_vol_total)
            vol_diff_ratio = round(long_short_vol_diff / (
                (long_vol_total + short_vol_total) if (long_vol_total + short_vol_total) != 0 else 1), 2)

            data.append({
                'date': date,
                'contract_id': group['商品代码'].iloc[0],
                'strat_name': name,
                'pnl': pnl,
                'short_long_avg_diff': short_price_avg - long_price_avg,
                'long_vol_total': long_vol_total,
                'short_vol_total': short_vol_total,
                'long_short_vol_diff': long_short_vol_diff,
                'vol_diff_ratio': vol_diff_ratio,
            })

    return pd.DataFrame(data)

def get_path_list(data_dir):
    file_path_list = []

    for root, dirs, files in os.walk(data_dir):
        for file in files:
            match = re.search(r'成交回报_(\d{4}-\d{2}-\d{2})(?:_j|_jm)?\.csv', file)
            if match:
                file_path_list.append(os.path.join(root, file))
    return file_path_list

def main():
    cwd = os.getcwd()
    cfg_path = os.path.join(cwd, '022.yaml')
    with open(cfg_path, 'r') as file:
        cfg = yaml.safe_load(file)
    exchange = cfg['exchange']
    data_dir = os.path.abspath(os.path.join(cwd, '..', '..', '..', 'FutureData', 'qwin_export', f'{exchange}'))
    file_path_list = get_path_list(data_dir)

    result_list = []

    # 遍历所有找到的文件路径
    for file_path in file_path_list:
        date_str = re.search(r'成交回报_(\d{4}-\d{2}-\d{2})', file_path).group(1)
        date = datetime.strptime(date_str, '%Y-%m-%d')
        result = parse_trade_list(file_path, date)
        result_list.append(result)

    # 保存结果
    result_df = pd.concat(result_list)
    result_df.sort_values(by='date', axis=0, inplace=True)
    result_df.to_csv(f'{exchange}_result.csv', index=False, encoding='utf-8-sig')
    return None

if __name__ == '__main__':
    main()
