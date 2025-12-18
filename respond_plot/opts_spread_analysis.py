import os
from functools import reduce

import numpy as np
import pandas as pd
import yaml

from future_speculate.functions import get_underlying, get_date_list
from inqury.respond_inqury_stats import list_all_files, convert_logtime_to_datetime
from respond_plot import convert_logtime_to_datetime, add_md_cols, get_trade_sizes


def options_tick_size(contract):
    symbol = get_underlying(contract)
    if symbol.lower() in ['sr', 'pk', 'oi', 'ma', 'ta', 'zc', 'rm', 'px', 'sh', 'ap', 'pf', 'ur']:
        return 0.5
    elif symbol.lower() in ['cf']:
        return 1
    elif symbol.lower() == 'zc':
        return 0.1
    elif symbol.lower() in ['sm', 'sf']:
        return 1
    else:
        print(f"该品种{symbol}的最小价格变动单位未知。")
        return 1


def get_config(yaml_file):
    with open(yaml_file, 'r') as f:
        context = yaml.safe_load(f)
    exchange_id = context['exchange_id']
    start = context['start']
    end = context['end']
    respond_list = context['respond_list'].split(' ')
    if_png = context['if_png']
    plot_opt_code = context['plot_opt_code_list'].split(' ') if context['plot_opt_code_list'] else None
    inquiry_id = context['inquiry_id'].split(' ') if context['inquiry_id_list'] else None
    return exchange_id, start, end, respond_list, if_png, plot_opt_code, inquiry_id


def is_str(c):
    if isinstance(c, str):
        return True


def preprocess_file_data(df, respond_list):
    df['询价编号'] = df['询价编号'].apply(lambda x: x.split('#')[1])
    df['Future_contract'] = df['期权合约'].str[:5]
    df = df.loc[df['Future_contract'].isin(respond_list)]
    df = df.loc[df['询价编号'].str.isdigit()]  # 筛选出有询价的合约
    df['datetime'] = df['消息时间'].apply(convert_logtime_to_datetime)
    df.set_index('datetime', inplace=True)
    cols = ['距离询价时间', '回应买价', '回应买手数', '回应卖价', '回应卖手数', '市场成交量', '市场成交金额',
            '累计回应时长', '成交价', '成交手数']
    df[cols] = df[cols].apply(lambda x: pd.to_numeric(x, errors='coerce'))
    df['距离询价时间'] = np.where(df['消息类型'] == '收到询价', 0, df['距离询价时间'])
    df['距离询价时间'] = np.where(df['消息类型'] == '回应期结束', 30, df['距离询价时间'])
    df['time_lapsed'] = np.ceil(df['距离询价时间'] / 0.25) * 0.25
    df['time_lapsed'] = np.where(df['消息类型'] == '收到询价', 0, df['time_lapsed'])
    df['time_lapsed'] = np.where(df['消息类型'] == '回应期结束', 30, df['time_lapsed'])
    # 计算价差
    df['tick_size'] = df['期权合约'].apply(options_tick_size)
    df['spread'] = (df['回应卖价'] - df['回应买价']) / df['tick_size']
    df['spread'] = np.where(df['spread'] < 0, np.nan, df['spread'])
    # df['spread'] = df['spread'].shift(-1)
    df.at[df.index[-1], 'spread'] = np.nan
    # df = df[df['spread'] < 100]
    return (df)


def concat_dates(file_path_list, contract_list):
    """
    用询价编号，针对每一笔询价进行统计成交情况，包括成交量，成交价，成交次数，成交前的价格和成交后市场价格的差值
    :param : 使用preprocess_file_data的输出df
    """
    trade_by_date = []
    for file_path, date in file_path_list:
        df = pd.read_csv(file_path)
        # df.to_csv(file_path, index=False, encoding='utf-8-sig')
        df = preprocess_file_data(df, contract_list)
        df.insert(0, '交易日', date)
        trade_by_date.append(df)
    by_trade = pd.concat(trade_by_date)
    return by_trade


def pre_post_trade_spread(df):
    """
    寻找证据证明或是否有扫单行为
    此处的df是以【询价编号】分组之后的df
    数据的时间顺序是: df从上到下，从早到晚
    """
    df['市场成交价和前一个切片挂单价的差'] = np.nan
    df['市场成交价和前三个切片挂单价的差'] = np.nan
    df['市场成交价和前五个切片挂单价的差'] = np.nan
    df['市场成交价和后一个切片挂单价的差'] = np.nan
    df['市场成交价和后三个切片挂单价的差'] = np.nan
    df['市场成交价和后五个切片挂单价的差'] = np.nan
    df['是否成交'] = np.where(df['market_in_tick_vol'].abs() >= 1, 1, 0)  # 1:有成交，0:无成交
    df['成交方向'] = 0  # 0：无成交，1：买成交，-1：卖成交
    df.reset_index(drop=False, inplace=True)
    tick_size = options_tick_size(df['期权合约'][0])
    for i in df[df['market_in_tick_vol'].abs() > 0].index:
        try:
            if df['market_ap'][i] <= df['回应买价'][i - 1]:
                df['市场成交价和前一个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应买价'][i - 1]) / tick_size
                df['市场成交价和后一个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应买价'][i + 1]) / tick_size
                df['成交方向'][i] = 1
            elif df['market_ap'][i] >= df['回应卖价'][i - 1]:
                df['市场成交价和前一个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应卖价'][
                    i - 1]) / tick_size * -1
                df['市场成交价和后一个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应卖价'][
                    i + 1]) / tick_size * -1
                df['成交方向'][i] = -1
            else:
                pass
        except Exception as e:
            print(e, 'This is an exception')
            continue
        try:
            if df['market_ap'][i] <= df['回应买价'][i - 1]:
                df['市场成交价和前三个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应买价'][i - 3]) / tick_size
                df['市场成交价和后三个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应买价'][i + 3]) / tick_size
            elif df['market_ap'][i] >= df['回应卖价'][i - 1]:
                df['市场成交价和前三个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应卖价'][i - 3]) / tick_size
                df['市场成交价和后三个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应卖价'][i + 3]) / tick_size
            else:
                pass
        except Exception as e:
            print(e, 'This is an exception')
            continue

        try:
            if df['market_ap'][i] <= df['回应买价'][i - 1]:
                df['市场成交价和前五个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应买价'][i - 5]) / tick_size
                df['市场成交价和后五个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应买价'][i + 5]) / tick_size
            elif df['market_ap'][i] >= df['回应卖价'][i - 1]:
                df['市场成交价和前五个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应卖价'][i - 5]) / tick_size
                df['市场成交价和后五个切片挂单价的差'][i] = (df['market_ap'][i] - df['回应卖价'][i + 5]) / tick_size
            else:
                pass
        except Exception as e:
            print(e, 'This is an exception')
            continue
    df['成交切片的市场价差'] = np.where(df['成交方向'].abs() == 1, df['spread'].shift(),
                                        np.nan)  # 默认往下移动一个单位，如果传入参数a>0，则往下移动a个单位，若a<0，则往上移动a个单位
    df['成交前第一个切片的市场价差'] = np.where(df['成交方向'].abs() == 1, df['spread'].shift(2), np.nan)
    df['成交前第三个切片的市场价差'] = np.where(df['成交方向'].abs() == 1, df['spread'].shift(4), np.nan)
    df['成交前第五个切片的市场价差'] = np.where(df['成交方向'].abs() == 1, df['spread'].shift(6), np.nan)
    df['成交后第三个切片的市场价差'] = np.where(df['成交方向'].abs() == 1, df['spread'].shift(-3), np.nan)
    df['成交后第五个切片的市场价差'] = np.where(df['成交方向'].abs() == 1, df['spread'].shift(-5), np.nan)
    df['切片做市商数量'] = df[['回应买手数', '回应卖手数']].min(axis=1) // 3
    df['quote_vol'] = df[['回应买手数', '回应卖手数']].min(axis=1)
    df['成交切片的做市商数量'] = np.where(df['成交方向'].abs() == 1, df['切片做市商数量'], np.nan)
    df['成交切片挂单量'] = np.where(df['成交方向'].abs() == 1, df['quote_vol'], np.nan)
    df['成交前第一个切片的挂单量'] = np.where(df['成交方向'].abs() == 1, df['quote_vol'].shift(), np.nan)
    df['成交前第二个切片的挂单量'] = np.where(df['成交方向'].abs() == 1, df['spread'].shift(1), np.nan)
    df['成交前第三个切片的挂单量'] = np.where(df['成交方向'].abs() == 1, df['spread'].shift(2), np.nan)
    tmp_spread = df['spread'].shift()
    df['成交价差占前五比'] = np.where((tmp_spread == 0) | df['成交前第五个切片的市场价差'].isna(), np.nan,
                                      tmp_spread / df['成交前第五个切片的市场价差'])
    df['成交价差占前三比'] = np.where((tmp_spread == 0) | df['成交前第三个切片的市场价差'].isna(), np.nan,
                                      tmp_spread / df['成交前第三个切片的市场价差'])
    df['成交价差占前一比'] = np.where((tmp_spread == 0) | df['成交前第一个切片的市场价差'].isna(), np.nan,
                                      tmp_spread / df['成交前第一个切片的市场价差'])
    df['成交价差占后三比'] = np.where((tmp_spread == 0) | df['成交后第三个切片的市场价差'].isna(), np.nan,
                                      tmp_spread / df['成交后第三个切片的市场价差'])
    df['成交价差占后五比'] = np.where((tmp_spread == 0) | df['成交后第五个切片的市场价差'].isna(), np.nan,
                                      tmp_spread / df['成交后第五个切片的市场价差'])

    df['挂单手数差-六一'] = np.where(df['成交方向'].abs() == 1, df['quote_vol'].diff(5), np.nan)
    df['挂单手数差-五一'] = np.where(df['成交方向'].abs() == 1, df['quote_vol'].diff(4), np.nan)
    df['挂单手数差-四一'] = np.where(df['成交方向'].abs() == 1, df['quote_vol'].diff(3), np.nan)
    df['挂单手数差-三一'] = np.where(df['成交方向'].abs() == 1, df['quote_vol'].diff(2), np.nan)
    df['挂单手数差-二一'] = np.where(df['成交方向'].abs() == 1, df['quote_vol'].diff(), np.nan)
    condition_spread = (df['成交价差占前三比'] <= 0.75) | (df['成交价差占后三比'] <= 0.75) | (
                df['成交价差占前一比'] <= 0.75) | (df['成交价差占后五比'] <= 0.75)
    condition_vol = (
        (df['挂单手数差-六一'] < 0) |
        (df['挂单手数差-五一'] < 0) |
        (df['挂单手数差-四一'] < 0) |
        (df['挂单手数差-三一'] < 0) |
        (df['挂单手数差-二一'] < 0)
    )
    df['是否晃单'] = np.where(condition_spread & condition_vol, 1, 0)
    test = df['是否晃单'].sum()

    df.set_index('datetime', inplace=True)
    drop_col = ['消息时间', '距离询价时间', '累计回应时长', '买单号', '卖单号', '市场成交金额', '成交价', '成交手数',
                '是否完成义务', '行情时间戳', '单号', '新单单号',
                'bid2价', 'bid2量', 'ask2价', 'ask2量', 'bid3价', 'bid3量', 'ask3价', 'ask3量', 'bid4价', 'bid4量',
                'ask4价', 'ask4量',
                'bid5价', 'bid5量', 'ask5价', 'ask5量', 'Future_contract', 'time_lapsed', 'tick_size',
                'market_in_tick_turnover',
                '回应中价', '是否成交']
    by_trade = df.drop(columns=drop_col)
    by_trade = by_trade.resample('250ms', origin='end').ffill()
    by_trade['是否晃单'] = by_trade['是否晃单'].diff()
    by_trade['是否晃单'] = np.where(by_trade['是否晃单'] == 1, by_trade['是否晃单'], np.nan)

    by_trade = by_trade.rename(columns={"spread": "价差",
                                        "market_in_tick_vol": "成交量",
                                        "market_ap": "成交均价"})
    return by_trade


def describe_udf(df, col_name, code, reset_index=True, is_trade=True, drop_ind=False):
    percents = [round(x, 2) for x in np.arange(0.05, 1, 0.05)]
    if is_trade:
        description = pd.DataFrame(df[df['成交方向'].abs() == 1][col_name].describe(percents))
    else:
        description = pd.DataFrame(df[col_name].describe(percents))
    description.rename(columns={col_name: f"{code}"}, inplace=True)
    description = description.T
    description = description.round(2)
    if reset_index:
        description.reset_index(drop=drop_ind, inplace=True)
    description = description[description['count'] != 0]
    cols_to_rename = ['count', 'mean', 'std', 'min', '5%', '10%', '15%', '20%', '25%', '30%',
                      '35%', '40%', '45%', '50%', '55%', '60%', '65%', '70%', '75%', '80%',
                      '85%', '90%', '95%', 'max']
    new_names = [f"{col_name}" + "_" + x for x in cols_to_rename]
    name_dict = dict(zip(cols_to_rename, new_names))
    # description['扫单次数'] = df['是否晃单'].sum()
    description.rename(columns=name_dict, inplace=True)
    description.rename(columns={"index": "期权合约"}, inplace=True)
    return description


def describe_single_code(df, opt_code):
    """
    这里输入分df是按【期权合约】分组的df
    此处应该调用pre_post_trade_spread()
    分别describe与成交相关的切片和通用的切片信息（主要是对价差，做市商数量和回应延迟时间的统计。）

    成交量：market_in_tick_vol
    成交切片的市场价差
    市场成交价和前一个切片挂单价的差
    市场成交价和前三个切片挂单价的差
    市场成交价和前五个切片挂单价的差
    市场成交价和后一个切片挂单价的差
    市场成交价和后三个切片挂单价的差
    市场成交价和后五个切片挂单价的差
    成交前第三个切片的市场价差
    成交前第五个切片的市场价差
    成交后第三个切片的市场价差
    成交后第五个切片的市场价差
    """
    trade_size = get_trade_sizes(opt_code)
    df_by_inq_code = []
    inq_groups = df.groupby(by=['询价编号'])
    for inq_id, df_inq in inq_groups:
        df_inq = df_inq.sort_index()
        df_inq = add_md_cols(df_inq, trade_size)  # df_md_是以询价编号来分组的df
        df_inq = pre_post_trade_spread(df_inq)
        df_by_inq_code.append(df_inq)
    df_concat_by_code = pd.concat(df_by_inq_code)
    td = df_concat_by_code['成交量'].sum()
    general_cols = ['价差', '切片做市商数量']
    pre_trade_p = ['市场成交价和前一个切片挂单价的差', '市场成交价和前三个切片挂单价的差',
                   '市场成交价和前五个切片挂单价的差', ]
    pst_trade_p = ['市场成交价和后一个切片挂单价的差', '市场成交价和后三个切片挂单价的差',
                   '市场成交价和后五个切片挂单价的差', ]
    pre_md_p = ['成交前第三个切片的市场价差', '成交前第五个切片的市场价差']
    pst_md_p = ['成交后第三个切片的市场价差', '成交后第五个切片的市场价差']
    on_trade_spread = ['成交前第五个切片的市场价差', '成交前第三个切片的市场价差', '成交前第一个切片的市场价差',
                       '成交切片的市场价差', '成交后第三个切片的市场价差', '成交后第五个切片的市场价差']
    trade_mm = ['成交切片的做市商数量', '成交切片挂单量', '成交量']
    trade_vol_p = ['成交量', '成交均价']
    pre_trade_vol = ['成交前第一个切片的挂单量', '成交前第二个切片的挂单量', '成交前第三个切片的挂单量', '成交量']
    general_summ = []
    pre_trade_p_summ = []
    pst_trade_p_summ = []
    pre_md_p_summ = []
    pst_md_p_summ = []
    on_trade_s_summ = []
    trade_mm_summ = []
    trade_vol_p_summ = []
    pre_trade_vol_summ = []
    for col in general_cols:
        general_summ.append(describe_udf(df_concat_by_code, col, opt_code, True, False))
    for col in pre_trade_p:
        pre_trade_p_summ.append(describe_udf(df_concat_by_code, col, opt_code))
    for col in pst_trade_p:
        pst_trade_p_summ.append(describe_udf(df_concat_by_code, col, opt_code))
    for col in pre_md_p:
        pre_md_p_summ.append(describe_udf(df_concat_by_code, col, opt_code))
    for col in pst_md_p:
        pst_md_p_summ.append(describe_udf(df_concat_by_code, col, opt_code))
    for col in on_trade_spread:
        on_trade_s_summ.append(describe_udf(df_concat_by_code, col, opt_code))
    for col in trade_mm:
        trade_mm_summ.append(describe_udf(df_concat_by_code, col, opt_code))
    for col in trade_vol_p:
        trade_vol_p_summ.append(describe_udf(df_concat_by_code, col, opt_code))
    for col in pre_trade_vol:
        pre_trade_vol_summ.append(describe_udf(df_concat_by_code, col, opt_code))
    general_ = reduce(lambda left, right: pd.merge(left, right, on='期权合约', how='outer'), general_summ)

    trade_summ = [pre_trade_p_summ, pst_trade_p_summ, pre_md_p_summ,
                  pst_md_p_summ, on_trade_s_summ, trade_mm_summ, trade_vol_p_summ]
    pre_trade_p_ = reduce(lambda left, right: pd.merge(left, right, on='期权合约', how='outer'), pre_trade_p_summ)
    pst_trade_p_ = reduce(lambda left, right: pd.merge(left, right, on='期权合约', how='outer'), pst_trade_p_summ)
    pre_md_p_ = reduce(lambda left, right: pd.merge(left, right, on='期权合约', how='outer'), pre_md_p_summ)
    pst_md_p_ = reduce(lambda left, right: pd.merge(left, right, on='期权合约', how='outer'), pst_md_p_summ)
    on_trade_s_ = reduce(lambda left, right: pd.merge(left, right, on='期权合约', how='outer'), on_trade_s_summ)
    trade_mm_ = reduce(lambda left, right: pd.merge(left, right, on='期权合约', how='outer'), trade_mm_summ)
    trade_vol_ = reduce(lambda left, right: pd.merge(left, right, on='期权合约', how='outer'), trade_vol_p_summ)
    pre_trade_vol_ = reduce(lambda left, right: pd.merge(left, right, on='期权合约', how='outer'), pre_trade_vol_summ)
    return general_, pre_trade_p_, pst_trade_p_, pre_md_p_, pst_md_p_, on_trade_s_, trade_mm_, trade_vol_, pre_trade_vol_, df_concat_by_code


def summary(df):
    groups = df.groupby(['期权合约'])
    general_list = []
    pre_trade_p = []
    pst_trade_p = []
    pre_md_p = []
    pst_md_p = []
    on_trade_s = []
    trade_mm = []
    trade_vol = []
    pre_trade_vol = []
    for opt_code, group in groups:
        general_, pre_trade_p_, pst_trade_p_, pre_md_p_, pst_md_p_, on_trade_s_, trade_mm_, trade_vol_, pre_trade_vol_, group_df = describe_single_code(
            group, opt_code)
        on_trade_s_.insert(1, '晃单次数', group_df['是否晃单'].sum())
        general_list.append(general_)
        pre_trade_p.append(pre_trade_p_)
        pst_trade_p.append(pst_trade_p_)
        pre_md_p.append(pre_md_p_)
        pst_md_p.append(pst_md_p_)
        on_trade_s.append(on_trade_s_)
        trade_mm.append(trade_mm_)
        trade_vol.append(trade_vol_)
        pre_trade_vol.append(pre_trade_vol_)

    general_df = pd.concat(general_list)
    pre_trade_p_df = pd.concat(pre_trade_p)
    pst_trade_p_df = pd.concat(pst_trade_p)
    pre_md_p_df = pd.concat(pre_md_p)
    pst_md_p_df = pd.concat(pst_md_p)
    on_trade_s_df = pd.concat(on_trade_s)
    trade_mm_df = pd.concat(trade_mm)
    trade_vol_df = pd.concat(trade_vol)
    pre_trade_vol_df = pd.concat(pre_trade_vol)
    return general_df, pre_trade_p_df, pst_trade_p_df, pre_md_p_df, pst_md_p_df, on_trade_s_df, trade_mm_df, trade_vol_df, pre_trade_vol_df


def read_md_file(base_dir, contract_list, date):
    # 处理单日的数据
    directory = os.path.join(base_dir, f'CZCE_{date}')
    all_files = list_all_files(directory)
    # TODO 如果期权解析的qwin数据csv命名的方式有改动，此处可能会有问题
    file_md = [file for file in all_files if '收取行情' in file and any(c in file for c in contract_list)]
    file_inquiry = [file for file in all_files if file.endswith('allinqury.csv')]  # 市场询价 包括自己询价
    md_list = []
    for path in file_md:
        md_list.append(pd.read_csv(path))
    df_md = pd.concat(md_list)
    df_inq = pd.read_csv(file_inquiry[0])
    df_md['timestamp'] = df_md['timestamp'].apply(convert_logtime_to_datetime)
    df_inq['timestamp'] = df_inq['timestamp'].apply(convert_logtime_to_datetime)
    return df_md, df_inq


def calc_time_delta(df_md, df_inq):
    # 该函数用以计算市场回应询价的延迟时间
    # 单日的数据：读取行情数据和inq数据，为两个数据df做groupby
    df_inq['Code'] = df_inq['Code'].str.split(':').str[1]
    groups_inq = df_inq.groupby(by='Code')
    df_md = df_md.rename(columns={"instrumentid": '期权合约'})
    groups_md = df_md.groupby(by='期权合约')
    delta_t_list = []
    for code, g_md in groups_md:
        try:
            group_inq = groups_inq.get_group(code)
        except Exception as e:
            print('-'*80, e, sep='\n')
            continue
        g_md = g_md[['timestamp', '期权合约']]
        inq_time_all = group_inq['timestamp'].unique()
        for inq_t in inq_time_all:
            g_md['delta_t'] = g_md['timestamp'] - inq_t
            g_md['delta_t'] = g_md['delta_t'].dt.total_seconds()
            g_md['delta_t'] = g_md['delta_t'].round(2)
            filtered_df = g_md[(g_md['delta_t'] > 0.25) & (g_md['delta_t'] < 20)]
            tmp = filtered_df[filtered_df['delta_t'] == filtered_df['delta_t'].min()]

            delta_t_list.append(tmp)
    delay_summ_day = pd.concat(delta_t_list)
    return delay_summ_day


def delay_summ(df, opt_code):
    df = df.rename(columns={'delta_t': '延迟时间'})
    delay_ = describe_udf(df, '延迟时间',  opt_code, False, False)
    return delay_

if __name__ == '__main__':
    exchange_id, start, end, contract_list, if_png, plot_opt_code_list, inquiry_id_list = get_config('spread.yaml')
    date_list = get_date_list(start, end)
    spread_by_date = []
    base_dir = os.path.normpath(
        os.path.join(os.getcwd(), '../../../', 'FutureData', 'qwin_level5_tick', exchange_id))

    cwd = os.getcwd()
    output_path = os.path.join(cwd, "回应询价spread统计")
    delay_list = []
    # for dt in date_list: # 按单个交易日统计每个合约每次询价，市场的延迟回应时间
    #     df_md, df_inq = read_md_file(base_dir, contract_list, dt)
    #     df_delay_ = calc_time_delta(df_md, df_inq)
    #     delay_list.append(df_delay_)
    # delay_df = pd.concat(delay_list) # 汇总从start到end这几个交易日的所有的延迟回应时间
    # delay_summ_list = []
    # delay_groups = delay_df.groupby(by=['期权合约'])
    # for code, d_group in delay_groups: # 按合约来groupby从而进行describe，得到延迟回应时间的分布情况
    #     tmp = delay_summ(d_group, code)
    #     delay_summ_list.append(tmp)
    # delay_df = pd.concat(delay_summ_list) # 最终的输出，包含所有交易日，每个合约各自的延迟时间分布情况
    # delay_df.to_csv(os.path.join(output_path, f'{start}到{end}_回应时间延迟.csv'), index=True, encoding='utf-8-sig')
    # delay_df['延迟时间_max'].hist(bins=100)

    finished = False
    if finished:
        print('finished')
        exit(0)

    file_path_list = []
    md_dir_list = []
    if not os.path.exists(output_path):
        os.mkdir(os.path.join(output_path))
    for date in date_list:
        file_path = os.path.join(base_dir, f'{date}_respond', f'{date}_respond.csv')
        md_dir = os.path.join(base_dir, f'{exchange_id}_{date}')
        if os.path.exists(file_path):
            file_path_list.append((file_path, date))
        else:
            print(f"没有{date}的respond数据")
        if os.path.exists(md_dir):
            md_dir_list.append((md_dir, date))
        else:
            print(f"没有{date}的md数据")

    # 统计价差、挂单量
    by_trade = concat_dates(file_path_list, contract_list)
    general_df, pre_trade_p_df, pst_trade_p_df, pre_md_p_df, pst_md_p_df, on_trade_s_df, trade_mm_df, trade_vol_df, pre_trade_vol_df = summary(by_trade)
    general_df.to_csv(os.path.join(output_path, f'{start}到{end}_行情信息统计.csv'), index=False, encoding='utf-8-sig')
    pre_trade_p_df.to_csv(os.path.join(output_path, f'{start}到{end}_成交前价差.csv'), index=False, encoding='utf-8-sig')
    pst_trade_p_df.to_csv(os.path.join(output_path, f'{start}到{end}_成交后价差.csv'), index=False, encoding='utf-8-sig')
    pre_md_p_df.to_csv(os.path.join(output_path, f'{start}到{end}_成交前行情价差.csv'), index=False, encoding='utf-8-sig')
    pst_md_p_df.to_csv(os.path.join(output_path, f'{start}到{end}_成交后行情价差.csv'), index=False, encoding='utf-8-sig')
    on_trade_s_df.to_csv(os.path.join(output_path, f'{start}到{end}_成交切片价差.csv'), index=False, encoding='utf-8-sig')
    trade_mm_df.to_csv(os.path.join(output_path, f'{start}到{end}_成交切片做市商数量.csv'), index=False, encoding='utf-8-sig')
    trade_vol_df.to_csv(os.path.join(output_path, f'{start}到{end}_成交量和平均价.csv'), index=False, encoding='utf-8-sig')
    pre_trade_vol_df.to_csv(os.path.join(output_path, f'{start}到{end}_成交前挂单量和成交量.csv'), index=False, encoding='utf-8-sig')

    # trade_summ_by_code = period_trade_summary(by_trade)
