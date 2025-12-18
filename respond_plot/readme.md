### 使用说明
首先从铁男那里获得以`yyyymmdd_respond.zip`格式命名的数据，将数据按以下路径存储并解压：
```
├── workspace/
│   ├── projects/
│   │   ├── analysis_tools/
│   │   │   ├── 022_analysis/
│   │   │   ├── future_speculate/
│   │   │   ├── ...
│   ├── FutureData/
│   │   ├── qwin_export/
│   │   │   ├── CZCE/
│   │   │   │   ├── 2023.12.11/
│   │   │   │   ├── 20231211_respond/
│   │   │   │   │   ├── 20231211_respond.csv 
│   │   │   ├── DCE/
│   │   │   ├── SHFE/
```
然后在`respnd.yaml`中修改对应的参数。

其中`if_png: False`代表不画`png`，仅画`html`，如果改为`True`，则只画`png`不画`html`

可以根据需要研究的目标合约来填写`respond_list`

`inqury_id_list`: 填写具体的询价编号，查看某一笔询价我们的回应情况。如果为空（且`plot_opt_code_list`也为空），则代表画出`respond_list`中期货合约对应的所有期权行权价和种类的回应询价的情况

`plot_opt_code_list`: 填写具体的期权合约代码，查看某个月份某个行权价的call或者put上我们的回应情况

存储好数据且按照以上说明完成参数修改后，运行`respond.py`即可。