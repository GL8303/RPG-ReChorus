# RPG in ReChorus

在 ReChorus 2.0 中复现 [Generating Long Semantic IDs in Parallel for Recommendation](https://doi.org/10.1145/3711896.3736979)（KDD 2025）。本项目考察下一物品排序、码长对碰撞的影响，以及图搜索能否找回精确排序的前十项。默认实验在 CPU 上完成。

## 复现步骤

建议使用 64 位 Python 3.13，进入仓库根目录后运行。以 Windows PowerShell 为例：

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python test_rpg.py
python prepare.py
python check_data.py
python encode.py
python encode.py --meta-only
python run.py
python analyze.py --verify
python robustness.py
python graph.py
~~~

Linux 下将激活命令换成 `source .venv/bin/activate`。CPU 版 PyTorch 可按 [官方安装说明](https://pytorch.org/get-started/locally/) 单独安装。实际环境为 Windows x64、Python 3.13.7、PyTorch 2.15.0+cpu、NumPy 2.4.6、pandas 3.1.2、SciPy 1.17.1、scikit-learn 1.9.0、FAISS CPU 1.16.1、PyYAML 6.0.3、tqdm 4.70.1、threadpoolctl 3.6.0。运行时使用 5 个 PyTorch 线程，设置 OPENBLAS_NUM_THREADS=1、MKL_NUM_THREADS=5。跨平台的浮点归约、聚类初始化与并行库可能引起小幅差异。

- 仅验证一个模型可在准备完数据和码表后使用 `python run.py --data grocery --models RPG16`。快速试跑可加 `--epochs 1 --seeds 999`，避免覆盖种子 42 的正式结果。
- `prepare.py` 从指定版本的 ReChorus 下载 Grocery，并从 GroupLens 获取 MovieLens-1M。下载后检查 SHA-256。若网络代理影响下载，可将 [ml-1m.zip](https://files.grouplens.org/datasets/movielens/ml-1m.zip) 原样放在 data/，把 [Grocery 的四份 CSV](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5/data/Grocery_and_Gourmet_Food) 放在 data/grocery/，再执行相同命令。数据适用各自的使用条款。
- `check_data.py` 缓存历史，在六个划分上各抽取 101 条核对 ReChorus 原生 Dataset，并检查历史顺序、负例交集与重复项。输入或预处理改变后，在新目录重建 cache/，避免旧缓存影响结果。
- `encode.py` 只在训练物品上拟合 TF-IDF、截断 SVD、OPQ。每本 256 个中心，旋转迭代 8 次，首次子量化迭代 10 次，后续 3 次。两套训练物品数小于 FAISS 建议的 9,984，日志会出现聚类样本偏少警告。这可能增大估计波动。额外的 --meta-only 只测量元数据编码碰撞，无需训练。
- `run.py` 使用 ReChorus SeqReader、SequentialModel、原版 GRU4Rec 和 SASRec 前向与 BPR 损失、BaseRunner.evaluate_method，定制 CPU 批处理和选模循环。只从验证集 NDCG@10 选择轮次。训练使用 Adam、学习率 0.003、批量 1024、种子 42、历史 12、宽度 32、最多 8 轮、耐心 3。RPG 使用一层双头因果注意力、残差预测头、共享嵌入与温度 0.07。
- `analyze.py --verify` 对每个已选模型重新载入权重，逐行核对名次，独立重算指标，按用户配对重采样 2,000 次。analysis.json 的 paired 字段按 HR@10、NDCG@10 顺序记录 RPG16 减对应方法的均值、下界、上界。low/high 按训练用户数与测试目标中位数划分。
- `robustness.py` 保持权重不变，仅重新补齐 Grocery 中重复的负例，再评估相邻行为时间严格递增的测试子集。
- `graph.py` 独立抽取每套数据 512 条测试查询，以完整物品库精确前十为参照，比较三轮图搜索。倒排起点取每个码本得分最高的两个码值，合并命中项及随机起点后重排。计时只包括单查询检索，排除序列编码和离线建图。不同方法的候选访问数包含起点与扩展邻居，按物品去重。

## 实验结果

每条测试记录包含 1 个真实目标和 99 个负例位置。并列取末位。Grocery 沿用框架原始候选，MovieLens 对四星以上交互按正反馈 5-core、东八区日期跨度 80% / 90% 阈值切分并移除训练未见用户和影片。相同时间戳采用稳定顺序。以下为采样候选指标，不能与原论文的全库结果横比。

| Dataset | Model | Epoch | HR@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---:|---:|---:|---:|---:|---:|
| grocery | GRU4Rec | 8 | 0.3124 | 0.4384 | 0.2484 | 0.5527 | 0.2773 |
| grocery | SASRec | 7 | 0.3492 | 0.4447 | 0.2814 | 0.5566 | 0.3096 |
| grocery | RPG4 | 8 | 0.3427 | 0.4587 | 0.2730 | 0.6126 | 0.3119 |
| grocery | RPG16 | 8 | 0.3277 | 0.4517 | 0.2755 | 0.6102 | 0.3155 |
| movie | GRU4Rec | 8 | 0.4701 | 0.6256 | 0.3854 | 0.7919 | 0.4275 |
| movie | SASRec | 8 | 0.5045 | 0.6573 | 0.4179 | 0.8055 | 0.4555 |
| movie | RPG4 | 7 | 0.4196 | 0.5585 | 0.3454 | 0.7039 | 0.3820 |
| movie | RPG16 | 5 | 0.4840 | 0.6211 | 0.4025 | 0.7557 | 0.4366 |

图搜索与精确前十的平均重合率在 Grocery 上由 37.21% 提升至 100.00%，在 MovieLens 上由 97.23% 提升至 99.75%。这是单次抽样结果。倒排起点在 Grocery 访问更多物品，在 MovieLens 访问更少物品。完整曲线、码本占用、碰撞统计、稳健性检验和重采样区间见 [results](results/)。

## 文件与来源

- [RPG 模型](src/models/sequential/RPG.py) 对应论文式（1）至（3），以头间平均代替求和，排序等价。使用本地元数据与训练行为形成的 64 维物品向量，替代原文文本向量。未执行作者四个品类的 RTX 3090 超参数搜索。
- [论文](https://arxiv.org/abs/2506.05781) 与 [作者实现](https://github.com/facebookresearch/RPG_KDD2025/tree/7dcf95ce9e08601810efdd1c850ed6dada5f97c2) 用于核对方法，作者仓库遵循 CC BY-NC 4.0。本项目独立实现 ReChorus 版本。
- [ReChorus 2.0](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5) 的最小运行依赖保留在 src/，授权见 [LICENSE.ReChorus](LICENSE.ReChorus)。列表字段使用 ast.literal_eval，优化器改用 getattr。MovieLens 脚本沿用框架笔记本的 Top-K 逻辑，固定时区和同时间戳顺序，修正字段名和数组赋值兼容性。
- data/ 与 cache/ 不进入公开仓库。cache/ 包含生成的码表、历史张量、模型权重和测试名次。所有公开实验记录均为汇总值。
