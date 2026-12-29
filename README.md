# RPG-ReChorus

在 [ReChorus](https://github.com/THUwangcy/ReChorus) 中复现 Hou 等的 [Generating Long Semantic IDs in Parallel for Recommendation](https://doi.org/10.1145/3711896.3736979)（KDD 2025）。模型用 OPQ 构建语义 ID，并行预测各码位，再沿物品近邻图检索推荐列表。

## 主实验

训练入口为 [fit.py](issue8/scripts/fit.py)。[common.py](strict/scripts/common.py) 集中保存四类目的设置，码长和学习率取自论文表 6，温度为 0.03。图搜索采用[作者公开配置](https://github.com/facebookresearch/RPG_KDD2025/tree/7dcf95ce9e08601810efdd1c850ed6dada5f97c2)，b 为搜索宽度，k 为每个节点的近邻数，q 为传播轮数。种子为 2024，按验证集全库 NDCG@10 选取训练轮次。

| 类目 | 码长 | 学习率 | b | k | q | Recall@10 | NDCG@10 | 原文最强基线 NDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Sports | 16 | 0.003 | 100 | 30 | 5 | 0.04638 | 0.02619 | TIGER 0.0225 |
| Beauty | 32 | 0.010 | 20 | 200 | 3 | 0.07986 | 0.04530 | HSTU 0.0389 |
| Toys | 16 | 0.003 | 200 | 20 | 3 | 0.08721 | 0.04838 | TIGER 0.0432 |
| CDs | 64 | 0.001 | 20 | 500 | 5 | 0.07224 | 0.04102 | TIGER 0.0411 |

[原文表 2](audit/paper_table2.csv) 的 11 种基线按类目分别取最高 NDCG@10。复现结果相对这四个基线的平均提升为 11.17%。[效率记录](audit/efficiency.csv) 包含四个模型在八档候选规模下的整轮耗时和峰值显存增量。

## 训练与评测

以下命令均从项目根目录运行。主实验使用 Linux、Python 3.10.20、CUDA 与 PyTorch 2.7.1。请在独立环境中安装依赖。训练需要 NVIDIA GPU，实测使用 RTX 3090。

```bash
python -m pip install torch==2.7.1 numpy pandas scipy PyYAML tqdm -r strict/deps.txt
export PYTHONPATH="$PWD/strict/scripts:$PWD/issue8/scripts:$PWD/ReChorus/src"
git clone https://github.com/facebookresearch/RPG_KDD2025 reference/official
git -C reference/official checkout 7dcf95ce9e08601810efdd1c850ed6dada5f97c2
mkdir -p raw
python strict/scripts/fetch.py
python strict/scripts/prepare.py
python issue8/scripts/download.py
python issue8/scripts/import_vectors.py
python issue8/scripts/quantize.py
for ds in Sports Beauty Toys CDs; do
    python issue8/scripts/fit.py "$ds"
done
```

原始评论与元数据取自 Stanford SNAP 的 Amazon Reviews 2014，文本向量取自[作者提供的文件](https://github.com/facebookresearch/RPG_KDD2025/issues/8)。若下载服务限制分段请求，可将作者的压缩包保存为 `issue8/source/RPG-text-emb-3-large.zip`，再运行向量导入和量化脚本。已有提交包中语义编码时，可跳过向量下载、导入与量化。

[PaperRPG](strict/scripts/paper_rpg.py) 继承 [ReChorus RPG](ReChorus/src/models/sequential/RPG.py)。[fast_rpg.py](issue8/scripts/fast_rpg.py) 合并有效位置的训练计算，[inference.py](issue8/scripts/inference.py) 负责近邻图检索、去重访问计数和前十排名。每次训练在 `strict/runs/<类目>/<模型配置>/` 下保存逐轮记录、最佳权重、验证与测试排名。已有 result.json 时跳过训练，重新训练请使用独立副本。

码长与消融实验均沿用所属类目的图搜索参数。以下命令训练全部变体，编码变体与投影头变体均按主实验码长构建。

```bash
for spec in Sports:16 Beauty:32 Toys:16 CDs:64; do
    ds=${spec%:*}
    m=${spec#*:}
    for n in 4 8 16 32 64; do
        python issue8/scripts/fit.py "$ds" "RPG-openai-$n-full"
    done
    for model in "random-$m-full" "rq-$m-full" "openai-$m-none" "openai-$m-shared"; do
        python issue8/scripts/fit.py "$ds" "RPG-$model"
    done
done
```

## 推理效率

使用 Sports 测试集和合成候选库。先完成主实验，再准备对照模型。VQ-Rec 依赖 RecBole 1.2.1 与 RUCAIBox/VQ-Rec。TIGER 使用 sentence-t5-base。每批 32 人，预热 5 批后计时，离线建图不计入耗时，显存增量相对模型和索引加载后测量。

```bash
python -m pip install recbole==1.2.1
git clone https://github.com/RUCAIBox/VQ-Rec strict/refs/VQ-Rec
git -C strict/refs/VQ-Rec checkout 298184509f206df44bb1809895cbe5a5e4a7d7be
python strict/scripts/features.py Sports
python -c "from scripts.prepare import t5_files; t5_files()"
python strict/scripts/encode.py Sports --encoder t5 --lengths 4
python issue8/scripts/rqvae.py Sports t5 4
python strict/scripts/fit_baseline.py Sports SASRec --lr 0.001
python strict/scripts/fit_baseline.py Sports VQ-Rec --lr 0.001
python issue8/scripts/tiger.py Sports TIGER 0.001
for model in SASRec VQ-Rec TIGER RPG; do
    python issue8/scripts/efficiency.py "$model"
done
```

## ReChorus 扩展实验

另建 Python 环境，使用 Grocery 与 MovieLens-1M，比较 GRU4Rec、SASRec 与 RPG。三个种子分别为 2024、2025、2026。混合起点实验在相同搜索宽度和近邻数下比较起点选择策略。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/prepare.py
python scripts/semantic_ids.py --lengths 16
GPU=0 bash scripts/train.sh GRU4Rec SASRec RPG
GPU=0 bash scripts/evaluate_graph.sh
```

## 复算报告

完成上述实验或使用课程提交包内的 ParallelSID 目录后，执行以下命令。GitHub 仓库保留源码和汇总数据，逐用户排名、量化编码及训练记录随课程提交包分发。原始评论、原始文本向量和权重需自行准备。

```bash
python -m pip install numpy pandas
python -X utf8 audit.py
```

脚本核对划分、验证选模、逐用户排名和计时记录，在 tables 中生成报告的 13 张 LaTeX 数表及效率 CSV。主实验与原文对比见表 3 至表 5。表 5 的码长实验最高分是对测试集的描述统计，主实验采用论文指定的码长。

ReChorus 与 RPG 的上游许可见 [licenses](licenses)。原始数据、模型和文本向量分别遵循各来源的使用条款。
