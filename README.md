# BI Research RAG · 学术文献问答

用中文向英文论文提问，点击回答中的引用，就能在 PDF 原页核对作者研究了谁、测了什么、得到了什么数字。

[观看演示](#问答演示) · [系统架构](#系统架构) · [本地运行](docs/quickstart.md) · [评测数据](examples/evidence.json)

## 问答演示

**治疗组每次训练多久，每周几天，连续几周？** 点开答句旁的引用，可以在证据栏阅读英文材料，也可以跳到论文第 3 页核对训练方案。

<a href="#完整录屏"><picture><source media="(prefers-reduced-motion: reduce)" srcset="media/rag-cover.jpg"><img src="media/rag-preview.gif" alt="在问答页输入训练方案问题，点击引用并核对 PDF 原页" width="800"></picture></a>

[播放完整录屏 · 18 秒](#完整录屏) · [演示论文](https://doi.org/10.1038/s41598-025-23267-6)

## 主要功能

- **带着页码建库。** 解析 PDF 后按章节标题和长度切块，保留段落对应的文档与页码。已有本地快照覆盖 495 份 PDF、27,361 个知识块。[解析](src/rag_modules/pdf_preprocessing.py) · [切块](src/rag_modules/ragflow_paper_chunking.py)
- **跨语言查找证据。** 词法检索匹配 BCI 等专业术语，BGE-M3 向量检索补充表达不同的相关段落。合并候选后，再用重排模型给问题与段落成对打分。[混合检索](src/rag_modules/ragflow_search_engine.py) · [重排](src/rag_modules/online_retrieval.py)
- **看清模型读了哪段。** 系统给回答预留 token，再按预算装入完整知识块。右侧证据栏展示送入模型的段落，读者可从答句点回相应的来源编号和 PDF 页。[上下文预算](src/rag_modules/generation_pipeline.py) · [引用绑定](src/rag_modules/citation_binding.py)

## 系统架构

```mermaid
flowchart TB
    subgraph offline["本地建库"]
        direction LR
        PDF["论文 PDF"] --> Chunk["结构化切块与页码"] --> Index["词法与向量索引"]
    end
    Question["文献问题"] --> Search["混合检索与重排"]
    Index --> Search
    Search --> Context["按预算选取完整证据块"]
    Context --> Answer["生成回答并绑定引用"]
    Answer --> Reader["网页证据栏与 PDF 原页"]
```

## 引用怎样核对

演示中的“每次 30 分钟、每周 5 天、持续 4 周”是治疗组的 **BCI 训练**。同一篇论文还写了常规康复的时长，因此既要核对数字，也要看清原句主语和训练项目。在 495 份 PDF 快照的同题检索中，含有这句训练安排的摘要块从候选第 6 位升至重排后的第 2 位。[案例与检索记录](examples/evidence.json)

对 QASPER 的 300 道英文论文问题，系统给出了 213 条实质回答。下表统计其中取得有效模型评分的 **122 条实质回答**。[评分分母与结果](examples/evidence.json)

| 核对的关系 | 获支持 / 已评 | 比例 |
| --- | ---: | ---: |
| 回答中的主张能否由实际生成上下文完整支持 | 429 / 437 | **98.17%** |
| 主张所引的具体来源能否支持该主张 | 441 / 448 | **98.44%** |

## 本地运行

按[安装与配置](docs/quickstart.md)准备 Python 3.10、模型权重及自己的生成服务密钥，然后在仓库根目录执行下面两条命令。

```bash
python scripts/build_index.py --sample
python -m src.web_demo
```

打开 `http://127.0.0.1:8000/`，加载知识库并选择“示例文档的扫描参数”。仓库自带的示例能从零生成一份原创 PDF，你可以亲手从回答核对到第 1 页，也可以换成自己的论文。[建库脚本](scripts/build_index.py) · [数据、模型与第三方许可](THIRD_PARTY_NOTICES.md)

## 完整录屏

https://github.com/user-attachments/assets/939acc14-2f3e-4c94-8949-104f4c0f079f

网页操作实录。演示使用该题的历史回答及其 53 篇文献快照。PDF 摘句出自 Juan Zhang 等人的研究。[下载 MP4](https://raw.githubusercontent.com/yhn010307-glitch/bi-research-rag-demo/main/media/rag-demo.mp4) · [论文原文](https://doi.org/10.1038/s41598-025-23267-6) · [原文许可](https://creativecommons.org/licenses/by-nc-nd/4.0/)
