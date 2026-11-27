# BI Research · 可核对原文的学术文献问答

输入一个文献问题，点击回答中某个结论的来源编号，就能看到生成时实际采用的段落，再跳到原 PDF 页核对数字、单位和研究对象。项目将结构化 PDF 切块、混合检索、重排和带预算的证据组装接入同一个本地问答网页。开发环境已加载 **495 份 PDF、27,361 个知识块**。

## 文献问答操作演示

46 秒全页操作录屏。加载该历史案例使用的知识库（53 篇文献、3,385 个知识块），输入问题，点击回答中的两处引用，再打开 PDF 第 3 页核对原句。页面操作为本次实录，回答来自已保存的 PB20 记录。画面中展示的训练方案出自 Juan Zhang 等人的研究。[论文原文](https://doi.org/10.1038/s41598-025-23267-6) · [原文许可](https://creativecommons.org/licenses/by-nc-nd/4.0/)

https://github.com/user-attachments/assets/3afe1451-fb3c-475e-ba4f-72478e8605de

[下载完整录屏（MP4）](https://raw.githubusercontent.com/yhn010307-glitch/bi-research-rag-demo/main/media/rag-demo.mp4) · [动图预览](media/rag-preview.gif)

## 一个可以查回原文的问题

> 卒中上肢 BCI 治疗每次训练多长时间、每周几天、持续几周？

历史开发题的回答给出 **每次 30 分钟、每周 5 天、持续 4 周**。该次回答的两个引文都指向同一篇研究，分别落在 PDF 第 1 页摘要和第 3 页方法。核对时要同时看治疗组和训练项目，论文还单独描述了常规康复的时长。同题在扩充语料的检索记录中，包含这组数字的摘要块从候选第 6 位升到重排后的第 2 位。[论文 DOI](https://doi.org/10.1038/s41598-025-23267-6) · [历史证据及统计分母](examples/evidence.json)

## 从问题走到证据

| 环节 | 具体做法 | 代码 |
| --- | --- | --- |
| 解析与切块 | 按 PDF 版面和标题组织段落，保留章节、页码和来源位置。| [PDF 解析](src/rag_modules/pdf_preprocessing.py) · [结构化切块](src/rag_modules/ragflow_paper_chunking.py) |
| 检索与重排 | 词法匹配抓住 BCI 等术语，BGE-M3 向量补充跨语言语义匹配；合并候选后，用交叉编码器给问题与段落成对评分。 | [混合检索](src/rag_modules/ragflow_search_engine.py) · [在线重排](src/rag_modules/online_retrieval.py) |
| 上下文预算 | 按检索顺序保留完整知识块，为回答和安全余量预留空间，按整条模型请求的 token 数核算预算。 | [上下文组装](src/rag_modules/generation_integration.py) · [生成与预算控制](src/rag_modules/generation_pipeline.py) |
| 回答与核对 | 将结论关联到证据编号。点击编号，页面显示该块正文和页码；点击原文链接时，服务核验本地 PDF 身份。 | [引用绑定](src/rag_modules/citation_binding.py) · [网页证据接口](src/web_demo/backend.py) |

## 回答质量

在 QASPER 公开开发集上评测了来自 189 篇论文的 300 道英文问题，得到 213 条实质回答、85 条拒答和 2 条技术失败。对其中 **122 条获得有效模型评分的实质回答**，逐项核查主张和引用关系，另外 91 条实质回答未进入下表分母。[评测结果摘录](examples/evidence.json)

| 模型评分项 | 已支持 / 已评 | 比例 |
| --- | ---: | ---: |
| 回答中的主张获实际生成上下文完整支持 | 429 / 437 | **98.17%** |
| 主张与所引来源的关联获该来源支持 | 441 / 448 | **98.44%** |

## 在本机运行

使用 Python 3.10。在项目根目录执行以下命令，安装到独立虚拟环境。模型由 BAAI 提供；下面下载与项目匹配的权重和分词配置。[BGE-M3](https://huggingface.co/BAAI/bge-m3) · [BGE reranker v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
hf download BAAI/bge-m3 --revision 5617a9f61b028005a4858fdac845db406aefb181 --local-dir models/bge-m3 --include "*.json" "sentencepiece.bpe.model" "pytorch_model.bin"
hf download BAAI/bge-reranker-v2-m3 --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e --local-dir models/bge-reranker-v2-m3 --include "*.json" "sentencepiece.bpe.model" "model.safetensors"
Copy-Item .env.example .env
```

macOS/Linux 可用 `source .venv/bin/activate` 激活环境，以 `cp .env.example .env` 复制配置。已有模型可在本地 `.env` 填入 `BGE_M3_MODEL_PATH` 和 `RERANKER_MODEL_PATH`。准备真实问答时，在该文件填写自己账户的 `DASHSCOPE_API_KEY` 和可用的 `GENERATION_MODEL`。[配置示例](.env.example)

```bash
python scripts/build_index.py --sample
python -m src.web_demo
```

首次建库会准备 CL100K 分词缓存。`--sample` 创建一页原创的虚构档案扫描说明，用它就能体验全文检索和 PDF 页定位。要处理自己的材料，将已有使用权限的 PDF 放入 `data/`，运行 `python scripts/build_index.py` 更新索引。[建库入口](scripts/build_index.py)

打开 `http://127.0.0.1:8000/`，点 **加载知识库 → 示例文档的扫描参数 → 提问**。示例原文第 1 页给出每批 24 页、分辨率 300 dpi。点击回答中的引用即可核对。加载使用本地模型，提交问题会请求配置的生成服务；终端按 `Ctrl+C` 停止。完整学术语料和历史索引保存在开发者本机。

## 来源

PDF 处理、结构化切块、混合检索及证据编排参考了 RAGFlow 的公开实现，参考版本及其许可列于下方。QASPER 提供公开英文论文问答任务；上面的模型评分描述的是回答与给定证据的关系。[RAGFlow 参考版本](https://github.com/infiniflow/ragflow/tree/ac29b4b29928ca65d3efca19b6cfae3f86069b81) · [RAGFlow 许可证](third_party/RAGFlow-LICENSE) · [QASPER 数据集](https://allenai.org/data/qasper)
