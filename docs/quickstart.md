# 文献问答 · 本地运行

```bash
git clone https://github.com/yhn010307-glitch/bi-research-rag-demo.git
cd bi-research-rag-demo
```

使用 Python 3.10。在项目根目录执行以下命令，安装到独立虚拟环境。模型由 BAAI 提供；下面下载与项目匹配的权重和分词配置。[BGE-M3](https://huggingface.co/BAAI/bge-m3) · [BGE reranker v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
hf download BAAI/bge-m3 --revision 5617a9f61b028005a4858fdac845db406aefb181 --local-dir models/bge-m3 --include "*.json" "sentencepiece.bpe.model" "pytorch_model.bin"
hf download BAAI/bge-reranker-v2-m3 --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e --local-dir models/bge-reranker-v2-m3 --include "*.json" "sentencepiece.bpe.model" "model.safetensors"
Copy-Item .env.example .env
```

macOS/Linux 可用 `source .venv/bin/activate` 激活环境，以 `cp .env.example .env` 复制配置。已有模型可在本地 `.env` 填入 `BGE_M3_MODEL_PATH` 和 `RERANKER_MODEL_PATH`。准备真实问答时，在该文件填写自己账户的 `DASHSCOPE_API_KEY` 和可用的 `GENERATION_MODEL`。[配置示例](../.env.example)

```bash
python scripts/build_index.py --sample
python -m src.web_demo
```

首次建库会准备 CL100K 分词缓存。`--sample` 创建一页原创的虚构档案扫描说明，用它就能体验全文检索和 PDF 页定位。要处理自己的材料，将已有使用权限的 PDF 放入 `data/`，运行 `python scripts/build_index.py` 更新索引。[建库入口](../scripts/build_index.py)

打开 `http://127.0.0.1:8000/`，点 **加载知识库 → 示例文档的扫描参数 → 提问**。示例原文第 1 页给出每批 24 页、分辨率 300 dpi。点击回答中的引用即可核对。加载使用本地模型，提交问题会请求配置的生成服务；终端按 `Ctrl+C` 停止。完整学术语料和历史索引保存在开发者本机。
