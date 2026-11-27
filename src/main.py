"""
BI_Research 主程序
BR-Research 智能问答系统入口

架构参考:
- Enhanced Card: BI_Research完整技术架构EnhancedCard_v5.md
- 模块: 数据准备 → 索引构建 → 检索优化 → 生成集成
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from langchain_core.documents import Document

from src.config import DEFAULT_CONFIG, BIResearchConfig, update_config
from src.rag_contracts import TaskType
from src.retrieval_tools import (
    EvidencePassageHit,
    EvidenceSearchRequest,
    PaperHit,
    PaperSearchRequest,
    RetrievalIntentClassifier,
    SearchStatus,
    SectionPassageHit,
    SectionSearchRequest,
    SpecializedRetrievalTools,
)
from src.rag_modules import (
    DataPreparationModule,
    IndexConstructionModule,
    AcademicRetrievalModule,
    AcademicQueryRouter,
    OfflineIngestionPipeline,
    GenerationIntegrationModule,
)

# 加载环境变量
load_dotenv()

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


class BIResearchRAGSystem:
    """
    BR-Research 智能问答系统主类

    支持功能:
    - 7类学术问答（概念解释/文献推荐/热点探测/技术细节/技术总结/通用问答/文章理解）
    - 三层索引检索（abstract_keywords/paragraph/section）
    - 流式/非流式输出
    - 元数据过滤（年份/质量）
    """

    def __init__(self, config: Optional[BIResearchConfig] = None):
        """
        初始化RAG系统

        Args:
            config: BI_Research系统配置
        """
        self.config = config or DEFAULT_CONFIG
        self.data_module: Optional[DataPreparationModule] = None
        self.index_module: Optional[IndexConstructionModule] = None
        self.retrieval_module: Optional[AcademicRetrievalModule] = None
        self.retrieval_tools: Optional[SpecializedRetrievalTools] = None
        self.retrieval_intent_classifier = RetrievalIntentClassifier()
        self.generation_module: Optional[GenerationIntegrationModule] = None
        self.indices: Dict[str, Any] = {}

        # 检查数据路径
        if not Path(self.config.data.data_dir).exists():
            raise FileNotFoundError(f"数据路径不存在: {self.config.data.data_dir}")

        logger.info("BR-Research 智能问答系统初始化")

    def initialize_system(self):
        """初始化所有模块"""
        logger.info("=" * 60)
        logger.info("正在初始化BR-Research系统...")
        logger.info("=" * 60)

        # 1. 初始化数据准备模块
        logger.info("[1/4] 初始化数据准备模块...")
        self.data_module = DataPreparationModule(self.config)

        # 2. 初始化索引构建模块
        logger.info("[2/4] 初始化索引构建模块...")
        self.index_module = IndexConstructionModule(
            index_save_path=str(self.config.index.index_dir)
        )

        # 3. 初始化检索优化模块（后续根据索引构建）
        logger.info("[3/4] 初始化检索优化模块...")

        # 4. 初始化生成集成模块
        logger.info("[4/4] 初始化生成集成模块...")
        self.generation_module = GenerationIntegrationModule(
            model_name=self.config.generation.model_name,
            temperature=self.config.generation.temperature,
            max_tokens=self.config.generation.max_tokens,
            max_context_tokens=self.config.generation.max_context_tokens,
            max_context_characters=self.config.generation.max_context_length,
            model_context_tokens=self.config.generation.model_context_tokens,
            safety_tokens=self.config.generation.safety_tokens,
            timeout_seconds=self.config.generation.timeout_seconds,
            endpoint=self.config.generation.endpoint,
            maximum_requests=self.config.generation.maximum_requests,
            maximum_combined_tokens=self.config.generation.maximum_combined_tokens,
        )

        logger.info("=" * 60)
        logger.info("系统初始化完成！")
        logger.info("=" * 60)

    def build_knowledge_base(self, category: Optional[str] = None, force_rebuild: bool = False):
        """
        构建知识库

        Args:
            category: 可选，指定类别名称
            force_rebuild: 是否强制重建索引（默认False，使用缓存）
        """
        logger.info("=" * 60)
        logger.info("正在构建知识库...")
        logger.info("=" * 60)

        categories = (category,) if category else tuple(self.config.data.categories)
        pipeline = OfflineIngestionPipeline(
            self.config,
            self.index_module,
            categories=categories,
        )
        ingestion = pipeline.run(force_rebuild=force_rebuild)
        self.index_module = ingestion.index_module
        self.indices = self.index_module._indices
        logger.info(
            "离线入库完成: full_rebuild=%s parsed=%s cache_hits=%s physical_chunks=%s",
            ingestion.full_rebuild,
            len(ingestion.parsed_paths),
            len(ingestion.cache_hits),
            ingestion.physical_document_count,
        )

        # 7. 初始化检索优化模块
        manifest = pipeline.manifest.load()
        corpus_version = manifest.corpus_version
        self.retrieval_module = AcademicRetrievalModule(
            indices=self.indices,
            embeddings=self.index_module.embedding_model,
            config=self.config,
            corpus_version=corpus_version,
        )
        self.retrieval_tools = SpecializedRetrievalTools(self.retrieval_module)
        self.generation_module.set_citation_embeddings(self.index_module.embedding_model)

        # 8. 显示统计信息
        chunk_counts = {
            name: view.document_count for name, view in self.indices.items()
        }
        logger.info("=" * 60)
        logger.info("[统计] 知识库统计:")
        logger.info(f"   文档总数: {len(manifest.entries)}")
        logger.info(f"   核心块(abstract_keywords): {chunk_counts.get('abstract_keywords', 0)}")
        logger.info(f"   段落块(paragraph): {chunk_counts.get('paragraph', 0)}")
        logger.info(f"   章节视图(section): {chunk_counts.get('section', 0)}")
        logger.info(f"   实际存储块: {ingestion.physical_document_count}")
        logger.info(f"   类别: {list(categories)}")
        logger.info("=" * 60)
        logger.info("知识库构建完成！")

    def ask(
        self,
        question: str,
        top_k: Optional[int] = None,
        stream: bool = False,
        retrieval_task: Optional[TaskType] = None,
    ) -> str:
        """
        回答用户问题

        Args:
            question: 用户问题
            top_k: 返回数量（默认5）/

            stream: 是否使用流式输出

        Returns:
            生成的回答
        """
        if not all([self.retrieval_tools, self.generation_module]):
            raise ValueError("请先构建知识库：调用 build_knowledge_base()")

        logger.info("=" * 60)
        logger.info(f"用户问题: {question}")

        # 1. 生成风格与检索动作分别判定。七类问题类型只影响回答提示词，
        #    三类 retrieval_task 才决定调用哪个专用检索工具。
        question_type = self.retrieval_module.router.get_question_type(question)
        decision = self.retrieval_intent_classifier.classify(question)
        task_type = retrieval_task or decision.task_type
        logger.info(
            "生成问题类型: %s；检索动作: %s（%s）",
            question_type,
            task_type.value,
            "caller_explicit" if retrieval_task else decision.reason,
        )

        # 2. 执行检索
        logger.info("检索相关文献...")
        result_limit = (
            self.config.retrieval.default_top_k if top_k is None else top_k
        )
        if task_type is TaskType.PAPER_DISCOVERY:
            response = self.retrieval_tools.search_papers(
                PaperSearchRequest(question, limit=result_limit)
            )
        elif task_type is TaskType.SECTION_CONTEXT:
            response = self.retrieval_tools.search_section_passages(
                SectionSearchRequest(question, limit=result_limit)
            )
        else:
            response = self.retrieval_tools.search_evidence_passages(
                EvidenceSearchRequest(question, limit=result_limit)
            )

        logger.info("   工具 %s 返回状态 %s", response.tool_name, response.status.value)
        if response.trace:
            logger.info(
                "   检索流水线=%s 候选=%s 重排=%s 阈值后=%s 最终=%s",
                response.trace.get("pipeline"),
                response.trace.get("initial_candidate_count"),
                response.trace.get("rerank_status"),
                response.trace.get("threshold_pass_count"),
                response.trace.get("final_count"),
            )
        if response.status is SearchStatus.NO_HITS:
            return "抱歉，没有找到相关的文献信息。请尝试其他问题或调整检索条件。"
        if response.status in (SearchStatus.UNAVAILABLE, SearchStatus.ERROR):
            return f"检索暂时无法完成：{response.error.message}"

        docs = self._retrieval_results_to_documents(response.results)
        logger.info("   检索到 %d 条结构化结果", len(docs))

        # 3. 生成回答
        logger.info("生成回答...")

        if stream:
            # 流式输出
            output = []
            for chunk in self.generation_module.generate(question, docs, question_type, stream=True):
                print(chunk, end="", flush=True)
                output.append(chunk)
            print("\n")
            return "".join(output)
        else:
            # 非流式输出
            answer = self.generation_module.generate(question, docs, question_type, stream=False)
            logger.info(f"回答生成完成")
            return answer

    @staticmethod
    def _retrieval_results_to_documents(results) -> List[Document]:
        """Adapt public typed hits to the existing demo generator boundary.

        This adapter is deliberately inside the CLI facade.  BI_Agent should
        consume the typed tool response directly rather than LangChain objects.
        """

        documents: List[Document] = []
        for hit in results:
            if isinstance(hit, PaperHit):
                content = hit.abstract_excerpt
                metadata = {
                    "evidence_id": hit.evidence_id,
                    "paper_id": hit.paper_id,
                    "title": hit.title,
                    "title_source": hit.title_source,
                    "authors": list(hit.authors),
                    "year": hit.year,
                    "doi": hit.doi,
                    "chunk_type": "abstract_keywords",
                    "chunk_index": 0,
                    "result_kind": "paper",
                    "pdf_page_start": hit.pdf_page_start,
                    "pdf_page_end": hit.pdf_page_end,
                    "source": hit.pdf_path,
                    "document_hash": hit.pdf_sha256,
                }
            elif isinstance(hit, EvidencePassageHit):
                content = hit.content
                metadata = {
                    "evidence_id": hit.evidence_id,
                    "paper_id": hit.paper_id,
                    "title": hit.title,
                    "title_source": hit.title_source,
                    "authors": list(hit.authors),
                    "year": hit.year,
                    "doi": hit.doi,
                    "section_id": hit.section_id,
                    "section_title": hit.section_title,
                    "pdf_page_start": hit.pdf_page_start,
                    "pdf_page_end": hit.pdf_page_end,
                    "chunk_type": "paragraph",
                    "chunk_index": hit.evidence_id,
                    "result_kind": "evidence_passage",
                    "source": hit.pdf_path,
                    "document_hash": hit.pdf_sha256,
                }
            elif isinstance(hit, SectionPassageHit):
                content = hit.content
                metadata = {
                    "evidence_id": hit.evidence_id,
                    "paper_id": hit.paper_id,
                    "title": hit.title,
                    "title_source": hit.title_source,
                    "section_id": hit.section_id,
                    "section_title": hit.section_title,
                    "section_source": hit.section_source,
                    "pdf_page_start": hit.pdf_page_start,
                    "pdf_page_end": hit.pdf_page_end,
                    "section_part_index": hit.section_part_index,
                    "child_evidence_ids": list(hit.child_evidence_ids),
                    "is_complete_section": hit.is_complete_section,
                    "chunk_type": "section",
                    "chunk_index": hit.section_part_index,
                    "result_kind": "section_passage",
                    "source": hit.pdf_path,
                    "document_hash": hit.pdf_sha256,
                }
            else:
                raise TypeError(f"Unsupported retrieval result type: {type(hit).__name__}")
            documents.append(Document(page_content=content, metadata=metadata))
        return documents

    def update_knowledge_base_incrementally(self):
        """Compatibility method: use the same official full/incremental pipeline."""
        if self.index_module is None:
            raise ValueError("请先调用 initialize_system() 初始化索引模块")

        pipeline = OfflineIngestionPipeline(self.config, self.index_module)
        ingestion = pipeline.run(force_rebuild=False)
        self.index_module = ingestion.index_module
        self.indices = self.index_module._indices
        if self.retrieval_module is not None:
            self.retrieval_module.indices = self.indices
            self.retrieval_module.corpus_version = ingestion.update.corpus_version
        return ingestion.update

    def get_retrieval_stats(self) -> Dict[str, Any]:
        """
        获取检索统计信息

        Returns:
            检索统计信息
        """
        if not self.retrieval_module:
            return {"status": "not_initialized"}

        return self.retrieval_module.get_retrieval_stats()

    def get_supported_question_types(self) -> List[str]:
        """
        获取支持的问题类型

        Returns:
            问题类型列表
        """
        return [
            "概念解释",
            "文献推荐",
            "热点探测",
            "技术细节",
            "技术总结",
            "通用问答",
            "文章理解"
        ]

    def run_interactive(self, force_rebuild: bool = False):
        """运行交互式问答

        Args:
            force_rebuild: 是否强制重建索引（默认False，使用缓存）
        """
        print("=" * 60)
        print("BR-Research 智能问答系统")
        print("   Brain Informatics Research - 脑信息学学术文献智能问答")
        print("=" * 60)

        # 初始化系统
        self.initialize_system()

        # 构建知识库
        self.build_knowledge_base(force_rebuild=force_rebuild)

        # 显示示例问题
        self._show_example_questions()

        print("\n交互式问答 (输入'退出'结束):")
        print("-" * 60)

        while True:
            try:
                # 显示问题类型指引
                print("\n请选择问题类型或直接输入问题:")
                print("   输入数字(1-7)选择类型 + 关键词")
                print("   或直接输入问题，我会自动识别类型")
                print("   输入 '示例' 查看更多问题示例")
                print("-" * 40)

                user_input = input("\n请输入: ").strip()
                if user_input.lower() in ['退出', 'quit', 'exit', '']:
                    break

                # 处理特殊命令
                if user_input.lower() == '示例':
                    self._show_example_questions()
                    continue

                # 解析用户输入
                question, use_stream = self._parse_input(user_input)

                print("\n" + "=" * 60)
                print("回答:")
                print("-" * 60)

                answer = self.ask(question, stream=use_stream)

                if not use_stream:
                    print(answer)

                print("=" * 60)

            except KeyboardInterrupt:
                break
            except Exception as e:
                import traceback as tb
                err_detail = tb.format_exc()
                logger.error(f"处理问题时出错: {e}\n{err_detail}")
                print(f"处理问题时出错: {e}")

        print("\n感谢使用BR-Research智能问答系统！")

    def _show_example_questions(self):
        """显示示例问题"""
        examples = {
            "1. 概念解释": [
                "什么是脑心轴？",
                "解释一下微生物群-肠-脑轴",
                "肠脑轴如何影响神经系统？"
            ],
            "2. 文献推荐": [
                "推荐几篇关于脑肠轴的论文",
                "找一些神经退行性疾病与肠道菌群相关的研究",
                "深度学习在神经影像中的应用有哪些好论文？"
            ],
            "3. 热点探测": [
                "脑心轴领域当前的研究热点是什么？",
                "神经影像领域最近关注哪些方向？",
                "今年阿尔茨海默病研究有什么新进展？"
            ],
            "4. 技术细节": [
                "fMRI数据分析通常用什么方法？",
                "肠道菌群分析有哪些实验技术？",
                "脑网络构建用什么算法？"
            ],
            "5. 技术总结": [
                "帕金森病有哪些诊断方法？",
                "神经退行性疾病常用的生物标志物有哪些？",
                "脑机接口的技术路线有哪些？"
            ],
            "6. 通用问答": [
                "血脑屏障是什么？",
                "神经炎症如何导致认知衰退？",
                "肠道菌群如何影响情绪？"
            ],
            "7. 文章理解": [
                "解读一下这篇关于脑心轴的研究",
                "这篇论文的主要贡献是什么？",
                "这篇研究有什么创新点？"
            ]
        }

        print("\n" + "=" * 60)
        print("示例问题:")
        print("=" * 60)
        for qtype, questions in examples.items():
            print(f"\n{qtype}:")
            for q in questions[:2]:  # 每个类型显示2个示例
                print(f"   - {q}")

    def _parse_input(self, user_input: str) -> tuple:
        """解析用户输入，返回(问题, 是否流式输出)"""
        # 检查是否指定了问题类型
        question = user_input
        use_stream = True  # 默认使用流式输出

        # 检查是否指定了流式/非流式
        if user_input.endswith(' --no-stream') or user_input.endswith(' -n'):
            question = user_input.replace(' --no-stream', '').replace(' -n', '').strip()
            use_stream = False

        # 检查是否指定了问题类型
        type_map = {
            '1': '概念解释',
            '2': '文献推荐',
            '3': '热点探测',
            '4': '技术细节',
            '5': '技术总结',
            '6': '通用问答',
            '7': '文章理解'
        }

        # 如果以数字开头，自动构建问题
        for num, qtype in type_map.items():
            if user_input.startswith(num + '.') or user_input.startswith(num + ' '):
                # 去掉开头的数字
                content = user_input[len(num):].lstrip('. ')
                if content:
                    question = content
                break

        return question, use_stream


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='BR-Research 智能问答系统')
    parser.add_argument('--rebuild', action='store_true', help='强制重建索引')
    parser.add_argument('--rebuild-indices', action='store_true', dest='rebuild_indices', help='强制重建索引（效果同--rebuild）')
    args = parser.parse_args()

    force_rebuild = args.rebuild or args.rebuild_indices

    try:
        # 创建RAG系统
        system = BIResearchRAGSystem()

        # 运行交互式问答
        system.run_interactive(force_rebuild=force_rebuild)

    except Exception as e:
        logger.error(f"系统运行出错: {e}")
        print(f"系统错误: {e}")


if __name__ == "__main__":
    main()
