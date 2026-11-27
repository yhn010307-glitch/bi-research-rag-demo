"""Build the web UI's local index from PDFs, optionally creating an original sample."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_sample(data_dir):
    import fitz

    target = data_dir / "example" / "archive-scan-protocol.pdf"
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open() as document:
        page = document.new_page()
        page.insert_text((60, 75), "A Sample Archive Scanning Protocol", fontsize=19)
        page.insert_text((60, 115), "Methods", fontsize=14)
        page.insert_textbox(
            fitz.Rect(60, 145, 510, 470),
            "This is an original fictional document for a literature search demonstration. "
            "The archive team scanned each batch of 24 pages at a resolution of 300 dpi. "
            "The operator assigned a batch identifier before scanning and checked the "
            "resulting files against the paper originals. Each image was reviewed for "
            "missing edges before the batch was accepted.",
            fontsize=12, lineheight=1.45,
        )
        document.set_metadata({"title": "A Sample Archive Scanning Protocol"})
        document.save(target)
    print(f"Created example PDF: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Add an original one-page example PDF")
    args = parser.parse_args()
    from src.web_demo.settings import WebSettings

    settings = WebSettings.from_env()
    if args.sample:
        write_sample(settings.data_dir)
    pdfs = [p for p in settings.data_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"]
    if not pdfs:
        parser.error(f"No PDF found in {settings.data_dir}. Add a PDF or run with --sample.")
    cache = Path(os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "models" / "tiktoken-cache")))
    cache.mkdir(parents=True, exist_ok=True)

    from src.config import BIResearchConfig
    from src.rag_modules.index_construction import IndexConstructionModule
    from src.rag_modules.offline_ingestion import OfflineIngestionPipeline

    config = BIResearchConfig()
    config.data.data_dir = settings.data_dir
    config.data.categories = sorted({
        p.relative_to(settings.data_dir).parts[0] if p.parent != settings.data_dir else "uncategorized"
        for p in pdfs
    })
    config.index.index_dir = settings.index_dir
    index = IndexConstructionModule(embedding_config=config.embedding, index_config=config.index)
    result = OfflineIngestionPipeline(config, index).run()
    print(f"Indexed {len(pdfs)} PDF(s), {result.physical_document_count} chunks in {settings.index_dir}")


if __name__ == "__main__":
    main()
