# ============================================================
# 指南索引脚本
# ============================================================
"""
将临床指南文档索引到向量数据库。
支持 JSON 和 TXT 格式的指南文档。
"""

import argparse
import os
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    parser = argparse.ArgumentParser(description="索引临床指南到向量数据库")
    parser.add_argument(
        "guides_dir",
        nargs="?",
        default="./data/guides",
        help="指南文档目录路径（默认: ./data/guides）",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="清空已有索引后重新索引",
    )
    args = parser.parse_args()

    guides_dir = Path(args.guides_dir)
    if not guides_dir.exists():
        print(f"❌ 目录不存在: {guides_dir}")
        sys.exit(1)

    # 统计文件
    json_files = list(guides_dir.glob("**/*.json"))
    txt_files = list(guides_dir.glob("**/*.txt"))

    if not json_files and not txt_files:
        print(f"❌ 目录中没有找到指南文档（.json 或 .txt）: {guides_dir}")
        sys.exit(1)

    print(f"📂 指南目录: {guides_dir}")
    print(f"📄 JSON 文件: {len(json_files)} 个")
    print(f"📄 TXT 文件: {len(txt_files)} 个")

    if args.clear:
        import shutil
        chroma_dir = Path("./data/chroma_db")
        if chroma_dir.exists():
            print("🗑️  清空已有索引...")
            shutil.rmtree(chroma_dir)

    # 初始化编排器并索引
    from services.orchestrator import AgentOrchestrator

    orchestrator = AgentOrchestrator()
    orchestrator.index_guidelines(str(guides_dir))

    print("✅ 指南索引完成")


if __name__ == "__main__":
    main()
