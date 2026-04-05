"""e-Gov法令APIから全法令データを取得し、RAG用JSONに変換するスクリプト。

使い方:
    python -m backend.fetch_laws                   # 一括ダウンロード（推奨）
    python -m backend.fetch_laws --api             # API経由（フォールバック）
    python -m backend.fetch_laws --category 2      # 憲法・法律のみ
    python -m backend.fetch_laws --limit 100       # テスト用に100件まで

カテゴリ:
    1 = 全法令, 2 = 憲法・法律, 3 = 政令・勅令, 4 = 府省令・規則
"""
import argparse
import io
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_PATH = DATA_DIR / "japanese_laws.json"

BULK_DOWNLOAD_URL = "https://laws.e-gov.go.jp/bulkdownload?file_section=1&only_xml_flag=true"
LAWLISTS_URL = "https://laws.e-gov.go.jp/api/1/lawlists/{category}"
LAWDATA_URL = "https://laws.e-gov.go.jp/api/1/lawdata/{law_id}"

REQUEST_TIMEOUT = 120
API_DELAY = 0.5  # API呼び出し間の待機秒数
MAX_RETRIES = 4


# --------------------------------------------------------------------------
# XML解析ユーティリティ
# --------------------------------------------------------------------------

def iter_text(element) -> str:
    """XML要素からテキストを再帰的に抽出する（Ruby, Sup, Sub等を含む）。"""
    if element is None:
        return ""
    return "".join(element.itertext()).strip()


def find_ancestor_title(element, tag, root) -> str:
    """指定タグの祖先要素のタイトルを探す。

    ElementTreeは親参照を持たないため、rootから探索する。
    """
    parent_map = {c: p for p in root.iter() for c in p}
    current = element
    while current in parent_map:
        current = parent_map[current]
        title_el = current.find(tag)
        if title_el is not None:
            return iter_text(title_el)
    return ""


def build_parent_map(root) -> dict:
    """ルート要素から親マップを構築する。"""
    return {c: p for p in root.iter() for c in p}


def find_ancestor_title_fast(element, tag, parent_map) -> str:
    """事前構築した親マップを使って祖先タイトルを探す。"""
    current = element
    while current in parent_map:
        current = parent_map[current]
        title_el = current.find(tag)
        if title_el is not None:
            return iter_text(title_el)
    return ""


def extract_articles_from_xml(xml_content: bytes, law_id: str = "") -> list[dict]:
    """法令XMLから全条文を抽出してリスト化する。"""
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError:
        return []

    # Law要素を見つける（ルートがLawの場合とDataRoot配下の場合）
    law_el = root if root.tag == "Law" else root.find(".//Law")
    if law_el is None:
        return []

    law_type = law_el.get("LawType", "")
    law_num = iter_text(law_el.find("LawNum"))

    law_body = law_el.find("LawBody")
    if law_body is None:
        return []

    law_title = iter_text(law_body.find("LawTitle"))
    if not law_title:
        law_title = iter_text(law_el.find(".//LawTitle"))

    parent_map = build_parent_map(law_el)
    results = []

    for article in law_el.iter("Article"):
        article_num = article.get("Num", "")
        article_title = iter_text(article.find("ArticleTitle"))
        article_caption = iter_text(article.find("ArticleCaption"))

        # 章・節の階層情報
        chapter = find_ancestor_title_fast(article, "ChapterTitle", parent_map)
        part = find_ancestor_title_fast(article, "PartTitle", parent_map)
        section = find_ancestor_title_fast(article, "SectionTitle", parent_map)

        # パス構築: 編 > 章 > 節
        path_parts = [p for p in [part, chapter, section] if p]
        path = " > ".join(path_parts)

        # 全項のテキストを抽出
        paragraphs = []
        for para in article.findall("Paragraph"):
            para_num = iter_text(para.find("ParagraphNum"))
            sentences = []
            for sent in para.iter("Sentence"):
                text = iter_text(sent)
                if text:
                    sentences.append(text)

            # 号（Item）のテキストも含める
            items = []
            for item in para.findall("Item"):
                item_title = iter_text(item.find("ItemTitle"))
                item_sentences = []
                for sent in item.iter("Sentence"):
                    text = iter_text(sent)
                    if text:
                        item_sentences.append(text)
                if item_sentences:
                    item_text = "".join(item_sentences)
                    if item_title:
                        items.append(f"{item_title}　{item_text}")
                    else:
                        items.append(item_text)

            para_text = "".join(sentences)
            if para_num and para_num != "１":
                para_text = f"{para_num}　{para_text}"
            if items:
                para_text += "\n" + "\n".join(items)

            if para_text.strip():
                paragraphs.append(para_text.strip())

        full_text = "\n".join(paragraphs)

        if not full_text.strip():
            continue

        # ユニークID生成
        safe_law_id = law_id or law_type
        article_id = f"{safe_law_id}_{article_num}" if article_num else f"{safe_law_id}_art"

        results.append({
            "id": article_id,
            "law_title": law_title,
            "title": f"{law_title} {article_title}".strip(),
            "article": article_title,
            "article_caption": article_caption,
            "chapter": chapter,
            "section": section,
            "part": part,
            "path": path,
            "text": full_text,
            "law_num": law_num,
            "law_type": law_type,
            "summary": "",
        })

    return results


# --------------------------------------------------------------------------
# 一括ダウンロード方式
# --------------------------------------------------------------------------

def fetch_bulk() -> list[dict]:
    """一括ダウンロードZIPから全法令を取得する。"""
    print("一括ダウンロード中... (数分かかる場合があります)")
    resp = requests.get(BULK_DOWNLOAD_URL, timeout=600, stream=True)
    resp.raise_for_status()

    total_size = int(resp.headers.get("content-length", 0))
    downloaded = 0
    chunks = []

    for chunk in resp.iter_content(chunk_size=1024 * 1024):
        chunks.append(chunk)
        downloaded += len(chunk)
        if total_size > 0:
            pct = downloaded / total_size * 100
            print(f"\r  ダウンロード: {downloaded // (1024*1024)}MB / {total_size // (1024*1024)}MB ({pct:.1f}%)", end="", flush=True)
        else:
            print(f"\r  ダウンロード: {downloaded // (1024*1024)}MB", end="", flush=True)

    print()
    data = b"".join(chunks)

    print("ZIP展開・解析中...")
    all_articles = []
    errors = 0

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml_files = [n for n in zf.namelist() if n.endswith(".xml")]
        total = len(xml_files)
        print(f"  XMLファイル数: {total}")

        for i, name in enumerate(xml_files):
            if (i + 1) % 500 == 0 or i + 1 == total:
                print(f"\r  解析中: {i+1}/{total} ({len(all_articles)}条文抽出済)", end="", flush=True)

            try:
                xml_content = zf.read(name)
                law_id = Path(name).stem
                articles = extract_articles_from_xml(xml_content, law_id=law_id)
                all_articles.extend(articles)
            except Exception:
                errors += 1

    print()
    if errors:
        print(f"  エラー: {errors}ファイル")
    return all_articles


# --------------------------------------------------------------------------
# API方式（フォールバック）
# --------------------------------------------------------------------------

def api_request(url: str) -> bytes:
    """リトライ付きAPIリクエスト。"""
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            return resp.content
        except (requests.RequestException, requests.Timeout) as e:
            if attempt < MAX_RETRIES - 1:
                wait = 2 ** (attempt + 1)
                print(f"    リトライ ({attempt+1}/{MAX_RETRIES}): {wait}秒待機...")
                time.sleep(wait)
            else:
                raise


def fetch_law_list(category: int) -> list[dict]:
    """API経由で法令一覧を取得する。"""
    url = LAWLISTS_URL.format(category=category)
    print(f"法令一覧取得中 (カテゴリ{category})...")
    content = api_request(url)
    root = ET.fromstring(content)

    code = root.find(".//Code")
    if code is not None and code.text != "0":
        msg = iter_text(root.find(".//Message"))
        raise RuntimeError(f"APIエラー: {msg}")

    laws = []
    for info in root.iter("LawNameListInfo"):
        laws.append({
            "law_id": iter_text(info.find("LawId")),
            "law_name": iter_text(info.find("LawName")),
            "law_no": iter_text(info.find("LawNo")),
        })

    print(f"  {len(laws)}件の法令を取得")
    return laws


def fetch_via_api(category: int, limit: int | None = None) -> list[dict]:
    """API経由で個別に法令データを取得する。"""
    laws = fetch_law_list(category)
    if limit:
        laws = laws[:limit]

    all_articles = []
    errors = 0
    total = len(laws)

    for i, law in enumerate(laws):
        if (i + 1) % 10 == 0 or i + 1 == total:
            print(f"\r  取得中: {i+1}/{total} ({len(all_articles)}条文抽出済)", end="", flush=True)

        try:
            url = LAWDATA_URL.format(law_id=law["law_id"])
            content = api_request(url)
            articles = extract_articles_from_xml(content, law_id=law["law_id"])
            all_articles.extend(articles)
        except Exception:
            errors += 1

        time.sleep(API_DELAY)

    print()
    if errors:
        print(f"  エラー: {errors}件")
    return all_articles


# --------------------------------------------------------------------------
# メイン
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="e-Gov法令データ取得スクリプト")
    parser.add_argument("--api", action="store_true", help="API経由で取得（デフォルトは一括ダウンロード）")
    parser.add_argument("--category", type=int, default=1, choices=[1, 2, 3, 4],
                        help="法令カテゴリ (1=全法令, 2=憲法・法律, 3=政令・勅令, 4=府省令・規則)")
    parser.add_argument("--limit", type=int, default=None, help="取得件数の上限（テスト用）")
    parser.add_argument("--output", type=str, default=None, help="出力先パス")
    args = parser.parse_args()

    output_path = Path(args.output) if args.output else OUTPUT_PATH

    if args.api:
        articles = fetch_via_api(args.category, args.limit)
    else:
        articles = fetch_bulk()
        if args.limit:
            articles = articles[:args.limit]

    # ID重複チェック・修正
    seen_ids = {}
    for art in articles:
        art_id = art["id"]
        if art_id in seen_ids:
            seen_ids[art_id] += 1
            art["id"] = f"{art_id}_{seen_ids[art_id]}"
        else:
            seen_ids[art_id] = 0

    os.makedirs(output_path.parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)

    print(f"\n完了: {len(articles)}条文を {output_path} に保存")

    # 統計
    law_types = {}
    for art in articles:
        lt = art.get("law_type", "不明")
        law_types[lt] = law_types.get(lt, 0) + 1

    print("\n法令種別ごとの条文数:")
    for lt, count in sorted(law_types.items(), key=lambda x: -x[1]):
        print(f"  {lt}: {count}条文")


if __name__ == "__main__":
    main()
