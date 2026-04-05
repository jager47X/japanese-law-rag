"""LangChainベースのチャットエンジン。

RAG検索結果を元に会話形式で日本法令について回答する。
検索結果がない場合はユーザーにより具体的な質問を促す。
"""
import os
from typing import Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from backend.rag_engine import query as rag_query

load_dotenv()

SYSTEM_PROMPT = """あなたは日本法令の専門アシスタントです。
ユーザーの質問に対して、検索された法令条文に基づいて正確に回答してください。

## ルール
- 条文に書かれていない内容は推測せず、「該当する条文が見つかりませんでした」と正直に伝えてください。
- 回答には必ず参照した条文名（例: 民法第709条）を含めてください。
- 法律の専門用語はわかりやすく説明してください。
- 日本語で回答してください。
- 条文の引用は正確に行ってください。"""

NO_RESULTS_PROMPT = """検索結果が見つかりませんでした。

ユーザーの質問: {query}

関連する法令条文が見つからなかったため、ユーザーにより具体的な質問をするよう丁寧に促してください。
例えば、どの法律分野（憲法、民法、刑法、労働法など）に関する質問なのか、
または具体的な条文番号や法律名がわかるかを尋ねてください。"""

RAG_CONTEXT_TEMPLATE = """以下の法令条文を参照して回答してください。

{context}

---
ユーザーの質問: {query}"""


# セッション管理（インメモリ）
_sessions: dict[str, list] = {}


def _get_llm() -> ChatOpenAI:
    """ChatOpenAIインスタンスを取得する。"""
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.2,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


def _format_rag_context(results: list[dict]) -> str:
    """RAG検索結果をコンテキスト文字列に整形する。"""
    parts = []
    for i, r in enumerate(results, 1):
        doc = r["document"]
        title = doc.title if hasattr(doc, "title") else doc.get("title", "")
        content = doc.content if hasattr(doc, "content") else doc.get("text", "")
        score = r.get("score", 0)
        parts.append(f"【条文{i}】{title}（スコア: {score:.3f}）\n{content}")
    return "\n\n".join(parts)


def _get_history(session_id: str) -> list:
    """セッションの会話履歴を取得する。"""
    if session_id not in _sessions:
        _sessions[session_id] = []
    return _sessions[session_id]


def _trim_history(history: list, max_turns: int = 10) -> list:
    """会話履歴を最大ターン数に制限する。"""
    if len(history) > max_turns * 2:
        return history[-(max_turns * 2):]
    return history


def chat(user_message: str, session_id: str = "default", top_k: int = 5) -> dict:
    """チャットメッセージを処理して回答を返す。

    Returns:
        {
            "answer": str,          # AI回答
            "sources": list[dict],  # 参照した条文
            "no_results": bool,     # 検索結果なしフラグ
        }
    """
    llm = _get_llm()
    history = _get_history(session_id)

    # RAG検索
    results = []
    try:
        results = rag_query(user_message, top_k=top_k)
    except Exception:
        pass

    # 検索結果をソース情報に変換
    sources = []
    for r in results:
        doc = r["document"]
        sources.append({
            "id": doc.id if hasattr(doc, "id") else doc.get("id", ""),
            "title": doc.title if hasattr(doc, "title") else doc.get("title", ""),
            "content": doc.content if hasattr(doc, "content") else doc.get("text", ""),
            "score": r.get("score", 0),
        })

    # プロンプト構築
    if not results:
        # 結果なし → 具体的な質問を促す
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            HumanMessage(content=NO_RESULTS_PROMPT.format(query=user_message)),
        ])
        no_results = True
    else:
        # 結果あり → RAGコンテキスト付きで回答
        context = _format_rag_context(results)
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            HumanMessage(content=RAG_CONTEXT_TEMPLATE.format(
                context=context, query=user_message
            )),
        ])
        no_results = False

    # LangChain実行
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"history": _trim_history(history)})

    # 履歴に追加
    history.append(HumanMessage(content=user_message))
    history.append(AIMessage(content=answer))

    return {
        "answer": answer,
        "sources": sources,
        "no_results": no_results,
    }


def clear_session(session_id: str = "default") -> None:
    """セッションの会話履歴をクリアする。"""
    _sessions.pop(session_id, None)
