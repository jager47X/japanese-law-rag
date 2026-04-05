"""Streamlit frontend for Japanese Law RAG."""
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from backend.rag_engine import query

st.set_page_config(page_title="日本法令RAG検索", page_icon="⚖️", layout="wide")

st.title("⚖️ 日本法令 RAG 検索")
st.caption("日本の法令条文をAIで検索・解説します（powered by ARF + FAISS）")

with st.sidebar:
    st.header("設定")
    top_k = st.slider("検索件数", min_value=1, max_value=10, value=5)
    st.divider()
    st.markdown("""
    **使い方**
    1. 検索ボックスに質問を入力
    2. 関連する法令条文が表示されます
    3. OpenAI APIキーが設定されていれば AI解説も表示されます

    **対応法令（サンプル）**
    - 日本国憲法
    - 民法
    - 刑法
    - 労働基準法
    - 商法・会社法
    - 刑事訴訟法
    """)

user_query = st.text_input(
    "法律に関する質問を入力してください",
    placeholder="例: 表現の自由について教えてください",
)

if user_query:
    with st.spinner("検索中..."):
        results = query(user_query, top_k=top_k)

    if not results:
        st.warning("関連する条文が見つかりませんでした。別のキーワードで試してください。")
    else:
        st.subheader(f"検索結果: {len(results)}件")

        for i, result in enumerate(results):
            doc = result["document"]
            score = result["score"]
            summary = result.get("summary", "")

            with st.expander(f"**{doc.title}** (スコア: {score:.3f})", expanded=(i == 0)):
                if doc.path:
                    st.caption(f"📂 {doc.path}")

                st.markdown("**条文:**")
                st.info(doc.content)

                if doc.metadata.get("summary"):
                    st.markdown(f"**概要:** {doc.metadata['summary']}")

                if summary:
                    st.markdown("**AI解説:**")
                    st.success(summary)

                st.caption(f"ID: {doc.id} | 深度: {doc.depth}")
