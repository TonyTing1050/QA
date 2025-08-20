import streamlit as st
import pandas as pd
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.set_page_config(page_title="中文客服檢索回覆", page_icon="💬", layout="wide")
st.title("中文客服檢索回覆系統")


DEFAULT_FAQ = pd.DataFrame(
    [
        {"question":"你們的營業時間是？","answer":"我們的客服時間為週一至週五 09:00–18:00（國定假日除外）。"},
        {"question":"如何申請退貨？","answer":"請於到貨 7 天內透過訂單頁面點選『申請退貨』，系統將引導您完成流程。"},
        {"question":"運費如何計算？","answer":"單筆訂單滿 NT$ 1000 免運，未滿則酌收 NT$ 80。"},
        {"question":"可以開立發票嗎？","answer":"我們提供電子發票，請於結帳時填寫統一編號與抬頭。"},
    ]
)

if "faq_df" not in st.session_state:
    st.session_state.faq_df = DEFAULT_FAQ.copy()
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
if "tfidf" not in st.session_state:
    st.session_state.tfidf = None

# 步驟1:上傳知識庫
st.subheader("上傳知識庫")
uploader = st.file_uploader("限上傳 CSV 檔 !", type=["csv"])
if uploader is not None:
    df= pd.read_csv(uploader)
    st.write(df)
    st.session_state.faq_df = df.dropna().reset_index(drop=True)
    st.success(f"已成功載入{len(df)}筆資料！")

with st.expander("檢視資料", expanded=False):
    st.dataframe(st.session_state.faq_df, use_container_width=True)

# 步驟2:建立索引
do_index = st.button("建立/重設索引")

def jieba_tokenize(text:str):
    return list(jieba.cut(text)) # 將句子分詞

if do_index or (st.session_state.vectorizer is None):
    corpus = (st.session_state.faq_df["question"].astype(str) + " " + st.session_state.faq_df["answer"].astype(str)).tolist()

    V = TfidfVectorizer(tokenizer=jieba_tokenize)
    tfidf = V.fit_transform(corpus)
    st.session_state.vectorizer = V
    st.session_state.tfidf = tfidf
    st.success("建立索引完成")

# 步驟3:詢問客服
Q = st.text_input("請輸入問題(中文)", placeholder="例如：如何退貨？")
top_K = st.slider("取得前K筆回答", 1,3)
c = st.slider("信心門檻", 0.0,1.0, key ="c")

if st.button("送出") and Q.strip():
    if (st.session_state.vectorizer is None) or (st.session_state.tfidf is None):
        st.warniig("尚未建立索引，會自動建立")
        corpus = st.session_state.faq_df["question"].astype(str) + " " + st.session_state.faq_df["answer"].astype(str)
        V = TfidfVectorizer(tokenizer=jieba_tokenize)
        tfidf = V.fit_transform(corpus)
        st.session_state.vectorizer = V
        st.session_state.tfidf = tfidf
        st.success("建立索引完成")
    
    vec = st.session_state.vectorizer.transform([Q])
    sims = linear_kernel(vec, st.session_state.tfidf).flatten()
    idxc = sims.argsort()[::-1][:top_K] # 由大到小排序，取top_K數量
    rows = st.session_state.faq_df.iloc[idxc].copy()
    rows['score'] = sims[idxc]
    
    best_ans = None
    best_score = float(rows['score'].iloc[0]) if len(rows) else 0.0
    if best_score >= c:
        best_ans = rows['answer'].iloc[0]

    if best_ans:
        st.success(best_ans)
    else:
        st.info("找不到適合的回應...")
    
    # 展開可能的答案
    with st.expander("檢索結果", expanded=False):
        st.dataframe(rows[["question", "answer", "score"]], use_container_width=True)