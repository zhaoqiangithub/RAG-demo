import chunk
import chromadb
from google import genai

google_client = genai.Client()
# 采用Gemini的embedding模型
EMBEDDING_MODEL = "gemini-embedding-exp-03-07" 
# 采用Gemini的LLM模型
LLM_MODEL = "gemini-2.5-flash-preview-05-20"

# 向量数据库采用ChromaDB
chromadb_client = chromadb.PersistentClient("./chroma.db") # 指定chromadb的存储未知
chromadb_collection = chromadb_client.get_or_create_collection("linghuchong") # 生成了一个数据表，名字随便写

# 函数接受文字作为参数，返回对应的embedding向量
def embed(text: str, store: bool) -> list[float]:
    result = google_client.models.embed_content(
        model=EMBEDDING_MODEL, # 模型采用gemini最新的 embedding 模型
        contents=text, # embedding的内容
        config={
            "task_type": "RETRIEVAL_DOCUMENT" if store else "RETRIEVAL_QUERY"  # google需要区分存储和查询两种不同的embedding任务，大部分embedding模型不需要区分
        }
    )

    assert result.embeddings  # 暂时采用assert确保返回结果正确
    assert result.embeddings[0].values
    return result.embeddings[0].values # 返回第一个内容的embedding向量

# 写一个函数，依次对每一个chunk进行embedding计算，并存储到ChromaDB中
def create_db() -> None:
    for idx, c in enumerate(chunk.get_chunks()):
        print(f"Process: {c}")
        embedding = embed(c, store=True)
        chromadb_collection.upsert( # 通过chromadb的upsert将embedding结果存储到本地数据库中
            ids=str(idx), # 每个chunk的id，这里简单用序号表示
            documents=c, # 原文
            embeddings=embedding # 原文对应的embedding向量
        )

def query_db(question: str) -> list[str]:
    question_embedding = embed(question, store=False)
    result = chromadb_collection.query(
        query_embeddings=question_embedding,
        n_results=5 # 返回最相似的5个结果
    )
    assert result["documents"]
    return result["documents"][0]


if __name__ == '__main__':
    question = "令狐冲领悟了什么魔法？"
    # create_db()
    chunks = query_db(question)
    prompt = "Please answer user's question according to context\n"
    prompt += f"Question: {question}\n"
    prompt += "Context:\n"
    for c in chunks:
        prompt += f"{c}\n"
        prompt += "-------------\n"
    
    result = google_client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt
    )
    print(result)