import os
import json
import requests
import chunk
import chromadb

# === MiniMax Embedding 配置 ===
MINIMAX_API_KEY = os.getenv("MINIMAX_API_KEY")
MINIMAX_GROUP_ID = os.getenv("MINIMAX_GROUP_ID")
EMBEDDING_MODEL = "embo-01"  # 推荐使用此模型
LLM_MODEL = "abab7-chat"     # MiniMax 的 M2.1 对应模型（如 abab7-chat）

chromadb_client = chromadb.PersistentClient("./chroma.db")
chromadb_collection = chromadb_client.get_or_create_collection("linghuchong")

def embed(text: str) -> list[float]:
    url = "https://api.minimax.chat/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {MINIMAX_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": EMBEDDING_MODEL,
        "input": text,
        "group_id": MINIMAX_GROUP_ID
    }
    resp = requests.post(url, headers=headers, data=json.dumps(payload))
    resp.raise_for_status()
    data = resp.json()
    print(f"Embedding response data: {data}")
    return data["data"][0]["embedding"]

def create_db() -> None:
    for idx, c in enumerate(chunk.get_chunks()):
        print(f"Processing chunk {idx}: {c[:50]}...")
        embedding = embed(c)
        chromadb_collection.upsert(
            ids=str(idx),
            documents=c,
            embeddings=embedding
        )

def query_db(question: str) -> list[str]:
    question_embedding = embed(question, store=False)
    result = chromadb_collection.query(
        query_embeddings=question_embedding,
        n_results=5
    )
    return result["documents"][0]

# LLM 调用（MiniMax）
def generate_answer(prompt: str) -> str:
    url = "https://api.minimax.chat/v1/text/chatcompletion_v2"
    headers = {
        "Authorization": f"Bearer {MINIMAX_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "group_id": MINIMAX_GROUP_ID
    }
    resp = requests.post(url, headers=headers, data=json.dumps(payload))
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]

if __name__ == '__main__':
    question = "令狐冲领悟了什么魔法？"
    create_db()
    # chunks = query_db(question)
    # prompt = "Please answer user's question according to context\n"
    # prompt += f"Question: {question}\n"
    # prompt += "Context:\n"
    # for c in chunks:
    #     prompt += f"{c}\n-------------\n"
    
    # answer = generate_answer(prompt)
    # print(answer)