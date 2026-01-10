# 分块函数，目前手写
# 也有现成的分块函数库可以使用，比如 tiktoken、langchain.RecursiveCharacterTextSplitter 等
def read_data() -> str:
    with open("data.md", "r", encoding="utf-8") as f:
        return f.read()

def get_chunks() -> list[str]:
    content = read_data()
    chunks = content.split('\n\n')
    
    result = []
    header = ""
    for c in chunks:
        if c.startswith("#"):
            header += f"{c}\n"
        else:
            result.append(f"{header}{c}")
            header = ""

    return result

if __name__ == '__main__':
    chunks = get_chunks()
    for c in chunks:
        print(c)
        print("--------------")