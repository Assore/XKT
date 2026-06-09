# 若需要调用4o 版本推荐 openai version 1.25.0 以上
from openai import OpenAI

client = OpenAI(
    api_key="sk-xKfcJz14kWucVIP672369313E92f46Ff8845BcE7E0AbD04f",
    base_url="https://xiaoai.plus/v1"
)

# 非流式输出
completion = client.chat.completions.create(
    model="gpt-3.5-turbo",
    messages=[
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': '请告诉我你能做什么'}
    ],
    max_tokens=2048,
    temperature=0.8,
    stream=False,
)
print(completion.choices[0].message.content)