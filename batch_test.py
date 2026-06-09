import requests
import base64
import json
import os
import time

# 你的 API 地址
API_URL = "http://127.0.0.1:8000/chat"
API_TOKEN = os.getenv("API_BEARER_TOKEN", "test-token")
HEADERS = {"Authorization": f"Bearer {API_TOKEN}"}

# 模拟 5 道测试题
test_cases = [
    {
        "id": 1,
        "question": "请问这款吹风机有几个档位？分别有什么效果？会很热吗？",
        "images": [], # 纯文字测试
        "session_id": "session_001"
    },
    {
        "id": 2,
        "question": "这个红色图标亮了代表什么？",
        "images": ["test.jpg"], # 带图测试
        "session_id": "session_002"
    },
    {
        "id": 3,
        "question": "它能自行拆掉吗？",
        "images": [], # 追问测试（依赖 session_002 的上下文）
        "session_id": "session_002" 
    },
    {
        "id": 4,
        "question": "除草机卡着不动了怎么办？",
        "images": [], 
        "session_id": "session_003" 
    },
    {
        "id": 5,
        "question": "空气炸锅怎么使用？",
        "images": [], 
        "session_id": "session_004" 
    },
    # ... 继续添加
]

def image_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')

def run_test():
    results = []
    for case in test_cases:
        # 处理图片转码
        encoded_images = [image_to_base64(img) for img in case["images"]]
        
        payload = {
            "question": case["question"],
            "images": encoded_images,
            "session_id": case["session_id"],
            "stream": False
        }
        
        print(f"正在跑第 {case['id']} 题...")
        start_time = time.time()
        
        try:
            response = requests.post(API_URL, json=payload, headers=HEADERS, timeout=60)
            end_time = time.time()
            
            if response.status_code == 200:
                answer = response.json()["data"]["answer"]
                print(f"✅ 耗时: {end_time - start_time:.2f}s | 回答内容: {answer[:30]}...")
                results.append({"id": case['id'], "status": "PASS", "answer": answer})
            else:
                print(f"❌ 失败: {response.status_code}")
                results.append({"id": case['id'], "status": "FAIL", "error": response.text})
        except Exception as e:
            print(f"⚠️ 请求异常: {e}")
            
    # 保存结果到文件，方便复盘
    with open("test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    run_test()
