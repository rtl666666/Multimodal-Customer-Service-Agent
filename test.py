import requests
import base64
import json
import os

def verify_api(image_files, question):
    url = "http://127.0.0.1:8000/chat" # 确保你的服务已启动
    headers = {"Authorization": f"Bearer {os.getenv('API_BEARER_TOKEN', 'test-token')}"}
    
    # 1. 自动转换图片
    img_list = []
    for img_path in image_files:
        with open(img_path, "rb") as f:
            img_list.append(base64.b64encode(f.read()).decode("utf-8"))
    
    # 2. 构造符合赛题要求的 Payload
    payload = {
        "question": question,
        "images": img_list,
        "session_id": "test_sync_001",
        "stream": False
    }
    
    # 3. 发送请求
    print(f"🚀 正在测试：{question} (包含 {len(img_list)} 张图片)")
    response = requests.post(url, json=payload, headers=headers, timeout=30)
    
    # 4. 结果校验
    if response.status_code == 200:
        res_data = response.json()
        print("✅ 调用成功！")
        print(f"🤖 AI回答：{res_data['data']['answer']}")
        print(f"🆔 SessionID: {res_data['data']['session_id']}")
    else:
        print(f"❌ 调用失败，状态码：{response.status_code}")
        print(response.text)

# 测试场景 A：单图
#verify_api(["test.jpg"], "请问这个故障灯亮了是什么意思？")

# 测试场景 B：多图（验证你的循环逻辑）
verify_api(["test.jpg", "test1.jpg"], "这两个图里哪个是电源键？")
