import base64

file_path = "test2.jpg"  # 你的图片路径
with open(file_path, "rb") as f:
    base64_data = base64.b64encode(f.read()).decode("utf-8")
    # 打印前 100 位看一眼，并全部复制
    print(base64_data)