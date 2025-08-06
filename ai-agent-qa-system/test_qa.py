import json

# 简单测试程序
print("开始测试...")

try:
    # 读取课程材料
    with open('course_materials.json', 'r', encoding='utf-8') as f:
        materials = json.load(f)
    
    print(f"成功加载 {len(materials)} 个知识点")
    
    # 简单的问答逻辑
    def simple_answer(question):
        question_lower = question.lower()
        
        for item in materials:
            content = item.get('content', '').lower()
            title = item.get('title', '')
            
            # 简单的关键词匹配
            if 'agent' in question_lower and 'agent' in content:
                return f"答案：{item['content']}\n\n来源：{title}"
            elif '对话' in question_lower and '对话' in content:
                return f"答案：{item['content']}\n\n来源：{title}"
            elif '强化学习' in question_lower and '强化学习' in content:
                return f"答案：{item['content']}\n\n来源：{title}"
        
        return "抱歉，没有找到相关信息。"
    
    # 测试问题
    questions = [
        "什么是AI Agent？",
        "如何设计对话式Agent？",
        "强化学习的应用？"
    ]
    
    for q in questions:
        print(f"\n问题：{q}")
        print(f"回答：{simple_answer(q)}")
        print("-" * 50)
    
except FileNotFoundError:
    print("错误：找不到course_materials.json文件")
except Exception as e:
    print(f"错误：{e}")

print("\n测试完成！")