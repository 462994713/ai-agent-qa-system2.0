import json
import os
import re
from collections import Counter
import math

class BasicCourseQAAgent:
    def __init__(self, course_material_path=None):
        # 课程知识库
        self.knowledge_base = []
        self.course_materials = []
        
        # 如果提供了课程材料路径，则加载
        if course_material_path:
            self.load_course_materials(course_material_path)
    
    def load_course_materials(self, path):
        """加载课程材料（JSON格式）"""
        try:
            if not os.path.exists(path):
                raise FileNotFoundError(f"课程材料文件不存在：{path}")
                
            with open(path, 'r', encoding='utf-8') as f:
                self.course_materials = json.load(f)
                
            if not isinstance(self.course_materials, list):
                raise ValueError("课程材料格式错误，应为列表格式")
                
            # 提取知识点文本
            for item in self.course_materials:
                if isinstance(item, dict) and 'content' in item:
                    self.knowledge_base.append(item['content'])
                    
            print(f"已加载课程材料，包含 {len(self.course_materials)} 个知识点")
        except Exception as e:
            print(f"加载课程材料失败：{e}")
            self.course_materials = []
    
    def simple_tokenize(self, text):
        """简单的分词函数"""
        # 转换为小写并提取单词
        words = re.findall(r'\b\w+\b', text.lower())
        return words
    
    def calculate_similarity(self, text1, text2):
        """计算两个文本的相似度（简单的词汇重叠）"""
        words1 = set(self.simple_tokenize(text1))
        words2 = set(self.simple_tokenize(text2))
        
        if not words1 or not words2:
            return 0
            
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0
    
    def find_relevant_content(self, question, top_n=3):
        """找到与问题最相关的知识点"""
        if not self.knowledge_base:
            return []
            
        similarities = []
        for content in self.knowledge_base:
            similarity = self.calculate_similarity(question, content)
            similarities.append((content, similarity))
        
        # 按相似度排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # 返回前top_n个相似度大于0的结果
        relevant_contents = []
        for content, score in similarities[:top_n]:
            if score > 0:
                relevant_contents.append((content, score))
        
        return relevant_contents
    
    def answer_question(self, question):
        """回答学员问题"""
        if not question or not question.strip():
            return "请输入有效的问题。"
            
        if not self.knowledge_base:
            return "抱歉，知识库为空，请先加载课程材料。"
        
        # 找到相关内容
        relevant_contents = self.find_relevant_content(question)
        
        # 如果没有找到相关内容
        if not relevant_contents:
            return "抱歉，我暂时无法回答这个问题。请尝试用其他方式表述，或者联系课程助教获取帮助。"
        
        # 返回最相关的内容
        best_content, score = relevant_contents[0]
        
        explanation = f"根据课程材料，我找到了相关信息：\n\n{best_content}\n\n"
        explanation += "相关知识点：\n"
        
        # 查找对应的课程材料标题
        for item in self.course_materials:
            if isinstance(item, dict) and item.get('content') == best_content:
                explanation += f"- {item.get('title', '相关知识点')}\n"
                if 'link' in item:
                    explanation += f"  查看详情：{item['link']}\n"
                break
        
        return explanation

# 使用示例
if __name__ == "__main__":
    # 创建基础版答疑Agent
    qa_agent = BasicCourseQAAgent("course_materials.json")
    
    # 检查Agent是否正确初始化
    if not qa_agent.knowledge_base:
        print("Agent初始化失败，请检查课程材料文件")
    else:
        # 测试问题
        test_questions = [
            "什么是AI Agent？",
            "如何设计一个对话式Agent？",
            "强化学习在Agent中的应用有哪些？"
        ]
        
        # 回答问题
        for question in test_questions:
            print(f"问题：{question}")
            print(f"回答：{qa_agent.answer_question(question)}\n")