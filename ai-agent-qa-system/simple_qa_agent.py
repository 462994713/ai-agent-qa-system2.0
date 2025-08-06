import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class SimpleCourseQAAgent:
    def __init__(self, course_material_path=None):
        # 课程知识库
        self.knowledge_base = []
        self.course_materials = []
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = None
        
        # 如果提供了课程材料路径，则加载
        if course_material_path:
            self.load_course_materials(course_material_path)
            self.build_knowledge_base()
    
    def load_course_materials(self, path):
        """加载课程材料（JSON格式）"""
        try:
            if not os.path.exists(path):
                raise FileNotFoundError(f"课程材料文件不存在：{path}")
                
            with open(path, 'r', encoding='utf-8') as f:
                self.course_materials = json.load(f)
                
            if not isinstance(self.course_materials, list):
                raise ValueError("课程材料格式错误，应为列表格式")
                
            print(f"已加载课程材料，包含 {len(self.course_materials)} 个知识点")
        except Exception as e:
            print(f"加载课程材料失败：{e}")
            self.course_materials = []
    
    def build_knowledge_base(self):
        """构建知识库并进行向量表示"""
        if not self.course_materials:
            print("警告：没有课程材料可用于构建知识库")
            return
            
        try:
            # 提取知识点文本
            self.knowledge_base = []
            for item in self.course_materials:
                if isinstance(item, dict) and 'content' in item:
                    self.knowledge_base.append(item['content'])
                else:
                    print(f"警告：跳过格式错误的知识点：{item}")
            
            if not self.knowledge_base:
                print("警告：没有有效的知识点内容")
                return
                
            # 构建TF-IDF向量
            self.tfidf_matrix = self.vectorizer.fit_transform(self.knowledge_base)
            print(f"知识库构建完成，包含 {len(self.knowledge_base)} 个有效知识点")
        except Exception as e:
            print(f"构建知识库失败：{e}")
            self.tfidf_matrix = None
    
    def find_relevant_content(self, question, top_n=3):
        """找到与问题最相关的知识点"""
        if not self.tfidf_matrix or not self.knowledge_base:
            return []
            
        try:
            # 将问题转换为TF-IDF向量
            question_vec = self.vectorizer.transform([question])
            
            # 计算相似度
            similarities = cosine_similarity(question_vec, self.tfidf_matrix).flatten()
            
            # 获取最相关的top_n个知识点
            relevant_indices = similarities.argsort()[-top_n:][::-1]
            
            # 过滤掉相似度过低的结果
            relevant_contents = []
            for i in relevant_indices:
                if similarities[i] > 0.01:  # 设置最低相似度阈值
                    relevant_contents.append((self.knowledge_base[i], similarities[i]))
            
            return relevant_contents
        except Exception as e:
            print(f"查找相关内容失败：{e}")
            return []
    
    def answer_question(self, question):
        """回答学员问题（简化版本）"""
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
    # 创建简化版答疑Agent
    qa_agent = SimpleCourseQAAgent("course_materials.json")
    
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