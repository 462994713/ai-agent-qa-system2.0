import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import spacy
from transformers import pipeline, AutoModelForQuestionAnswering, AutoTokenizer
import os

class CourseQAAgent:
    def __init__(self, course_material_path=None):
        # 加载NLP模型
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("警告：未找到spacy英文模型，请运行 'python -m spacy download en_core_web_sm'")
            self.nlp = None
            
        try:
            self.qa_pipeline = pipeline("question-answering")
        except Exception as e:
            print(f"警告：无法加载QA模型：{e}")
            self.qa_pipeline = None
        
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
                    relevant_contents.append(self.knowledge_base[i])
            
            return relevant_contents
        except Exception as e:
            print(f"查找相关内容失败：{e}")
            return []
    
    def answer_question(self, question):
        """回答学员问题"""
        if not question or not question.strip():
            return "请输入有效的问题。"
            
        # 检查是否有可用的模型和知识库
        if not self.qa_pipeline:
            return "抱歉，QA模型未正确加载，无法回答问题。"
            
        if not self.knowledge_base:
            return "抱歉，知识库为空，请先加载课程材料。"
        
        # 找到相关内容
        relevant_contents = self.find_relevant_content(question)
        
        # 如果没有找到相关内容
        if not relevant_contents:
            return "抱歉，我暂时无法回答这个问题。请尝试用其他方式表述，或者联系课程助教获取帮助。"
        
        try:
            # 使用QA模型从相关内容中提取答案
            best_answer = None
            highest_score = 0
            
            for content in relevant_contents:
                result = self.qa_pipeline(question=question, context=content)
                if result['score'] > highest_score:
                    highest_score = result['score']
                    best_answer = result
            
            # 如果置信度太低，返回引导信息
            if highest_score < 0.1:
                return "我理解你问的是关于AI Agent的问题，但需要更多信息才能准确回答。你能详细说明一下吗？"
            
            # 查找相关知识点的标题和链接（修复逻辑错误）
            explanation = f"答案：{best_answer['answer']}\n\n"
            explanation += "相关知识点：\n"
            
            # 修复：通过内容匹配找到对应的课程材料
            for i, content in enumerate(relevant_contents):
                for item in self.course_materials:
                    if isinstance(item, dict) and item.get('content') == content:
                        explanation += f"- {item.get('title', '相关知识点')}\n"
                        if 'link' in item:
                            explanation += f"  查看详情：{item['link']}\n"
                        break
            
            return explanation
            
        except Exception as e:
            print(f"回答问题时出错：{e}")
            return "抱歉，处理问题时出现错误，请稍后重试。"
    
    def save_agent(self, path):
        """保存Agent模型以便后续使用"""
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(path), exist_ok=True)
            
            with open(path, 'wb') as f:
                pickle.dump(self, f)
            print(f"Agent已保存至 {path}")
        except Exception as e:
            print(f"保存Agent失败：{e}")
    
    @staticmethod
    def load_agent(path):
        """加载已保存的Agent"""
        try:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Agent文件不存在：{path}")
                
            with open(path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"加载Agent失败：{e}")
            return None

# 使用示例
if __name__ == "__main__":
    # 创建答疑Agent
    qa_agent = CourseQAAgent("course_materials.json")
    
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
        
        # 保存Agent
        qa_agent.save_agent("ai_course_qa_agent.pkl")
