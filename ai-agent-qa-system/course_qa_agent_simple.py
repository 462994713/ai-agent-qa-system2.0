import json
import pickle
import os
import re
from collections import Counter

# 尝试导入可选依赖
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    print("requests库未安装，无法使用外部API功能")

try:
    from transformers import pipeline
    qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
    LOCAL_MODEL_AVAILABLE = True
except ImportError:
    LOCAL_MODEL_AVAILABLE = False
    print("transformers库未安装，无法使用本地模型")

class CourseQAAgent:
    def __init__(self, course_material_path=None):
        # 课程知识库
        self.knowledge_base = []
        self.course_materials = []
        
        # API配置（可选）
        self.use_external_api = REQUESTS_AVAILABLE
        self.use_local_model = LOCAL_MODEL_AVAILABLE
        
        # 免费API密钥配置（选择其中一个使用）
        # 硅基流动（推荐）- 当前使用
        self.api_key = "sk-oiiacrkorsfsnjcghkisufyskhfzegwlniircujmgtzosdph"  # 访问 https://siliconflow.cn 获取
        
        # 其他可选API（注释掉未使用的）
        # DeepSeek
        # self.api_key = "your-deepseek-api-key"   # 访问 https://platform.deepseek.com 获取
        
        # Groq
        # self.api_key = "your-groq-api-key"       # 访问 https://console.groq.com 获取
        
        # 月之暗面
        # self.api_key = "your-moonshot-api-key"   # 访问 https://platform.moonshot.cn 获取
        
        # 通义千问
        # self.api_key = "your-dashscope-api-key"  # 阿里云DashScope API Key
        
        # 文心一言（需要两个密钥）
        # self.api_key = "your-baidu-api-key"     # 百度API Key
        # self.api_secret = "your-baidu-secret"   # 百度Secret Key
        
        # 智谱AI
        # self.api_key = "your-zhipu-api-key"     # 智谱AI API Key
        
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
        """构建知识库"""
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
                
            print(f"知识库构建完成，包含 {len(self.knowledge_base)} 个有效知识点")
        except Exception as e:
            print(f"构建知识库失败：{e}")
    
    def simple_tokenize(self, text):
        """改进的分词函数 - 更好地支持中文"""
        import re
        # 清理文本
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', ' ', text)
        
        words = []
        # 提取中文字符（单个字符）
        chinese_chars = re.findall(r'[\u4e00-\u9fa5]', text)
        words.extend(chinese_chars)
        
        # 提取英文单词
        english_words = re.findall(r'[a-zA-Z]+', text.lower())
        words.extend(english_words)
        
        # 提取数字
        numbers = re.findall(r'\d+', text)
        words.extend(numbers)
        
        return words
    
    def calculate_similarity(self, text1, text2):
        """计算两个文本的相似度"""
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
            
        try:
            similarities = []
            for content in self.knowledge_base:
                similarity = self.calculate_similarity(question, content)
                similarities.append((content, similarity))
            
            # 按相似度排序
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            # 返回前top_n个相似度大于0的结果
            relevant_contents = []
            for content, score in similarities[:top_n]:
                if score > 0.005:  # 降低最低相似度阈值
                    relevant_contents.append(content)
            
            return relevant_contents
        except Exception as e:
            print(f"查找相关内容失败：{e}")
            return []
    
    def search_knowledge_base(self, question):
        """在知识库中搜索答案"""
        if not self.knowledge_base:
            return None
        
        relevant_contents = self.find_relevant_content(question)
        
        if not relevant_contents:
            return None
        
        best_content = relevant_contents[0]
        similarity = self.calculate_similarity(question, best_content)
        
        # 如果相似度足够高，返回知识库答案
        if similarity > 0.1:  # 可调整阈值
            explanation = f"答案：{best_content}\n\n"
            explanation += "相关知识点：\n"
            
            # 查找对应的课程材料标题
            for item in self.course_materials:
                if isinstance(item, dict) and item.get('content') == best_content:
                    explanation += f"- {item.get('title', '相关知识点')}\n"
                    if 'link' in item:
                        explanation += f"  查看详情：{item['link']}\n"
                    break
            
            return explanation
        
        return None
    
    def call_external_api(self, question):
        """调用外部API获取答案 - 硅基流动免费版本"""
        if not REQUESTS_AVAILABLE:
            return None
            
        try:
            # 使用硅基流动免费API
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            data = {
                "model": "Qwen/Qwen2-7B-Instruct",  # 免费模型
                "messages": [
                    {"role": "system", "content": "你是一个AI助手，请简洁准确地回答用户问题。"},
                    {"role": "user", "content": question}
                ],
                "max_tokens": 500,
                "temperature": 0.7
            }
            
            response = requests.post(
                "https://api.siliconflow.cn/v1/chat/completions",
                headers=headers,
                json=data,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            else:
                print(f"API调用失败，状态码：{response.status_code}")
                return None
                
        except Exception as e:
            print(f"硅基流动API调用失败：{e}")
            return None
    
    def answer_with_local_model(self, question):
        """使用本地模型回答问题"""
        if not LOCAL_MODEL_AVAILABLE:
            return None
            
        try:
            # 使用通用知识回答
            context = "AI Agent是人工智能领域的重要概念，涉及机器学习、自然语言处理、强化学习等多个技术领域。"
            result = qa_pipeline(question=question, context=context)
            return result['answer']
        except Exception as e:
            print(f"本地模型调用失败：{e}")
            return None
    
    def search_web(self, question):
        """简单的网络搜索（示例）"""
        # 这里可以集成搜索API，暂时返回None
        return None
    
    def answer_question(self, question):
        """智能问答 - 多策略版本"""
        if not question or not question.strip():
            return "请输入有效的问题。"
        
        # 添加调试信息
        print(f"处理问题：{question}")
        print(f"API配置状态：use_external_api={self.use_external_api}, api_key={'已配置' if self.api_key and self.api_key != 'your-api-key-here' else '未配置'}")
        
        # 策略1：知识库搜索
        kb_answer = self.search_knowledge_base(question)
        if kb_answer:
            return f"{kb_answer}\n\n💡 来源：课程知识库"
        
        print("知识库中未找到相关答案，尝试外部API...")
        
        # 策略2：外部API（如果配置了有效的API密钥）
        if self.use_external_api and self.api_key and self.api_key not in ["your-api-key-here", "your-dashscope-api-key", "your-deepseek-api-key", "your-groq-api-key", "your-moonshot-api-key", "your-baidu-api-key", "your-zhipu-api-key"]:
            api_answer = self.call_external_api(question)
            if api_answer:
                return f"答案：{api_answer}\n\n💡 来源：AI助手"
            else:
                print("外部API调用失败")
        else:
            print("外部API未配置或不可用")
        
        # 策略3：本地模型
        if self.use_local_model:
            local_answer = self.answer_with_local_model(question)
            if local_answer:
                return f"答案：{local_answer}\n\n💡 来源：本地模型"
        
        # 策略4：网络搜索
        web_answer = self.search_web(question)
        if web_answer:
            return f"答案：{web_answer}\n\n💡 来源：网络搜索"
        
        return "抱歉，我暂时无法回答这个问题。请尝试用其他方式表述，或者联系课程助教获取帮助。"
    
    def save_agent(self, path):
        """保存Agent到文件"""
        try:
            with open(path, 'wb') as f:
                pickle.dump(self, f)
            print(f"Agent已保存到：{path}")
        except Exception as e:
            print(f"保存Agent失败：{e}")
    
    @staticmethod
    def load_agent(path):
        """从文件加载Agent"""
        try:
            with open(path, 'rb') as f:
                agent = pickle.load(f)
            print(f"Agent已从 {path} 加载")
            return agent
        except Exception as e:
            print(f"加载Agent失败：{e}")
            return None

if __name__ == "__main__":
    # 测试代码
    qa_agent = CourseQAAgent("course_materials.json")
    
    if not qa_agent.knowledge_base:
        print("Agent初始化失败，请检查课程材料文件")
    else:
        print(f"Agent初始化成功，知识库包含 {len(qa_agent.knowledge_base)} 个知识点")
        
        test_questions = [
            "什么是AI Agent？",
            "如何设计一个对话式Agent？",
            "强化学习在Agent中的应用有哪些？",
            "今天天气怎么样？"  # 测试知识库外的问题
        ]
        
        for question in test_questions:
            print(f"\n问题：{question}")
            print(f"回答：{qa_agent.answer_question(question)}")
        
        # 保存Agent
        qa_agent.save_agent("ai_course_qa_agent.pkl")