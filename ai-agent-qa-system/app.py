from flask import Flask, request, jsonify, render_template
import os
import json
from course_qa_agent_simple import CourseQAAgent

# 只创建一个Flask实例，并配置静态文件和模板文件夹
app = Flask(__name__, 
           static_folder='static',
           template_folder='templates')

# 初始化QA Agent
def init_qa_agent():
    try:
        # 尝试不同的路径
        possible_paths = [
            'course_materials.json',
            './course_materials.json',
            os.path.join(os.path.dirname(__file__), 'course_materials.json')
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                return CourseQAAgent(path)
        
        # 如果文件不存在，创建默认的
        print("警告：未找到course_materials.json，使用默认配置")
        return CourseQAAgent()
    except Exception as e:
        print(f"初始化QA Agent失败：{e}")
        return None

qa_agent = init_qa_agent()

# 根路由 - 主页
@app.route('/')
def index():
    return render_template('index.html')

# 知识库页面
@app.route('/knowledge')
def knowledge():
    return render_template('knowledge.html')

# 问答接口
@app.route('/ask', methods=['POST'])
def ask():
    try:
        data = request.get_json()
        question = data.get('question', '').strip()
        
        if not question:
            return jsonify({'success': False, 'message': '问题不能为空'})
        
        if not qa_agent:
            return jsonify({'success': False, 'message': 'QA系统未正确初始化'})
        
        answer = qa_agent.answer_question(question)
        return jsonify({'success': True, 'answer': answer})
    
    except Exception as e:
        print(f"处理问题时出错：{e}")
        return jsonify({'success': False, 'message': f'处理问题时出错：{str(e)}'})

# 健康检查端点
@app.route('/health')
def health_check():
    return {'status': 'healthy'}, 200

# 启动应用
if __name__ == '__main__':
    print("=== Flask应用启动 ===")
    print("已注册的路由：")
    for rule in app.url_map.iter_rules():
        print(f"  {rule.endpoint}: {rule.rule} [{', '.join(rule.methods)}]")
    print("===================")
    
    port = int(os.environ.get('PORT', 8080))
    print(f"应用将在端口 {port} 上启动")
    app.run(host='0.0.0.0', port=port, debug=False)