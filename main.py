import gradio as gr
from langchain_ollama import ChatOllama  # <-- FIX 1: New import path
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
import time

# --- 1. Initialize the LLM (No changes to this part) ---
llm = ChatOllama(model="llama3.1", temperature=0.7)

# --- 2. Define the Logic for Generating Questions ---
question_prompt = ChatPromptTemplate.from_template(
    "You are an expert technical interviewer. "
    "Please generate one, and only one, clear and concise interview question about the following skill: {skill}. "
    "Do not provide any preamble or explanation, just the question itself."
    "Here are some questions you have already generated, do not repeat them: {history}"
)
question_chain = question_prompt | llm | StrOutputParser()

# --- 3. Define the Logic for Evaluating Answers ---
evaluation_prompt = ChatPromptTemplate.from_template(
    """You are an expert technical interviewer. Your task is to evaluate a candidate's answer.
    Original Question: {question}
    Candidate's Answer: {answer}
    ---
    Instructions:
    1. Assess the technical accuracy and completeness of the candidate's answer.
    2. Provide a score from 1 to 10.
    3. Give a brief, constructive justification for the score.
    Format your response exactly as follows:
    Score: [Your score]
    Justification: [Your justification]
    """
)
evaluation_chain = evaluation_prompt | llm | StrOutputParser()

# --- 4. Create the Gradio Interface ---
SKILL_LIST = ["Python", "Java", "C++", "JavaScript", "SQL", "Go", "Rust", "Data Structures and Algorithms"]
NUM_QUESTIONS = 10

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤖 AI Technical Interviewer (10 Question Quiz)")
    gr.Markdown("Select a skill to start your 10-question quiz.")

    question_list_state = gr.State([])
    question_index_state = gr.State(0)

    with gr.Row():
        skill_dropdown = gr.Dropdown(choices=SKILL_LIST, label="Select a Skill")
        start_btn = gr.Button("Start Quiz")

    with gr.Column(visible=False) as interview_area:
        progress_label = gr.Markdown("### Question 1 / 10")
        question_output = gr.Textbox(label="Interview Question", interactive=False, lines=3)
        answer_input = gr.Textbox(label="Your Answer", lines=5)
        with gr.Row():
            evaluate_btn = gr.Button("Evaluate My Answer")
            next_question_btn = gr.Button("Next Question")
        
        evaluation_output = gr.Textbox(label="Score and Feedback", interactive=False, lines=4)

    # --- 5. Define the Interface Logic ---
    def start_quiz(skill):
        if not skill:
            return

        yield {
            start_btn: gr.update(value="Generating questions...", interactive=False),
            interview_area: gr.update(visible=False)
        }
        
        questions = []
        for i in range(NUM_QUESTIONS):
            new_question = question_chain.invoke({"skill": skill, "history": "\n".join(questions)})
            questions.append(new_question)
            time.sleep(0.1)

        yield {
            question_list_state: questions,
            question_index_state: 0,
            question_output: questions[0],
            answer_input: "",
            evaluation_output: "",
            progress_label: f"### Question 1 / {NUM_QUESTIONS}",
            interview_area: gr.update(visible=True),
            next_question_btn: gr.update(visible=True, interactive=True),
            evaluate_btn: gr.update(interactive=True),
            start_btn: gr.update(value="Start Quiz", interactive=True)
        }

    def show_next_question(questions, index):
        new_index = index + 1
        
        if new_index >= len(questions):
            return {
                question_output: "Quiz Complete! You have answered all 10 questions.",
                answer_input: gr.update(interactive=False),
                next_question_btn: gr.update(visible=False),
                evaluate_btn: gr.update(interactive=False),
            }

        return {
            question_index_state: new_index,
            question_output: questions[new_index],
            progress_label: f"### Question {new_index + 1} / {NUM_QUESTIONS}",
            answer_input: "",
            evaluation_output: "",
        }

    def evaluate_the_answer(question_list, index, answer):
        current_question = question_list[index]
        if not answer.strip():
            return "Score: 0\nJustification: No answer was provided."
        
        evaluation = evaluation_chain.invoke({"question": current_question, "answer": answer})
        return evaluation

    # --- 6. Connect the Buttons to the Functions ---
    start_btn.click(
        fn=start_quiz,
        inputs=[skill_dropdown],
        outputs=[start_btn, interview_area, question_list_state, question_index_state, question_output, answer_input, evaluation_output, progress_label, next_question_btn, evaluate_btn]
    )
    next_question_btn.click(
        fn=show_next_question,
        inputs=[question_list_state, question_index_state],
        outputs=[question_index_state, question_output, progress_label, answer_input, evaluation_output, next_question_btn, evaluate_btn]
    )
    evaluate_btn.click(
        fn=evaluate_the_answer,
        inputs=[question_list_state, question_index_state, answer_input],
        outputs=[evaluation_output]
    )

# --- 7. Launch the App ---
if __name__ == "__main__":
    demo.queue().launch()  # <-- FIX 2: Added .queue()