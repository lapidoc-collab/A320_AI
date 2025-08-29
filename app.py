import gradio as gr
from llama_index import SimpleDirectoryReader, GPTSimpleVectorIndex

# Load all text files in the current folder
documents = SimpleDirectoryReader("./").load_data()
index = GPTSimpleVectorIndex(documents)

def query_ai(user_input):
    return index.query(user_input).response

iface = gr.Interface(
    fn=query_ai,
    inputs="text",
    outputs="text",
    title="A320 System AI Library",
    description="Ask anything about A320 systems. Generates summary, quiz, or answers your questions."
)

# Launch Gradio server on all interfaces (so Render can access it)
iface.launch(server_name="0.0.0.0", server_port=8888)
