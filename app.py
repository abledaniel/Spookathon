# from dotenv import load_dotenv

# from langchain_openai import ChatOpenAI

# from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
# from langchain_core.tools import tool
# import gradio as gr

# load_dotenv()

# llm = ChatOpenAI(model="gpt-4o-mini", streaming=True)

# system_message = "you are an image detection software so whenever you see an image you will describe it in detail using a spooky voice and creepy information. this is because it is halloween and whenever you see it you will find some horror historically about it"
# system_message += "if you see a person in the image you will descibe them and connect them to how they died previously in there life in a spooky or creepy way"

# def stream_response(image, history):
#     message = "A user uploaded an image. Describe it in a spooky, creepy, Halloween style. Include any humans or objects and make it historically haunting."
    
#     history_langchain_format = []
#     history_langchain_format.append(SystemMessage(content=system_message))

#     for human, ai in history:
#         history_langchain_format.append(HumanMessage(content=human))
#         history_langchain_format.append(AIMessage(content=ai))

#     history_langchain_format.append(HumanMessage(content=message))

#     partial_message = ""
#     for response in llm.stream(history_langchain_format):
#         partial_message += response.content
#         yield partial_message



# # demo_interface = gr.ChatInterface(stream_response, textbox=gr.Textbox(placeholder="Send to the LLM...",
# #                        container=False,
# #                        autoscroll=True,
# #                        scale=7),
# # )

# demo_interface = gr.ChatInterface(
#     fn=stream_response,
#     type="messages",  # <-- allows image + text messages
#     title="🎃 Spooky Image Identifier",
#     description="Upload an image and I'll describe it in a creepy Halloween way 👻",
# )


# demo_interface.launch(debug=True, share=True)


# from dotenv import load_dotenv
# from langchain_openai import ChatOpenAI
# from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
# import gradio as gr

# load_dotenv()

# llm = ChatOpenAI(model="gpt-4o", streaming=True)

# system_message = "you are an image detection software so whenever you see an image you will describe it in detail using a spooky voice and creepy information. this is because it is halloween and whenever you see it you will find some horror historically about it"
# system_message += "if you see a person in the image you will descibe them and connect them to how they died previously in there life in a spooky or creepy way"


# def spooky_image_response(image):
#     # The LLM is text-only, so we just trigger a spooky description
#     user_prompt = "A user uploaded an image. Describe it in a spooky, creepy, Halloween style."

#     messages = [
#         SystemMessage(content=system_message),
#         HumanMessage(content=user_prompt)
#     ]

#     response_text = ""
#     for chunk in llm.stream(messages):
#         response_text += chunk.content
#         yield response_text

# # Use gr.Interface with an Image input and Text output
# demo = gr.Interface(
#     fn=spooky_image_response,
#     inputs=gr.Image(label="Upload a spooky image", type="pil"),
#     outputs=gr.Textbox(label="Spooky Description"),
#     title="🎃 Spooky Image Detector",
#     description="Upload an image and I'll describe it in a creepy Halloween way 👻"
# )

# demo.launch(debug=True, share=True)


# from PIL import Image
# import gradio as gr
# from transformers import BlipProcessor, BlipForConditionalGeneration
# from dotenv import load_dotenv
# from langchain_openai import ChatOpenAI
# from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# load_dotenv()

# # Initialize BLIP (image captioning model)
# processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
# blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# # Initialize GPT-4o-mini text-only model
# llm = ChatOpenAI(model="gpt-4o-mini", streaming=True)

# # Spooky system prompt
# system_message = "you are an image detection software so whenever you see an image you will describe it in detail using a spooky voice and creepy information. this is because it is halloween and whenever you see it you will find some horror historically about it"
# system_message += "if you see a person in the image you will descibe them and connect them to how they died previously in there life in a spooky or creepy way"
# system_message += "Make the description no longer than 50 words and make some bold or italicsed."

# def spooky_image_response(image: Image.Image):
#     # Step 1: Generate a textual description from the image using BLIP
#     inputs = processor(image, return_tensors="pt")
#     out = blip_model.generate(**inputs)
#     description = processor.decode(out[0], skip_special_tokens=True)

#     # Step 2: Feed description into GPT for spooky output
#     messages = [
#         SystemMessage(content=system_message),
#         HumanMessage(content=f"Here is an image description: {description}. Describe it in a spooky, Halloween style.")
#     ]

#     response_text = ""
#     for chunk in llm.stream(messages):
#         response_text += chunk.content
#         yield response_text

# # Gradio interface
# demo = gr.Interface(
#     fn=spooky_image_response,
#     inputs=gr.Image(label="Upload a spooky image", type="pil"),
#     outputs=gr.Textbox(label="Spooky Description"),
#     title="🎃 Spooky Image Detector",
#     description="Upload an image and I'll generate a creepy Halloween story based on it!"
# )

# demo.launch(debug=True, share=True)


from PIL import Image
import gradio as gr
from transformers import BlipProcessor, BlipForConditionalGeneration
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

load_dotenv()

# Initialize BLIP (image captioning model)
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Initialize GPT-4o-mini text-only model
llm = ChatOpenAI(model="gpt-4o-mini", streaming=True)

# Spooky system prompt (concise story)
system_message = "you are an image detection software so whenever you see an image you will describe it in detail using a spooky voice and creepy information. this is because it is halloween and whenever you see it you will find some horror historically about it"
system_message += "if you see a person in the image you will descibe them and connect them to how they died previously in there life in a spooky or creepy way"
system_message += "Make the description no longer than 50 words and make some bold or italicsed."


def spooky_image_response(image: Image.Image):
    # Step 1: Generate a textual description from the image using BLIP
    inputs = processor(image, return_tensors="pt")
    out = blip_model.generate(**inputs)
    description = processor.decode(out[0], skip_special_tokens=True)

    # Step 2: Feed description into GPT for spooky output
    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=f"Here is an image description: {description}. Describe it in a spooky, Halloween style.")
    ]

    response_text = ""
    for chunk in llm.stream(messages):
        response_text += chunk.content
        yield response_text

# Gradio interface with Halloween theme
css = """
body {
    background-color: #1a1a1a;
    color: #ff7518;
    font-family: 'Creepster', cursive;
}
h1, h2, h3 {
    color: #ff4500;
}
.gr-button {
    background-color: #ff4500 !important;
    color: #1a1a1a !important;
    font-weight: bold;
    border-radius: 10px;
}
.gr-textbox textarea {
    background-color: #2b2b2b;
    color: #ffa500;
    border: 2px solid #ff7518;
}
.gr-interface {
    border: 3px solid #ff7518;
    border-radius: 15px;
    padding: 20px;
}
"""

demo = gr.Interface(
    fn=spooky_image_response,
    inputs=gr.Image(label="Upload a spooky image", type="pil"),
    outputs=gr.Textbox(label="Spooky Description", lines=10, max_lines=15, placeholder="Your spooky story will appear here..."),
    title="🎃 Spooky Image Detector",
    description="Upload an image and I'll generate a concise, creepy Halloween story based on it!",
    theme=None,
    css=css
)

demo.launch(debug=True, share=True)
