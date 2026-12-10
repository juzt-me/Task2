import gradio as gr
import torch
from diffusers import StableDiffusionPipeline

model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)
pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")


def generate(prompt, negative_prompt, steps, guidance):
    image = pipe(
        prompt,
        negative_prompt=negative_prompt or None,
        num_inference_steps=int(steps),
        guidance_scale=guidance,
    ).images[0]
    return image


with gr.Blocks(title="Stable Diffusion Image Generator") as demo:
    gr.Markdown("# 🎨 Stable Diffusion Image Generator")
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Prompt", placeholder="A futuristic city at sunset...")
            negative_prompt = gr.Textbox(label="Negative Prompt (optional)", placeholder="blurry, low quality...")
            steps = gr.Slider(10, 50, value=25, step=1, label="Inference Steps")
            guidance = gr.Slider(1.0, 20.0, value=7.5, step=0.5, label="Guidance Scale")
            btn = gr.Button("Generate", variant="primary")
        with gr.Column():
            output = gr.Image(label="Generated Image")
    btn.click(generate, inputs=[prompt, negative_prompt, steps, guidance], outputs=output)

demo.launch()
