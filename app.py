from diffusers import StableDiffusionPipeline
import torch

# -------------------------------
# 1. Load pre-trained model
# -------------------------------
model_id = "runwayml/stable-diffusion-v1-5"

print("Loading model... (first time takes time)")

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float32
)

# CPU mode (works on normal laptops)
pipe = pipe.to("cpu")

print("Model loaded successfully!")

# -------------------------------
# 2. Take user input
# -------------------------------
prompt = input("Enter your image description: ")

# -------------------------------
# 3. Generate image
# -------------------------------
print("Generating image... please wait")

image = pipe(prompt).images[0]

# -------------------------------
# 4. Save output
# -------------------------------
image.save("generated_image.png")

print("Image saved as generated_image.png")