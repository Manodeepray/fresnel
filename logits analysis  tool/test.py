import transformers 

import torch

model = transformers.AutoModelForCausalLM.from_pretrained("bert-base-uncased")

# model.generate(["Hello, I am a language model"])
print(model)