# Conceptual con PEFT (Hugging Face)
from peft import LoraConfig, get_peft_model
config = LoraConfig(r=16, lora_alpha=32,
                    target_modules=["q_proj","v_proj"],
                    lora_dropout=0.05)
model = get_peft_model(base_model, config)
# base_model sigue congelado; solo LoRA aprende