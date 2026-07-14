from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("gpt2")
ids = tok.encode("El transformer procesa texto")
# [2306, 37925, 11302, 8750, 2898]