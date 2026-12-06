import json, sys
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
rows=[json.loads(l) for l in open(sys.argv[1])][:300]
texts=[m["content"] for r in rows for m in r["prompt"]]+[r.get("canonical_solution") or "" for r in rows]
tok=Tokenizer(models.BPE()); tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder=decoders.ByteLevel()
specials=["<|endoftext|>","<|im_start|>","<|im_end|>"]
tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=2000, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
ft=PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
ft.chat_template="{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
ft.save_pretrained(sys.argv[2])
cfg=Qwen3Config(vocab_size=len(ft), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, eos_token_id=ft.eos_token_id, pad_token_id=ft.pad_token_id, tie_word_embeddings=True)
Qwen3ForCausalLM(cfg).save_pretrained(sys.argv[2])
print("ok", len(ft))
