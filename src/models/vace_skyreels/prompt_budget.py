"""CPU-only token probe using the installed native tokenizer, no model weights.

Internal stdin/stdout JSON protocol used by the model plugin. Run with the
inference Python because Studio intentionally has no Transformers dependency.
"""
import hashlib
import json
from pathlib import Path
import sys
import html
import re


def inspect_prompt(prompt, components, negative_prompt=''):
    from transformers import AutoTokenizer
    import ftfy
    # Exact cleanup in the pinned Diffusers0.35.1 Wan basic_clean /
    # whitespace_clean functions. Avoid importing its Torch pipeline for a
    # CPU tokenizer-only operation.
    def prompt_clean(text):
        return re.sub(r'\s+',' ',html.unescape(html.unescape(ftfy.fix_text(text))).strip()).strip()
    tokenizer = AutoTokenizer.from_pretrained(str(Path(components)/'tokenizer'),local_files_only=True)
    tokens = tokenizer(prompt_clean(prompt),truncation=False,padding=False,add_special_tokens=True)['input_ids']
    negative = tokenizer(prompt_clean(negative_prompt),truncation=False,padding=False,add_special_tokens=True)['input_ids']
    return {'status':'checked','tokens':len(tokens),'negative_tokens':len(negative),'limit':512,
            'fits':max(len(tokens),len(negative))<=512,
            'prompt_sha256':hashlib.sha256(prompt.encode('utf-8')).hexdigest()}


if __name__=='__main__':
    payload = json.loads(sys.stdin.buffer.read(64*1024).decode('utf-8'))
    print(json.dumps(inspect_prompt(payload['prompt'],payload['components'],payload.get('negative_prompt',''))))
