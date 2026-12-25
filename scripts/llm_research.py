"""Small open-weight LLM experiment, CPU offline, no paid API.
Specialists review aggregate concrete research metrics, not chemical synthesis.
"""
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    name='Qwen/Qwen2.5-0.5B-Instruct'
    tok=AutoTokenizer.from_pretrained(name);model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32).eval()
    evidence={'task':'concrete strength screening','held_out_mae_mpa':3.99,'interval_nominal_coverage':.90,'costs':'scenario assumptions','lab_validation':'required'}
    reviews={}
    for role in ('property analyst','economic reviewer','scientific critic'):
        messages=[{'role':'system','content':'You review a benign concrete research benchmark. State one limitation and a validation need. Do not propose chemical synthesis, material recipes, certifications, prices, or patent claims.'},{'role':'user','content':'Role: '+role+'; evidence: '+json.dumps(evidence)}]
        prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True);inputs=tok(prompt,return_tensors='pt')
        with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=64,do_sample=False,pad_token_id=tok.eos_token_id)
        reviews[role]=tok.decode(out[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
    result={'model':name,'roles':list(reviews),'responses_generated':sum(bool(v.strip()) for v in reviews.values()),'scope':'Offline generated commentary, not validated claims, no autonomous tools or actions'}
    out=Path('artifacts');out.mkdir(exist_ok=True);(out/'llm-report.json').write_text(json.dumps(result,indent=2));(out/'llm-narratives.json').write_text(json.dumps(reviews,indent=2));print('LLM_JSON='+json.dumps(result))
if __name__=='__main__':main()
