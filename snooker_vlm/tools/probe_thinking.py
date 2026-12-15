"""Post-training mode-retention probes on fixed TRAIN examples; no model selection."""
import argparse
import json
import time
from pathlib import Path
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
from snooker_vlm.data.sharegpt.mm_utils import fetch_image
from torch.utils.tensorboard import SummaryWriter


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--tensorboard',type=Path,required=True);a=p.parse_args()
    checkpoints=sorted([d for d in a.run.glob('global_step_*') if (d/'READY.json').exists()],key=lambda d:int(d.name.rsplit('_',1)[1]))
    if not checkpoints:raise RuntimeError('No complete checkpoints for thinking probes')
    positive=[d for d in checkpoints if int(d.name.rsplit('_',1)[1])>0]
    wanted={checkpoints[0],checkpoints[-1]}
    if positive:
        wanted.add(positive[0])
        wanted.add(min(positive,key=lambda d:abs(int(d.name.rsplit('_',1)[1])-50)))
    selected=[d for d in checkpoints if d in wanted]
    # Same PPU convolution implementation as the training engine.
    from snooker_vlm.tools.sgl_conv import Conv3dLayer
    torch.nn.modules.conv.Conv3d = Conv3dLayer
    torch.nn.modules.Conv3d = Conv3dLayer
    torch.nn.Conv3d = Conv3dLayer
    processor=AutoProcessor.from_pretrained(a.model,local_files_only=True)
    cases=json.loads((a.data/'thinking_probes.json').read_text())[:2]
    output=a.run/'thinking-probes';output.mkdir(exist_ok=True)
    writer=SummaryWriter(str(a.tensorboard))
    for checkpoint in selected:
        step=int(checkpoint.name.rsplit('_',1)[1]);destination=output/f'step-{step}.json'
        if destination.exists():continue
        model=AutoModelForImageTextToText.from_pretrained(a.model,torch_dtype=torch.bfloat16,
            attn_implementation='flash_attention_2',local_files_only=True).to('cuda:0')
        model=PeftModel.from_pretrained(model,checkpoint/'adapter',is_trainable=False).eval()
        results=[]
        for case in cases:
            text=case['messages'][0]['content'].removeprefix('<image>\n').replace(
                'Return the final answer directly, without a thinking section or explanation.',
                'Use your native thinking phase before the final answer.')
            image=fetch_image(dict(image=case['images'][0],min_pixels=65536,max_pixels=1048576),image_patch_size=16)
            messages=[dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=text)])]
            inputs=processor.apply_chat_template(messages,tokenize=True,return_dict=True,return_tensors='pt',
                add_generation_prompt=True,enable_thinking=True,reasoning_effort='medium').to('cuda:0')
            torch.manual_seed(42);started=time.monotonic()
            with torch.inference_mode():
                generated=model.generate(**inputs,max_new_tokens=4096,do_sample=False)
            tokens=generated[0,inputs['input_ids'].shape[1]:]
            text=processor.tokenizer.decode(tokens,skip_special_tokens=False)
            closed='</think>' in text
            thinking=text.split('</think>')[0].strip() if closed else text.strip()
            answer=text.split('</think>',1)[1] if closed else ''
            valid=False
            try:
                obj=json.loads(answer.split('<answer>')[1].split('</answer>')[0])
                expected=json.loads(case['messages'][1]['content'].removeprefix('<answer>').removesuffix('</answer>'))
                manifest=json.loads((a.data/'manifest.json').read_text())
                if manifest.get('output_protocol') == 'fixed8':
                    from snooker_vlm.fixed8_cot import unpad_plan
                    unpad_plan(obj)
                valid=set(obj)==set(expected)
            except (ValueError,IndexError):pass
            results.append(dict(id=case['id'],output=text,thinking_closed=closed,nonempty_thinking=bool(thinking),
                thinking_characters=len(thinking),answer_parseable=valid,output_tokens=len(tokens),
                reached_cap=len(tokens)>=4096,elapsed_seconds=time.monotonic()-started))
        destination.write_text(json.dumps(dict(step=step,scope='fixed training-side mode probe, not generalization or reasoning-quality proof',
            max_new_tokens=4096,enable_thinking=True,results=results),indent=2))
        for key in ['thinking_closed','nonempty_thinking','answer_parseable','output_tokens','thinking_characters','reached_cap']:
            writer.add_scalar('thinking_probe/'+key,sum(r[key] for r in results)/len(results),step)
        writer.flush();del model;torch.cuda.empty_cache()
    writer.close()


if __name__=='__main__':main()
