"""Single-image SFT with exact native generation-prefix masking."""
import json
import torch
from snooker_vlm.data.sharegpt.mm_utils import fetch_image
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset
from verl.models.transformers.qwen2_vl import get_rope_index


class SnookerSFTDataset(MultiTurnSFTDataset):
    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        self.fixed_point_slots = config.get('fixed_point_slots')
        super().__init__(parquet_files, tokenizer, config, processor, max_samples)

    def __getitem__(self, index):
        row=self.dataframe.iloc[index].to_dict()
        messages=row['messages'].tolist() if hasattr(row['messages'],'tolist') else row['messages']
        assert len(messages)==2 and messages[0]['role']=='user' and messages[1]['role']=='assistant'
        thinking=bool(row['enable_thinking'])
        text=messages[0]['content'];answer=messages[1]['content']
        assert text.startswith('<image>\n') and answer.startswith('<answer>') and answer.endswith('</answer>')
        if self.fixed_point_slots is not None:
            if self.fixed_point_slots != 8:
                raise ValueError('Only the eight-slot CoT contract is supported')
            from snooker_vlm.fixed8_cot import unpad_plan
            unpad_plan(json.loads(answer[8:-9]))
        patch=int(getattr(self.processor.image_processor,'patch_size',16))
        image=fetch_image(dict(image=row['images'][0],min_pixels=65536,max_pixels=1048576),image_patch_size=patch)
        user=dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=text[len('<image>\n'):])])
        assistant=dict(role='assistant',content=[dict(type='text',text=answer)])
        kwargs=dict(tokenize=True,return_dict=True,return_tensors='pt',enable_thinking=thinking)
        expected=answer
        if thinking:
            reasoning=messages[1].get('reasoning_content')
            if not isinstance(reasoning,str) or not reasoning.strip():
                raise ValueError('Native thinking SFT requires a nonempty reasoning_content label')
            if any(tag in reasoning for tag in ('<think>','</think>','<answer>','</answer>')):
                raise ValueError('Reasoning label contains reserved response tags')
            assistant['reasoning_content']=reasoning.strip()
            expected=f"{assistant['reasoning_content']}\n</think>\n\n{answer}"
            kwargs['reasoning_effort']=self.apply_chat_template_kwargs.get('reasoning_effort','medium')
        prompt=self.processor.apply_chat_template([user],add_generation_prompt=True,**kwargs)
        encoded=dict(self.processor.apply_chat_template([user,assistant],add_generation_prompt=False,**kwargs))
        ids=encoded.pop('input_ids')[0];mask=encoded.pop('attention_mask')[0];prefix=prompt['input_ids'][0]
        if not torch.equal(ids[:len(prefix)],prefix):raise ValueError('SFT template prefix differs from native generation')
        if len(ids)>self.max_length:raise ValueError('Refusing to truncate complete shot plan')
        loss=torch.zeros_like(ids);loss[len(prefix):]=1
        supervised=self.tokenizer.decode(ids[loss.bool()],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if not supervised.startswith(expected) or (not thinking and any(tag in supervised for tag in ('<think>','</think>'))):
            raise ValueError('Loss mask does not retain the expected complete assistant label')
        encoded.pop('mm_token_type_ids',None)
        vision=get_rope_index(self.processor,input_ids=ids,image_grid_thw=encoded.get('image_grid_thw'),attention_mask=mask)
        if vision.shape!=(3,len(ids)):raise ValueError(f'Invalid mRoPE shape {vision.shape}')
        positions=torch.cat([torch.arange(len(ids)).unsqueeze(0),vision],dim=0)
        return dict(input_ids=ids,loss_mask=loss,position_ids=positions,multi_modal_inputs=encoded)
