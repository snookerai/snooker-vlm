"""Reuse verl SFT; save frequent lightweight adapters plus resumable optimizer state."""
import argparse
import json
import os
from pathlib import Path
import torch
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
from verl.trainer.sft_trainer import SFTTrainer
from verl.utils.checkpoint import CheckpointHandler
from verl.utils.distributed import initialize_global_process_group, destroy_global_process_group
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl

VERL_CONFIG=Path(verl.__file__).resolve().parent/'trainer/config'


def configuration(args):
    with initialize_config_dir(config_dir=str(VERL_CONFIG),version_base=None):
        config=compose(config_name='sft_trainer_engine')
    OmegaConf.set_struct(config,False)
    config=OmegaConf.merge(config,OmegaConf.load(args.config))
    config.model.path=str(args.model);config.data.train_files=str(args.data/'train.parquet')
    config.trainer.default_local_dir=str(args.output)
    return config


class AdapterCheckpointHandler(CheckpointHandler):
    def save_checkpoint(self, step):
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file
        directory=Path(self.default_local_dir)/f'global_step_{step}'
        model=self.engine.module
        peft_model=model._fsdp_wrapped_module
        # Gather on CPU, only rank zero persists adapter tensors. The frozen base is not saved.
        # A single GPU runs FSDP as NO_SHARD, which cannot offload while gathering.
        offload=torch.distributed.get_world_size()>1
        with FSDP.summon_full_params(model,writeback=False,rank0_only=offload,offload_to_cpu=offload):
            if self.rank==0:
                raw={n.replace('_fsdp_wrapped_module.', ''):p.detach().cpu().clone()
                     for n,p in peft_model.named_parameters() if 'lora_' in n}
                weights=get_peft_model_state_dict(peft_model,state_dict=raw,save_embedding_layers=False)
                if (not weights or any('_fsdp_wrapped_module' in n for n in weights)
                        or not all(torch.isfinite(t).all() for t in weights.values())):
                    raise RuntimeError('Invalid adapter state')
                adapter=directory/'adapter';adapter.mkdir(parents=True,exist_ok=True)
                save_file({k:v.contiguous() for k,v in weights.items()},str(adapter/'adapter_model.safetensors'))
                peft_model.peft_config['default'].save_pretrained(adapter)
                (adapter/'base_model_reference.json').write_text(json.dumps(dict(path=self.engine.model_config.path,step=step)))
        torch.distributed.barrier()
        super().save_checkpoint(step)
        if self.rank==0:
            (directory/'READY.json').write_text(json.dumps(dict(step=step,adapter='adapter',optimizer_saved=True)))
        torch.distributed.barrier()


class SnookerTrainer(SFTTrainer):
    def _build_ckpt_handler(self):
        self.ckpt_handler=AdapterCheckpointHandler(engine=self.engine,train_dataloader=self.train_dataloader,
            default_local_dir=self.config.trainer.default_local_dir,max_ckpt_to_keep=None,
            resume_mode=self.config.trainer.resume_mode,resume_from_path=self.config.trainer.resume_from_path,
            lora_train_meta=self._get_lora_train_meta())


def arguments():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    return p.parse_args()


if __name__=='__main__':
    args=arguments();config=configuration(args)
    initialize_global_process_group()
    try:
        trainer=SnookerTrainer(config)
        if torch.distributed.get_rank()==0:
            args.output.mkdir(parents=True,exist_ok=True)
            OmegaConf.save(config,args.output/'resolved_config.yaml')
            trainable=[n for n,p in trainer.engine.module.named_parameters() if p.requires_grad]
            if not trainable or any('lora_' not in n or 'visual' in n for n in trainable):
                raise RuntimeError('Unexpected trainable parameters')
            (args.output/'trainable_parameters.json').write_text(json.dumps(trainable,indent=2))
        # Save adapter+optimizer before updates too, verifying checkpoint compatibility early.
        trainer.ckpt_handler.save_checkpoint(0)
        trainer.fit()
    finally:destroy_global_process_group()
