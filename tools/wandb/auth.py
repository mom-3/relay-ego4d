import os
import wandb
os.environ.update(WANDB_DISABLE_CODE='true', WANDB_DISABLE_GIT='true')
entity = os.environ['WANDB_ENTITY']
project = os.environ.get('WANDB_PROJECT', 'video-memory-phase4')
