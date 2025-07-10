import time
import os
import sys

import torch
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
import deepspeed

import json
from tqdm import tqdm

# from transformers import mpu

from arguments import get_args

from utils import initialize, save_rank, print_rank
from data_utils.distill_datasets import DistillDataset

from criterions import build_criterion
from distiller import Distiller
from distillation import prepare_dataset

torch.set_num_threads(1)
torch.set_printoptions(
    precision=10,
    threshold=sys.maxsize,
    linewidth=2**14,
    sci_mode=False
)


def run_model(args, distiller, dataset: DistillDataset, device):
    dp_world_size = dist.get_world_size()
    dp_rank = dist.get_rank()
    dp_group = None
    criterion = build_criterion(args)
    
    sampler = DistributedSampler(
        dataset, 
        shuffle=False, 
        drop_last=False, 
        rank=dp_rank, 
        num_replicas=dp_world_size
    )
    dataloader = DataLoader(
        dataset, 
        sampler=sampler, 
        batch_size=args.eval_batch_size, 
        num_workers=args.num_workers, 
        collate_fn=dataset.collate
    )
    logging_output = {
        "epoch": 0,
        "global_step": 0,
        "loss": [], 
        "nll_loss": [],
        "kd_loss": [],
        "accuracy": [],
        "micro_step_time": [],
        "step_time": []
    }
    
    all_student_ids = []
    all_teacher_ids = []
    all_alignment_matrices = []

    distiller.eval()
    tokenizer = distiller.student_tokenizer

    with torch.no_grad():
        for (input_batch, output_batch, _) in tqdm(dataloader, desc=f"Analysing {args.data_names} ", disable=(dist.get_rank() != 0)):
            dataset.move_to_device([input_batch, output_batch], device)
            
            batch = {}
            batch["input_batch"] = input_batch
            batch["output_batch"] = output_batch
            
            out_distill = distiller(criterion, batch, logging_output, 1)
            alignment_matrix = out_distill.get("alignment", None)

            student_ids = input_batch["input_ids"]
            teacher_ids = input_batch[f"teacher_{distiller.teacher_model_type}_input_ids"]

            all_student_ids.append(student_ids)
            all_teacher_ids.append(teacher_ids)
            if alignment_matrix is not None:
                all_alignment_matrices.append(alignment_matrix)
        
    all_student_ids = torch.cat(all_student_ids)
    all_teacher_ids = torch.cat(all_teacher_ids)

    if all_alignment_matrices:
        all_alignment_matrices = torch.cat(all_alignment_matrices)
    else:
        all_alignment_matrices = torch.zeros(len(all_student_ids))
        
    return (
        all_student_ids,
        all_teacher_ids,
        all_alignment_matrices
        )


def analyse_main(args, distiller, dataset: DistillDataset, device):
    student_ids, teacher_ids, alignment_matrices = run_model(args, distiller, dataset, device)
    
    student_tokenizer = distiller.student_tokenizer
    teacher_tokenizer = distiller.teacher_tokenizers[distiller.teacher_model_type]
    student_tokens = [student_tokenizer.convert_ids_to_tokens(sequence) for sequence in student_ids]
    teacher_tokens = [teacher_tokenizer.convert_ids_to_tokens(sequence) for sequence in teacher_ids]

    print_rank("############### Example ###############")
    print_rank(student_tokenizer.decode(student_ids[0], skip_special_tokens=True))
    print_rank(f"Student tokens: {len(student_tokens[0])}")
    print_rank(f"Teacher tokens: {len(teacher_tokens[0])}")
    print_rank("############### End ###############")

    print_rank("Writing alignments to file...")
    json_fname = os.path.join(args.save_dir, "align.jsonl")
    txt_fname = os.path.join(args.save_dir, "align.txt")
    with open(json_fname, "w") as f1, open(txt_fname, "w") as f2:
        for s, t, align in tqdm(zip(student_tokens, teacher_tokens, alignment_matrices)):
            json.dump({
                "student" : s,
                "teacher" : t,
                "alignment" : align.tolist()
            }, f1, indent=2)
            
            f2.write(f"student: [{', '.join(s)}]\n")
            f2.write(f"teacher: [{', '.join(t)}]\n")
            f2.write("alignment:\n")
            f2.write(str(align))
            f2.write("\n")


@record
def main():
    torch.backends.cudnn.enabled = False
    
    args = get_args()
    initialize(args)
    
    device = torch.cuda.current_device()
    cur_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    save_rank("\n\n" + "="*30 + f" EXP at {cur_time} " + "="*30, os.path.join(args.save_dir, "log.txt"))

    ds_config["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    ds_config["train_micro_batch_size_per_gpu"] = args.batch_size
    ds_config["gradient_clipping"] = args.clip_grad
    ds_config["steps_per_print"] = args.gradient_accumulation_steps
    
    if not args.do_train:
        ds_config["zero_optimization"]["stage"] = 0

    args.fp32 = not ds_config["fp16"]["enabled"] 
    args.deepspeed_config = None

    distiller = Distiller(args, device)
    dataset = prepare_dataset(args, distiller)
    distiller, _, _, _ = deepspeed.initialize(
        model=distiller,
        optimizer=None,
        args=args,
        lr_scheduler=None,
        mpu=None,
        config_params=ds_config
    )
    
    if args.task == "analyse_main":
        analyse_main(args, distiller, dataset["test"], device)
    else:
        raise NotImplementedError
    
    
if __name__ == "__main__":
    main()