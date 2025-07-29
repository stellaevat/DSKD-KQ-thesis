import torch
from .dual_space_kd_with_cross_model_attention import DualSpaceKDWithCMA


class ApproximateLikelihoodMatchingKD(DualSpaceKDWithCMA):
    def __init__(self, args, padding_id=-100) -> None:
        super().__init__(args, padding_id=padding_id)
        self.printed = False

    def forward(
        self, 
        distiller, 
        input_data, 
        output_data, 
        logging_output, 
        batch_denom, 
    ):
        model = distiller.student_model
        teacher_model = distiller.teacher_model
        self.distiller = distiller
        outputs = model(
            input_data["input_ids"],
            attention_mask=input_data["attention_mask"],
            position_ids=input_data.get("position_ids", None), 
            output_hidden_states=True
        )
        logits = outputs.logits
        log = {}

        with torch.no_grad():
            teacher_model.eval()
            teacher_outputs = teacher_model(
                input_data[f"teacher_{distiller.teacher_model_type}_input_ids"],
                attention_mask=input_data[f"teacher_{distiller.teacher_model_type}_attention_mask"],
                position_ids=input_data.get(f"teacher_{distiller.teacher_model_type}_position_ids", None), 
                output_hidden_states=True)
            teacher_logits = teacher_outputs.logits
        
        loss, chunk_mask, log = self.compute_alm_loss(
            logits, teacher_logits, input_data, output_data, distiller, log
        )
        log["loss"] = loss

        accuracy = self.compute_token_accuracy(
            logits, output_data["label"], 
        )
        log["accuracy"] = accuracy

        logging_output = self.record_logging_output(
            logging_output, batch_denom, log
        )
        return {"loss":loss / batch_denom, "logits":logits, "alignment":chunk_mask, "log":logging_output}

    def compute_alm_loss(
        self, s_logits, t_logits, input_data, output_data, distiller, log
    ):
        s_logits, t_logits = self.apply_temperature_scaling(s_logits, t_logits, use_tea_temp=True)
        s_lprobs = torch.log_softmax(s_logits, -1, dtype=torch.float32)
        t_lprobs = torch.log_softmax(t_logits, -1, dtype=torch.float32)

        student_whitespace_index = distiller.student_whitespace_index.to(s_lprobs.device)
        teacher_whitespace_index = distiller.teacher_whitespace_index[distiller.teacher_model_type].to(t_lprobs.device)
        s_whitespace_lprobs = self.logsumexp(s_lprobs[..., student_whitespace_index], dim=-1)
        t_whitespace_lprobs = self.logsumexp(t_lprobs[..., teacher_whitespace_index], dim=-1)

        s_input_ids = input_data["input_ids"]
        s_targets = output_data["label"]
        s_pad_mask = s_targets.ne(self.padding_id)
        s_targets = torch.where(s_pad_mask, s_targets, torch.zeros_like(s_targets))
        s_input_ids = torch.where(s_pad_mask, input_data["input_ids"], torch.zeros_like(s_input_ids))

        t_input_ids = input_data[f"teacher_{distiller.teacher_model_type}_input_ids"]
        t_targets = output_data[f"teacher_{distiller.teacher_model_type}_label"]
        t_pad_mask = t_targets.ne(self.padding_id)
        t_targets = torch.where(t_pad_mask, t_targets, torch.zeros_like(t_targets))
        t_input_ids = torch.where(t_pad_mask, input_data["input_ids"], torch.zeros_like(t_input_ids))

        # Chunk alignment of teacher/student tokens
        s_offsets = input_data["offsets"]
        t_offsets = input_data[f"teacher_{distiller.teacher_model_type}_offsets"]
        chunk_mask = torch.zeros((len(s_input_ids), len(s_input_ids[0]), len(t_input_ids[0]))).to(s_input_ids.device)
        chunk_mask, s_groups, t_groups, max_group = self.get_chunk_alignment_mask(s_offsets, t_offsets, chunk_mask)

        s_token_lprobs = torch.gather(s_lprobs, -1, s_targets.unsqueeze(-1)).squeeze(-1)
        t_token_lprobs = torch.gather(t_lprobs, -1, t_targets.unsqueeze(-1)).squeeze(-1)

    	# # Whitespace log-probabilities at first token of each chunk/group (marked negative)
        s_chunk_whitespace_lprobs = torch.where(s_groups < 0, s_whitespace_lprobs, torch.zeros_like(s_whitespace_lprobs))[:, 1:]
        t_chunk_whitespace_lprobs = torch.where(t_groups < 0, t_whitespace_lprobs, torch.zeros_like(t_whitespace_lprobs))[:, 1:]
        
        # # Add this to log-probability of last token of previous chunk
        s_zero_col = torch.zeros(s_chunk_whitespace_lprobs.shape[0], 1).to(s_chunk_whitespace_lprobs)
        s_chunk_whitespace_lprobs = torch.cat([s_chunk_whitespace_lprobs, s_zero_col], dim=1)
        s_token_lprobs = s_token_lprobs + s_chunk_whitespace_lprobs
        
        t_zero_col = torch.zeros(t_chunk_whitespace_lprobs.shape[0], 1).to(t_chunk_whitespace_lprobs)
        t_chunk_whitespace_lprobs = torch.cat([t_chunk_whitespace_lprobs, t_zero_col], dim=1)
        t_token_lprobs = t_token_lprobs + t_chunk_whitespace_lprobs
        
        # Add log-probabilities within each chunk
        # (take absolute value of group index because first tokens marked as negative values)
        s_shape, t_shape = list(s_token_lprobs.shape), list(t_token_lprobs.shape)
        s_shape[1] = int(max_group + 1)
        t_shape[1] = int(max_group + 1)

        s_chunk_lprobs = torch.zeros(s_shape, dtype=s_token_lprobs.dtype, device=s_token_lprobs.device)
        t_chunk_lprobs = torch.zeros(t_shape, dtype=t_token_lprobs.dtype, device=t_token_lprobs.device)
        
        s_chunk_lprobs.scatter_add_(dim=1, index=s_groups.abs().to(s_token_lprobs.device), src=s_token_lprobs)
        t_chunk_lprobs.scatter_add_(dim=1, index=t_groups.abs().to(t_token_lprobs.device), src=t_token_lprobs)

        # ALM loss
        alm_loss = self.alm_func(s_chunk_lprobs, t_chunk_lprobs).mean()
        log["alm_loss"] = alm_loss

        return alm_loss, chunk_mask, log