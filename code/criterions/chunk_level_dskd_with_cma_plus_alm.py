import math
import torch
from .chunk_alm_loss import ApproximateLikelihoodMatchingKDForChunks


class ChunkLevelDSKDWithCMAPlusALM(ApproximateLikelihoodMatchingKDForChunks):
    def __init__(self, args, padding_id=-100) -> None:
        super().__init__(args, padding_id=padding_id)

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
        ce_loss = self.compute_cross_entropy_loss(
            outputs.logits, output_data["label"], log=log
        )[0]

        with torch.no_grad():
            teacher_model.eval()
            teacher_outputs = teacher_model(
                input_data[f"teacher_{distiller.teacher_model_type}_input_ids"],
                attention_mask=input_data[f"teacher_{distiller.teacher_model_type}_attention_mask"],
                position_ids=input_data.get(f"teacher_{distiller.teacher_model_type}_position_ids", None), 
                output_hidden_states=True)
            teacher_logits = teacher_outputs.logits
        
        alm_loss, chunk_mask, log = self.compute_alm_loss(
            logits, teacher_logits, input_data, output_data, distiller, log
        )

        kd_loss, log, cma = self.compute_dual_space_kd_loss_with_cma(
            outputs, teacher_outputs, input_data, output_data, distiller, log, chunk_mask=chunk_mask
        )
        dskd_loss = (1.0 - self.kd_rate) * ce_loss + self.kd_rate * kd_loss
        
        loss = (1.0 - self.alm_rate) * dskd_loss + self.alm_rate * alm_loss
        log["loss"] = loss

        accuracy = self.compute_token_accuracy(
            logits, output_data["label"], 
        )
        log["accuracy"] = accuracy

        logging_output = self.record_logging_output(
            logging_output, batch_denom, log
        )
        return {"loss":loss / batch_denom, "logits":logits, "alignment":cma, "log":logging_output}
    