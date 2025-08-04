from .cross_entropy_loss import CrossEntropyLoss
from .various_divergence import VariousDivergence
from .dual_space_kd import DualSpaceKD
from .dual_space_kd_with_cross_model_attention import DualSpaceKDWithCMA
from .chunk_level_dskd import ChunkLevelDSKD
from .chunk_level_dskd_with_cma import ChunkLevelDSKDWithCMA
from .alm_loss import ApproximateLikelihoodMatchingKD
from .dskd_with_cma_plus_alm import DSKDWithCMAPlusALM
from .dskd_with_cma_plus_kq_matching import DualSpaceKDWithCMAPlusKQMatching
from .chunk_level_dskd_with_cma_plus_alm import ChunkLevelDSKDWithCMAPlusALM
from .chunk_level_dskd_with_cma_plus_kq_matching import ChunkLevelDSKDWithCMAPlusKQMatching
from .chunk_level_dskd_plus_kq_matching import ChunkLevelDSKDPlusKQMatching
from .universal_logit_distillation import UniversalLogitDistillation
from .min_edit_dis_kld import MinEditDisForwardKLD


criterion_list = {
    "cross_entropy": CrossEntropyLoss,
    "various_divergence": VariousDivergence,
    "dual_space_kd": DualSpaceKD,
    "dual_space_kd_with_cma": DualSpaceKDWithCMA,
    "dskd_with_cma_plus_kq_matching" : DualSpaceKDWithCMAPlusKQMatching,
    "dskd_with_cma_plus_alm": DSKDWithCMAPlusALM,
    "chunk_level_dskd": ChunkLevelDSKD,
    "chunk_level_dskd_plus_kq_matching": ChunkLevelDSKDPlusKQMatching,
    "chunk_level_dskd_with_cma": ChunkLevelDSKDWithCMA,
    "chunk_level_dskd_with_cma_plus_kq_matching": ChunkLevelDSKDWithCMAPlusKQMatching,
    "chunk_level_dskd_with_cma_plus_alm": ChunkLevelDSKDWithCMAPlusALM,
    "alm": ApproximateLikelihoodMatchingKD,
    "universal_logit_distillation": UniversalLogitDistillation,
    "min_edit_dis_kld": MinEditDisForwardKLD,
}

def build_criterion(args):
    if criterion_list.get(args.criterion, None) is not None:
        return criterion_list[args.criterion](args)
    else:
        raise NameError(f"Undefined criterion for {args.criterion}!")