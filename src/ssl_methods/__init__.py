from .base import SSLMethod
# baselines
from .supervised import Supervised
from .supervised_mixup import SupervisedMixup
from .raw_softmax_mixup import RawSoftmaxMixup
from .supervised_manifold_mixup import SupervisedManifoldMixup
from .supervised_fmix import SupervisedFmix
from .supervised_cutmix import SupervisedCutmix
from .fixmatch import FixMatch
from .mean_teacher import MeanTeacher
from .pi_model import PiModel
from .pseudo_label import PseudoLabel
from .uda import UDA
from .vat import VAT
from .mixmatch import MixMatch
from .flexmatch import FlexMatch
from .freematch import FreeMatch
from .iomatch import IOMatch
from .openmatch import OpenMatch
from .ussl4mic import USSL4MIC
from .openssc import OpenSSC
from .realistic_aaai25 import RealisticSSL
# proposed (5 candidates, OOD-utilising)
from .cam import CAM
from .cam_plus import CAMPlus
from .oan import OAN
from .dpso import DPSO
from .ccc import CCC
from .recaux import RecAux

REGISTRY = {
    # baselines
    "supervised":    Supervised,
    "supervised_mixup": SupervisedMixup,
    "raw_softmax_mixup": RawSoftmaxMixup,
    "supervised_manifold_mixup": SupervisedManifoldMixup,
    "supervised_fmix": SupervisedFmix,
    "supervised_cutmix": SupervisedCutmix,
    "pseudo_label":  PseudoLabel,
    "pi_model":      PiModel,
    "mean_teacher":  MeanTeacher,
    "vat":           VAT,
    "mixmatch":      MixMatch,
    "uda":           UDA,
    "fixmatch":      FixMatch,
    "flexmatch":     FlexMatch,
    "freematch":     FreeMatch,
    "iomatch":       IOMatch,
    "openmatch":     OpenMatch,
    "ussl4mic":      USSL4MIC,
    "openssc":       OpenSSC,
    "realistic":     RealisticSSL,
    # proposed
    "cam":           CAM,
    "cam_plus":      CAMPlus,
    "oan":           OAN,
    "dpso":          DPSO,
    "ccc":           CCC,
    "recaux":        RecAux,
}


def build_method(name: str, model, **kwargs) -> SSLMethod:
    if name not in REGISTRY:
        raise ValueError(f"unknown method '{name}'. choices: {list(REGISTRY)}")
    return REGISTRY[name](model, **kwargs)
