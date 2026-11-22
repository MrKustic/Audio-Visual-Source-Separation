from transformers import AutoConfig, AutoModel

from src.model.baseline_model import BaselineConfig, BaselineModel
from src.model.Dolphin.dolphin import Dolphin as DolphinModel
from src.model.Dolphin.dolphin import DolphinConfig
from src.model.RTFSNet.rtfsnet import RTFSNet as RTFSNetModel
from src.model.RTFSNet.rtfsnet import RTFSNetConfig
from src.model.RTFSNet.rtfsnet_audioonly import (
    RTFSNetAudioOnly as RTFSNetAudioOnlyModel,
)
from src.model.RTFSNet.rtfsnet_audioonly import RTFSNetAudioOnlyConfig
from src.model.video_encoder.lipreading_model import LipreadingConfig, LipreadingModel


def register_models():
    # Register all models and their configs
    AutoConfig.register(BaselineConfig.model_type, BaselineConfig)
    AutoModel.register(BaselineConfig, BaselineModel)

    AutoConfig.register(LipreadingConfig.model_type, LipreadingConfig)
    AutoModel.register(LipreadingConfig, LipreadingModel)

    AutoConfig.register(RTFSNetConfig.model_type, RTFSNetConfig)
    AutoModel.register(RTFSNetConfig, RTFSNetModel)

    AutoConfig.register(RTFSNetAudioOnlyConfig.model_type, RTFSNetAudioOnlyConfig)
    AutoModel.register(RTFSNetAudioOnlyConfig, RTFSNetAudioOnlyModel)

    AutoConfig.register(DolphinConfig.model_type, DolphinConfig)
    AutoModel.register(DolphinConfig, DolphinModel)
