from sfor_cl.methods.base import NoOpStrategy


class BaseSvdStrategy(NoOpStrategy):
    def __init__(self, feature_source: str = "historical") -> None:
        if feature_source != "historical":
            raise ValueError("Base SVD projector must use historical task features")
        self.feature_source = feature_source
