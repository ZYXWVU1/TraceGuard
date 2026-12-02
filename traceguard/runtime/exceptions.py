class RoutingError(ValueError):
    """An instruction or explicit request could not be routed."""


class MissingParameterError(RoutingError):
    def __init__(self, missing_names: list[str]) -> None:
        self.missing_names = missing_names
        super().__init__("Missing required parameters: " + ", ".join(missing_names))


class PlanNotFoundError(RoutingError):
    """No stored plan matches an explicit request."""
